package check

import (
	"errors"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// CheckAST performs the checks SiGo adds to go/types on file: those of
// SiGo's own intrinsics, and errors that gc reports outside its type checker
// (misplaced directives, go:embed misuse, anonymous interface cycles). If
// sizes is not nil, it also enforces the target's size limits.
func CheckAST(fset *token.FileSet, pkg *types.Package, file *ast.File, info *types.Info, sizes ...types.Sizes) error {
	var finalError error
	finalError = joinErrors(CheckDirectives(fset, file, pkg))
	finalError = errors.Join(finalError, joinErrors(CheckInterfaceCycles(fset, file, info)))
	finalError = errors.Join(finalError, joinErrors(CheckInterrupts(fset, file, info)))
	if len(sizes) > 0 && sizes[0] != nil {
		finalError = errors.Join(finalError, joinErrors(CheckSizes(fset, file, info, sizes[0])))
	}
	// Track constraint calls embedded directly as arguments to asm.Inline / asm.InlineWithResult.
	allowedConstraintCalls := map[*ast.CallExpr]bool{}
	ast.Inspect(file, func(node ast.Node) bool {
		call, ok := node.(*ast.CallExpr)
		if !ok {
			return true
		}
		if isAsmInlineCall(call, info) {
			for _, arg := range call.Args[1:] {
				if sub, ok := arg.(*ast.CallExpr); ok {
					allowedConstraintCalls[sub] = true
				}
			}
		}
		return true
	})

	ast.Inspect(file, func(node ast.Node) bool {
		var checkErr error
		switch node := node.(type) {
		case *ast.FuncDecl:
			checkErr = checkCgoVarArgsFunc(node.Type, node.Recv != nil, fset, info)
		case *ast.FuncLit:
			checkErr = checkCgoVarArgsFunc(node.Type, false, fset, info)
		case *ast.CallExpr:
			switch Fun := node.Fun.(type) {
			case *ast.IndexExpr:
				switch X := Fun.X.(type) {
				case *ast.SelectorExpr:
					obj := info.ObjectOf(X.Sel)
					if obj == nil {
						return true
					}

					if obj, ok := obj.(*types.Func); ok {
						switch obj.FullName() {
						case "asm.InlineWithResult":
							checkErr = checkInlineWithResultCall(node, fset, info)
						case "runtime/cgo.Func":
							checkErr = checkCgoFuncCall(node, fset, info)
						}
					}
				}
			case *ast.SelectorExpr:
				obj := info.ObjectOf(Fun.Sel)
				if obj == nil {
					return true
				}

				if obj, ok := obj.(*types.Func); ok {
					switch obj.FullName() {
					case "asm.Inline":
						checkErr = checkInlineWithResultCall(node, fset, info)
					case "asm.In", "asm.Out", "asm.InOut", "asm.Clobber":
						if !allowedConstraintCalls[node] {
							checkErr = types.Error{
								Fset: fset,
								Pos:  node.Pos(),
								Msg:  fmt.Sprintf("%s can only be used as an argument to asm.Inline", obj.FullName()),
							}
						}
					case "nonstandard.PointerOf":
						checkErr = checkPointerOfCall(node, fset, info)
					}
				}
			}
		}

		if checkErr != nil {
			// Combine with the final error.
			finalError = errors.Join(finalError, checkErr)
		}

		return true
	})

	return finalError
}

func isAsmInlineCall(expr *ast.CallExpr, info *types.Info) bool {
	switch Fun := expr.Fun.(type) {
	case *ast.IndexExpr:
		if X, ok := Fun.X.(*ast.SelectorExpr); ok {
			if fn, ok := info.ObjectOf(X.Sel).(*types.Func); ok {
				return fn.FullName() == "asm.InlineWithResult"
			}
		}
	case *ast.SelectorExpr:
		if fn, ok := info.ObjectOf(Fun.Sel).(*types.Func); ok {
			return fn.FullName() == "asm.Inline"
		}
	}
	return false
}

func checkPointerOfCall(expr *ast.CallExpr, fset *token.FileSet, info *types.Info) error {
	if len(expr.Args) != 1 {
		return nil
	}
	arg := ast.Unparen(expr.Args[0])
	var obj types.Object
	switch a := arg.(type) {
	case *ast.Ident:
		obj = info.ObjectOf(a)
	case *ast.SelectorExpr:
		obj = info.ObjectOf(a.Sel)
	}
	if _, ok := obj.(*types.Func); !ok {
		return types.Error{
			Fset: fset,
			Pos:  expr.Args[0].Pos(),
			Msg:  "argument to nonstandard.PointerOf must be a declared function",
		}
	}
	return nil
}

func checkInlineWithResultCall(expr *ast.CallExpr, fset *token.FileSet, info *types.Info) error {
	var numInputs, numOutputs int
	var asmStr string
	if len(expr.Args) == 0 {
		return nil
	}
	numConstraints := len(expr.Args) - 1

	// Validate the inline assembly string (literal or compile-time string constant).
	if tv, ok := info.Types[expr.Args[0]]; ok && tv.Value != nil && tv.Value.Kind() == constant.String {
		asmStr = strings.TrimSpace(constant.StringVal(tv.Value))
	} else if lit, ok := ast.Unparen(expr.Args[0]).(*ast.BasicLit); ok && lit.Kind == token.STRING {
		if unquoted, err := strconv.Unquote(lit.Value); err == nil {
			asmStr = strings.TrimSpace(unquoted)
		} else {
			asmStr = cleanStr(lit.Value)
		}
	} else {
		return types.Error{
			Fset: fset,
			Pos:  expr.Args[0].Pos(),
			Msg:  "assembly string must be a string constant",
		}
	}
	if len(asmStr) == 0 {
		return types.Error{
			Fset: fset,
			Pos:  expr.Args[0].Pos(),
			Msg:  "assembly string cannot be empty",
		}
	}

	// Validate constraint arguments.
	if numConstraints > 0 {
		constraintAliases := make([]string, numConstraints)
		for i, argExpr := range expr.Args[1:] {
			switch argExpr := argExpr.(type) {
			case *ast.CallExpr:
				switch Fun := argExpr.Fun.(type) {
				case *ast.SelectorExpr:
					ident, ok := Fun.X.(*ast.Ident)
					if !ok {
						return invalidConstraintArgumentError(fset, argExpr.Pos())
					}

					obj := info.ObjectOf(ident)
					if obj == nil {
						return invalidConstraintArgumentError(fset, argExpr.Pos())
					}

					if pkgObj, ok := obj.(*types.PkgName); !ok || pkgObj.Imported().Path() != "asm" {
						return invalidConstraintArgumentError(fset, argExpr.Pos())
					}

					switch selObj := info.ObjectOf(Fun.Sel).(type) {
					case *types.Func:
						switch selObj.Name() {
						case "In":
							numInputs++
						case "InOut":
							numInputs++
							numOutputs++
						case "Out":
							numOutputs++
						case "Clobber":
							// Do no validation here.
						default:
							return invalidConstraintArgumentError(fset, argExpr.Pos())
						}

						name, err := checkConstraint(argExpr, selObj, fset, info)
						if err != nil {
							return err
						}
						constraintAliases[i] = name
					default:
						return invalidConstraintArgumentError(fset, argExpr.Pos())
					}
				}
			case *ast.SelectorExpr:
				ident, ok := argExpr.X.(*ast.Ident)
				if !ok {
					return invalidConstraintArgumentError(fset, argExpr.Pos())
				}

				obj := info.ObjectOf(ident)
				if obj == nil {
					return invalidConstraintArgumentError(fset, argExpr.Pos())
				}

				// NOTE: Direct register clobbers must be asm.Register constants from `asm/register`.
				if pkgObj, ok := obj.(*types.PkgName); !ok || pkgObj.Imported().Path() != "asm/register" || !exprIs(argExpr, "asm.Register", info) {
					return invalidConstraintArgumentError(fset, argExpr.Pos())
				}
			default:
				return invalidConstraintArgumentError(fset, argExpr.Pos())
			}
		}

		// Validate usages of aliases in the assembly text.
		re := regexp.MustCompile(`{{([a-zA-Z][a-zA-Z0-9_]*)}}+`)
		matches := re.FindAllStringSubmatch(asmStr, -1)
		for _, match := range matches {
			if !slices.Contains(constraintAliases, match[1]) {
				return types.Error{
					Fset: fset,
					Pos:  expr.Args[0].Pos(),
					Msg:  fmt.Sprintf("undefined alias \"%s\" used in assembly string", match[1]),
					Soft: false,
				}
			}
		}

		// Validate numerical constraint identifiers.
		re = regexp.MustCompile(`\$([0-9]+)`)
		matches = re.FindAllStringSubmatch(asmStr, -1)
		for _, match := range matches {
			index, err := strconv.Atoi(match[1])
			if err != nil {
				return types.Error{
					Fset: fset,
					Pos:  expr.Args[0].Pos(),
					Msg:  fmt.Sprintf("invalid constraint identifier \"%s\"", match[0]),
				}
			}

			if index >= numConstraints {
				return types.Error{
					Fset: fset,
					Pos:  expr.Args[0].Pos(),
					Msg:  fmt.Sprintf("constraint \"%s\" index out of range ", match[0]),
				}
			}
		}
	}

	if Fun, ok := expr.Fun.(*ast.IndexExpr); ok {
		// Validate result type.
		resultType := types.Unalias(info.TypeOf(Fun.Index))

		switch resultType := resultType.(type) {
		case *types.Struct:
			if numOutputs == 1 {
				return types.Error{
					Fset: fset,
					Pos:  Fun.Index.Pos(),
					Msg:  "inline assembly with one output cannot return a struct",
					Soft: false,
				}
			} else if resultType.NumFields() != numOutputs {
				return types.Error{
					Fset: fset,
					Pos:  Fun.Index.Pos(),
					Msg:  "the number of output constraints does not match the number of struct fields",
					Soft: false,
				}
			}
		}
	}

	return nil
}

func checkConstraint(expr *ast.CallExpr, funcObj *types.Func, fset *token.FileSet, info *types.Info) (string, error) {
	var alias string
	var varName string
	var hasOperand bool

	funcName := funcObj.Name()

	if funcName == "Clobber" {
		if len(expr.Args) != 1 {
			return "", invalidConstraintParameterError(fset, expr.Pos())
		}
		if tv, ok := info.Types[expr.Args[0]]; !ok || tv.Value == nil || tv.Value.Kind() != constant.String {
			return "", types.Error{
				Fset: fset,
				Pos:  expr.Args[0].Pos(),
				Msg:  "clobber register must be a constant",
			}
		}
		return "", nil
	}

	// Validate the call args.
	for _, rawArg := range expr.Args {
		argExpr := ast.Unparen(rawArg)
		switch argExpr := argExpr.(type) {
		case *ast.SelectorExpr:
			switch {
			case exprIs(argExpr, "asm.Register", info):
				return "", types.Error{
					Fset: fset,
					Pos:  argExpr.Pos(),
					Msg:  "a direct register cannot be specified for a constraint",
				}
			case exprIs(argExpr, "asm.clobber", info):
				switch argExpr.Sel.Name {
				case "Reserve":
					if funcName != "Out" && funcName != "InOut" {
						return "", types.Error{
							Fset: fset,
							Pos:  argExpr.Pos(),
							Msg:  "early clobber can only be specified for an output constraint",
						}
					}
				}
			case exprIs(argExpr, "asm.RegisterClass", info):
				// Valid register class constant (e.g. register.R, register.L, register.T).
			default:
				selObj := info.ObjectOf(argExpr.Sel)
				if _, ok := selObj.(*types.Var); !ok {
					return "", invalidConstraintParameterError(fset, argExpr.Pos())
				}
				if hasOperand {
					return "", types.Error{
						Fset: fset,
						Pos:  argExpr.Pos(),
						Msg:  "only one variable can be specified for any constraint",
					}
				}
				if funcName == "Out" || funcName == "InOut" {
					if _, isPtr := types.Unalias(info.TypeOf(argExpr)).(*types.Pointer); !isPtr {
						return "", types.Error{
							Fset: fset,
							Pos:  argExpr.Pos(),
							Msg:  "output constraint variable must be a pointer",
						}
					}
				}
				varName = argExpr.Sel.Name
				hasOperand = true
			}
		case *ast.CallExpr:
			switch Fun := argExpr.Fun.(type) {
			case *ast.SelectorExpr:
				obj := info.ObjectOf(Fun.Sel)
				if obj == nil {
					return "", invalidConstraintParameterError(fset, argExpr.Pos())
				}

				typeObj, ok := obj.(*types.TypeName)
				if !ok {
					return "", invalidConstraintParameterError(fset, argExpr.Pos())
				}

				modifierFuncName := qualifiedName(typeObj.Name(), typeObj.Pkg())
				switch modifierFuncName {
				case "asm.Alias":
					if len(alias) > 0 {
						return "", types.Error{
							Fset: fset,
							Pos:  argExpr.Pos(),
							Msg:  "constraint already has an alias",
						}
					}
					tv, ok := info.Types[argExpr]
					if !ok || tv.Value == nil || tv.Value.Kind() != constant.String {
						return "", invalidConstraintParameterError(fset, argExpr.Pos())
					}
					alias = constant.StringVal(tv.Value)
					if len(alias) == 0 {
						return "", invalidConstraintParameterError(fset, argExpr.Pos())
					}
				case "asm.RegisterClass":
					tv, ok := info.Types[argExpr]
					if !ok || tv.Value == nil || tv.Value.Kind() != constant.String || len(constant.StringVal(tv.Value)) == 0 {
						return "", invalidConstraintParameterError(fset, argExpr.Pos())
					}
				default:
					return "", invalidConstraintParameterError(fset, argExpr.Pos())
				}
			default:
				return "", invalidConstraintParameterError(fset, argExpr.Pos())
			}
		case *ast.UnaryExpr:
			if argExpr.Op != token.AND {
				return "", invalidConstraintParameterError(fset, argExpr.Pos())
			}
			ident, ok := ast.Unparen(argExpr.X).(*ast.Ident)
			if !ok {
				return "", invalidConstraintParameterError(fset, argExpr.Pos())
			}
			if hasOperand {
				return "", types.Error{
					Fset: fset,
					Pos:  argExpr.Pos(),
					Msg:  "only one variable can be specified for any constraint",
				}
			}
			varName = ident.Name
			hasOperand = true
		case *ast.Ident:
			obj := info.ObjectOf(argExpr)
			if obj == nil {
				return "", invalidConstraintParameterError(fset, argExpr.Pos())
			}

			if _, isConst := obj.(*types.Const); isConst {
				switch {
				case exprIs(argExpr, "asm.RegisterClass", info):
					continue
				case exprIs(argExpr, "asm.Register", info):
					return "", types.Error{
						Fset: fset,
						Pos:  argExpr.Pos(),
						Msg:  "a direct register cannot be specified for a constraint",
					}
				case exprIs(argExpr, "asm.clobber", info):
					if funcName != "Out" && funcName != "InOut" {
						return "", types.Error{
							Fset: fset,
							Pos:  argExpr.Pos(),
							Msg:  "early clobber can only be specified for an output constraint",
						}
					}
					continue
				}
			}

			if hasOperand {
				return "", types.Error{
					Fset: fset,
					Pos:  argExpr.Pos(),
					Msg:  "only one variable can be specified for any constraint",
				}
			}

			if funcName == "Out" || funcName == "InOut" {
				if _, isPtr := types.Unalias(info.TypeOf(argExpr)).(*types.Pointer); !isPtr {
					return "", types.Error{
						Fset: fset,
						Pos:  argExpr.Pos(),
						Msg:  "output constraint variable must be a pointer",
					}
				}
			}
			varName = obj.Name()
			hasOperand = true
		default:
			return "", invalidConstraintParameterError(fset, argExpr.Pos())
		}
	}

	if !hasOperand {
		return "", types.Error{
			Fset: fset,
			Pos:  expr.Pos(),
			Msg:  "constraint requires an operand variable",
		}
	}

	// Prefer the alias if one was specified.
	if len(alias) > 0 {
		return alias, nil
	}

	// Otherwise, the constraint will be referred to by the input variable name if one was specified.
	return varName, nil
}

func invalidConstraintArgumentError(fset *token.FileSet, pos token.Pos) error {
	return types.Error{
		Fset: fset,
		Pos:  pos,
		Msg:  "invalid constraint argument",
	}
}

func invalidConstraintParameterError(fset *token.FileSet, pos token.Pos) error {
	return types.Error{
		Fset: fset,
		Pos:  pos,
		Msg:  "invalid parameter to constraint",
	}
}

func exprIs(expr ast.Expr, typeName string, info *types.Info) bool {
	T, ok := info.TypeOf(expr).(*types.Named)
	if !ok || qualifiedName(T.Obj().Name(), T.Obj().Pkg()) != typeName {
		return false
	}
	return true
}

func checkCgoFuncCall(expr *ast.CallExpr, fset *token.FileSet, info *types.Info) error {
	resT := info.TypeOf(expr)
	if resT == nil {
		return nil
	}
	if _, ok := types.Unalias(resT).Underlying().(*types.Signature); !ok {
		return types.Error{
			Fset: fset,
			Pos:  expr.Pos(),
			Msg:  fmt.Sprintf("cgo.Func type argument %s must be a function type", resT),
		}
	}
	return nil
}

func checkCgoVarArgsFunc(ft *ast.FuncType, hasRecv bool, fset *token.FileSet, info *types.Info) error {
	if ft == nil || ft.Params == nil || len(ft.Params.List) == 0 {
		return nil
	}
	totalParams := 0
	for _, field := range ft.Params.List {
		n := len(field.Names)
		if n == 0 {
			n = 1
		}
		totalParams += n
	}
	idx := 0
	for _, field := range ft.Params.List {
		n := len(field.Names)
		if n == 0 {
			n = 1
		}
		if t := info.TypeOf(field.Type); t != nil {
			if named, ok := types.Unalias(t).(*types.Named); ok && named.Obj() != nil && named.Obj().Pkg() != nil &&
				named.Obj().Pkg().Path() == "runtime/cgo" && named.Obj().Name() == "VarArgs" {
				if hasRecv {
					return types.Error{
						Fset: fset,
						Pos:  field.Pos(),
						Msg:  "cgo.VarArgs cannot be used on a method with a receiver",
					}
				}
				if idx+n != totalParams || n != 1 {
					return types.Error{
						Fset: fset,
						Pos:  field.Pos(),
						Msg:  "cgo.VarArgs must be the single final parameter of the function",
					}
				}
				if totalParams < 2 {
					return types.Error{
						Fset: fset,
						Pos:  field.Pos(),
						Msg:  "C variadic function with cgo.VarArgs requires at least one fixed parameter before it",
					}
				}
			}
		}
		idx += n
	}
	return nil
}
