package check

import (
	"errors"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"sort"
	"strings"
)

// The checks in this file report errors that cmd/compile (gc) reports
// outside its type checker: misplaced compiler directives, misuse of
// go:embed, anonymous interface cycles, and target size limits.

func typesError(fset *token.FileSet, pos token.Pos, format string, args ...any) error {
	return types.Error{Fset: fset, Pos: pos, Msg: fmt.Sprintf(format, args...)}
}

// gcPragmas are the //go: directives gc attaches to the following function
// declaration (cmd/compile/internal/noder.pragmaFlag), plus go:build, which
// must precede the package clause.
var gcPragmas = map[string]bool{
	"go:build":              true,
	"go:nointerface":        true,
	"go:noescape":           true,
	"go:norace":             true,
	"go:nosplit":            true,
	"go:noinline":           true,
	"go:nocheckptr":         true,
	"go:systemstack":        true,
	"go:nowritebarrier":     true,
	"go:nowritebarrierrec":  true,
	"go:yeswritebarrierrec": true,
	"go:cgo_unsafe_args":    true,
	"go:uintptrkeepalive":   true,
	"go:uintptrescapes":     true,
	"go:registerparams":     true,
}

// anchor kinds: what a directive comment can precede.
const (
	anchorPackage = iota // the package clause
	anchorFunc           // a top-level function declaration
	anchorDecl           // another top-level declaration or group member
	anchorStmt           // a statement inside a function body
)

type anchor struct {
	pos      token.Pos
	kind     int
	funcDecl *ast.FuncDecl
}

// CheckDirectives reports misplaced gc compiler directives and misuse of
// go:embed, go:linkname and go:cgo_ldflag, as gc does. pkg may be nil, in
// which case go:linkname targets are not checked.
func CheckDirectives(fset *token.FileSet, file *ast.File, pkg *types.Package) []error {
	var anchors []anchor
	anchors = append(anchors, anchor{pos: file.Package, kind: anchorPackage})
	for _, decl := range file.Decls {
		switch decl := decl.(type) {
		case *ast.FuncDecl:
			anchors = append(anchors, anchor{pos: decl.Pos(), kind: anchorFunc, funcDecl: decl})
		case *ast.GenDecl:
			anchors = append(anchors, anchor{pos: decl.Pos(), kind: anchorDecl})
			if decl.Lparen.IsValid() {
				for _, spec := range decl.Specs {
					anchors = append(anchors, anchor{pos: spec.Pos(), kind: anchorDecl})
				}
				// The closing parenthesis ends the group: a directive
				// inside an empty group applies to nothing.
				anchors = append(anchors, anchor{pos: decl.Rparen, kind: anchorDecl})
			}
		}
	}
	// Statements, at every nesting level, and the closing braces of blocks.
	ast.Inspect(file, func(n ast.Node) bool {
		if block, ok := n.(*ast.BlockStmt); ok {
			for _, stmt := range block.List {
				anchors = append(anchors, anchor{pos: stmt.Pos(), kind: anchorStmt})
			}
			anchors = append(anchors, anchor{pos: block.Rbrace, kind: anchorStmt})
		}
		return true
	})
	sort.Slice(anchors, func(i, j int) bool { return anchors[i].pos < anchors[j].pos })

	// Lines that hold code, and the earliest column code starts at, to tell
	// whether a directive is on a line by itself.
	codeStart := map[int]int{}
	note := func(pos token.Pos) {
		if !pos.IsValid() {
			return
		}
		p := fset.Position(pos)
		if c, ok := codeStart[p.Line]; !ok || p.Column < c {
			codeStart[p.Line] = p.Column
		}
	}
	ast.Inspect(file, func(n ast.Node) bool {
		if n == nil {
			return false
		}
		if _, ok := n.(*ast.CommentGroup); ok {
			return false
		}
		note(n.Pos())
		if n.End().IsValid() {
			note(n.End() - 1)
		}
		return true
	})

	importsEmbed, importsUnsafe := false, false
	for _, imp := range file.Imports {
		switch imp.Path.Value {
		case `"embed"`:
			importsEmbed = true
		case `"unsafe"`:
			importsUnsafe = true
		}
	}

	var errs []error
	linked := map[string]bool{}
	for _, group := range file.Comments {
		for _, c := range group.List {
			verb, _, _ := strings.Cut(strings.TrimPrefix(c.Text, "//"), " ")
			switch verb {
			case "go:linkname":
				if err := checkLinkname(fset, c, pkg, importsUnsafe, linked); err != nil {
					errs = append(errs, err)
				}
				continue
			case "go:cgo_ldflag":
				// One quoted argument: //go:cgo_ldflag "arg".
				if f := strings.Fields(c.Text); len(f) != 2 || len(f[1]) < 2 || f[1][0] != '"' || f[1][len(f[1])-1] != '"' {
					errs = append(errs, typesError(fset, c.Pos(), `usage: //go:cgo_ldflag "arg"`))
				}
				continue
			}
			if !strings.HasPrefix(c.Text, "//go:") || (!gcPragmas[verb] && verb != "go:embed") {
				continue
			}
			p := fset.Position(c.Pos())
			if col, ok := codeStart[p.Line]; ok && col < p.Column {
				// Directives must be on a line by themselves.
				errs = append(errs, typesError(fset, c.Pos(), "misplaced compiler directive"))
				continue
			}
			i := sort.Search(len(anchors), func(i int) bool { return anchors[i].pos > c.Pos() })
			next := -1
			if i < len(anchors) {
				next = anchors[i].kind
			}
			switch verb {
			case "go:embed":
				if !importsEmbed {
					errs = append(errs, typesError(fset, c.Pos(), `go:embed only allowed in Go files that import "embed"`))
				} else if next == anchorStmt {
					errs = append(errs, typesError(fset, c.Pos(), "go:embed cannot apply to var inside func"))
				}
			case "go:build":
				if next != anchorPackage {
					errs = append(errs, typesError(fset, c.Pos(), "misplaced compiler directive"))
				}
			default:
				if next != anchorFunc {
					errs = append(errs, typesError(fset, c.Pos(), "misplaced compiler directive"))
					continue
				}
				switch verb {
				case "go:nowritebarrier", "go:nowritebarrierrec", "go:yeswritebarrierrec", "go:systemstack":
					if pkg != nil && pkg.Path() != "runtime" {
						errs = append(errs, typesError(fset, c.Pos(), "//%s only allowed in runtime", verb))
					}
				case "go:noescape":
					if fn := anchors[i].funcDecl; fn != nil && fn.Body != nil {
						errs = append(errs, typesError(fset, fn.Pos(), "can only use //go:noescape with external func implementations"))
					}
				}
			}
		}
	}
	return errs
}

// checkLinkname checks a //go:linkname localname [importpath.name] directive
// as gc does: the file must import unsafe, the target may not be a generic
// instantiation, and localname must be a package-level function or variable
// not already linked.
func checkLinkname(fset *token.FileSet, c *ast.Comment, pkg *types.Package, importsUnsafe bool, linked map[string]bool) error {
	f := strings.Fields(c.Text)
	if len(f) < 2 {
		return nil // malformed; gc ignores it
	}
	local, remote := f[1], ""
	if len(f) > 2 {
		remote = f[2]
	}
	switch {
	case !importsUnsafe:
		return typesError(fset, c.Pos(), `//go:linkname only allowed in Go files that import "unsafe"`)
	case strings.Contains(remote, "[") && strings.Contains(remote, "]"):
		return typesError(fset, c.Pos(), "//go:linkname reference of an instantiation is not allowed")
	case pkg == nil:
		return nil
	}
	switch pkg.Scope().Lookup(local).(type) {
	case *types.Func, *types.Var:
		if linked[local] {
			return typesError(fset, c.Pos(), "duplicate //go:linkname for %s", local)
		}
		linked[local] = true
		return nil
	default:
		return typesError(fset, c.Pos(), "//go:linkname must refer to declared function or variable")
	}
}

// CheckInterfaceCycles reports anonymous interfaces that refer to
// themselves, which gc rejects (https://go.dev/issue/56103). It follows
// cmd/compile/internal/noder's cycleFinder.
func CheckInterfaceCycles(fset *token.FileSet, file *ast.File, info *types.Info) []error {
	var errs []error
	var f cycleFinder
	ast.Inspect(file, func(n ast.Node) bool {
		it, ok := n.(*ast.InterfaceType)
		if !ok {
			return true
		}
		if T, ok := types.Unalias(info.TypeOf(it)).(*types.Interface); ok && f.hasCycle(T) {
			errs = append(errs, typesError(fset, it.Pos(), "invalid recursive type: anonymous interface refers to itself (see https://go.dev/issue/56103)"))
			for typ := range f.cyclic {
				f.cyclic[typ] = false // suppress duplicate errors
			}
		}
		return false
	})
	return errs
}

type cycleFinder struct {
	cyclic map[*types.Interface]bool
}

// hasCycle reports whether typ is part of an anonymous interface cycle.
func (f *cycleFinder) hasCycle(typ *types.Interface) bool {
	// Method (rather than ExplicitMethod) expands embedded interfaces; then
	// only anonymous types need walking.
	for i := 0; i < typ.NumMethods(); i++ {
		if f.visit(typ.Method(i).Type()) {
			return true
		}
	}
	return false
}

func (f *cycleFinder) visit(typ0 types.Type) bool {
	for { // loop for tail recursion
		switch typ := types.Unalias(typ0).(type) {
		default:
			return false
		case *types.Basic, *types.Named, *types.TypeParam:
			return false // named types cannot be part of an anonymous cycle
		case *types.Pointer:
			typ0 = typ.Elem()
		case *types.Array:
			typ0 = typ.Elem()
		case *types.Chan:
			typ0 = typ.Elem()
		case *types.Map:
			if f.visit(typ.Key()) {
				return true
			}
			typ0 = typ.Elem()
		case *types.Slice:
			typ0 = typ.Elem()
		case *types.Struct:
			for i := 0; i < typ.NumFields(); i++ {
				if f.visit(typ.Field(i).Type()) {
					return true
				}
			}
			return false
		case *types.Interface:
			// The empty interface (e.g., "any") cannot be part of a cycle.
			if typ.NumExplicitMethods() == 0 && typ.NumEmbeddeds() == 0 {
				return false
			}
			if x, ok := f.cyclic[typ]; ok {
				return x
			}
			if f.cyclic == nil {
				f.cyclic = make(map[*types.Interface]bool)
			}
			f.cyclic[typ] = true
			if f.hasCycle(typ) {
				return true
			}
			f.cyclic[typ] = false
			return false
		case *types.Signature:
			return f.visit(typ.Params()) || f.visit(typ.Results())
		case *types.Tuple:
			for i := 0; i < typ.Len(); i++ {
				if f.visit(typ.At(i).Type()) {
					return true
				}
			}
			return false
		}
	}
}

// Size limits for SiGo's 32-bit targets, following gc's.
const (
	// maxTypeSize: offsets and lengths are int (32 bits), so no value may
	// reach 2 GiB (gc's 32-bit limit on struct offsets).
	maxTypeSize = 1<<31 - 1
	// maxChanElemSize: gc's limit on channel element size.
	maxChanElemSize = 1 << 16
	// maxFrameSize: gc's limit on a function's stack frame.
	maxFrameSize = 1 << 30
)

// CheckSizes reports variables whose type is too large for the target,
// channel element types that are too large, and functions whose arguments
// and results need a stack frame larger than 1GB.
func CheckSizes(fset *token.FileSet, file *ast.File, info *types.Info, sizes types.Sizes) []error {
	if sizes == nil {
		return nil
	}
	var errs []error
	sizeOf := func(T types.Type) (n int64) {
		defer func() {
			if recover() != nil {
				n = -1 // go/types panics on overflowing sizes
			}
		}()
		return sizes.Sizeof(T)
	}
	tooLarge := func(T types.Type) bool {
		n := sizeOf(T)
		return n < 0 || n > maxTypeSize
	}

	reported := map[types.Type]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.ChanType:
			if T, ok := info.TypeOf(n).(*types.Chan); ok {
				if elem := T.Elem(); !containsTypeParam(elem) && sizeOf(elem) >= maxChanElemSize {
					errs = append(errs, typesError(fset, n.Pos(), "channel element type too large (>64kB)"))
				}
			}
		case *ast.ValueSpec:
			for _, name := range n.Names {
				obj, isVar := info.Defs[name].(*types.Var)
				if !isVar || obj == nil || typeHasFlags(obj.Type(), types.IsUntyped) {
					continue
				}
				if !containsTypeParam(obj.Type()) && tooLarge(obj.Type()) && !reported[obj.Type()] {
					reported[obj.Type()] = true
					errs = append(errs, typesError(fset, name.Pos(), "type %s too large", obj.Type()))
				}
			}
		case *ast.FuncDecl:
			if err := checkFrameSize(fset, n, info, sizeOf); err != nil {
				errs = append(errs, err)
			}
		}
		return true
	})
	return errs
}

func checkFrameSize(fset *token.FileSet, decl *ast.FuncDecl, info *types.Info, sizeOf func(types.Type) int64) error {
	obj, ok := info.Defs[decl.Name].(*types.Func)
	if !ok || decl.Body == nil {
		return nil
	}
	sig := obj.Type().(*types.Signature)
	if sig.TypeParams().Len() > 0 || (sig.Recv() != nil && containsTypeParam(sig.Recv().Type())) {
		return nil
	}
	// Only the argument area counts: gc moves large local variables to the
	// heap, but parameters and results must fit in the frame.
	var args int64
	add := func(total *int64, T types.Type) {
		if n := sizeOf(T); n > 0 {
			*total += n
		} else if n < 0 {
			*total += maxFrameSize
		}
	}
	if sig.Recv() != nil {
		add(&args, sig.Recv().Type())
	}
	for i := 0; i < sig.Params().Len(); i++ {
		add(&args, sig.Params().At(i).Type())
	}
	for i := 0; i < sig.Results().Len(); i++ {
		add(&args, sig.Results().At(i).Type())
	}
	if args >= maxFrameSize {
		return typesError(fset, decl.Pos(), "stack frame too large (>1GB): 0 MB locals + %d MB args", args>>20)
	}

	// Check call argument/result temporaries and by-value range temporaries
	// that gc spills to the stack frame.
	var maxCallTemp int64
	var rangeTemp int64
	ast.Inspect(decl.Body, func(n ast.Node) bool {
		if _, isFuncLit := n.(*ast.FuncLit); isFuncLit {
			return false
		}
		switch s := n.(type) {
		case *ast.RangeStmt:
			if s.Value != nil {
				if T := info.TypeOf(s.X); T != nil {
					if arr, ok := types.Unalias(T).Underlying().(*types.Array); ok && !containsTypeParam(arr) {
						var sz int64
						add(&sz, arr)
						if sz > rangeTemp {
							rangeTemp = sz
						}
					}
				}
			}
		case *ast.CallExpr:
			if fnSig, ok := types.Unalias(info.TypeOf(s.Fun)).(*types.Signature); ok {
				var callBytes int64
				for i := 0; i < fnSig.Params().Len(); i++ {
					add(&callBytes, fnSig.Params().At(i).Type())
				}
				for i := 0; i < fnSig.Results().Len(); i++ {
					add(&callBytes, fnSig.Results().At(i).Type())
				}
				for _, arg := range s.Args {
					if argCall, ok := ast.Unparen(arg).(*ast.CallExpr); ok {
						if argSig, ok := types.Unalias(info.TypeOf(argCall.Fun)).(*types.Signature); ok {
							for j := 0; j < argSig.Results().Len(); j++ {
								add(&callBytes, argSig.Results().At(j).Type())
							}
						}
					}
				}
				if callBytes > maxCallTemp {
					maxCallTemp = callBytes
				}
			}
		}
		return true
	})
	if locals := maxCallTemp + rangeTemp; locals+args >= maxFrameSize {
		return typesError(fset, decl.Pos(), "stack frame too large (>1GB): %d MB locals + %d MB args", locals>>20, args>>20)
	}
	return nil
}

func containsTypeParam(T types.Type) (found bool) {
	defer func() { recover() }()
	var visit func(T types.Type, depth int) bool
	visit = func(T types.Type, depth int) bool {
		if depth > 16 {
			return false
		}
		switch T := types.Unalias(T).(type) {
		case *types.TypeParam:
			return true
		case *types.Pointer:
			return visit(T.Elem(), depth+1)
		case *types.Array:
			return visit(T.Elem(), depth+1)
		case *types.Slice:
			return visit(T.Elem(), depth+1)
		case *types.Chan:
			return visit(T.Elem(), depth+1)
		case *types.Map:
			return visit(T.Key(), depth+1) || visit(T.Elem(), depth+1)
		case *types.Named:
			for i := 0; i < T.TypeArgs().Len(); i++ {
				if visit(T.TypeArgs().At(i), depth+1) {
					return true
				}
			}
		case *types.Struct:
			for i := 0; i < T.NumFields(); i++ {
				if visit(T.Field(i).Type(), depth+1) {
					return true
				}
			}
		}
		return false
	}
	return visit(T, 0)
}

// joinErrors joins errs into a single error (nil if there are none).
func joinErrors(errs []error) error {
	if len(errs) == 0 {
		return nil
	}
	return errors.Join(errs...)
}

func typeHasFlags(T types.Type, flags types.BasicInfo) bool {
	b, ok := types.Unalias(T).Underlying().(*types.Basic)
	return ok && b.Info()&flags != 0
}
