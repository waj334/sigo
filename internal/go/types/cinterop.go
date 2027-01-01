package types

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	. "pkg.si-go.dev/sigo/internal/go/internal/types/errors"
	"pkg.si-go.dev/sigo/internal/go/token"
)

// CTagKind identifies a C tagged type namespace (struct, union, or enum).
type CTagKind uint8

const (
	CTagNone CTagKind = iota
	CTagStruct
	CTagUnion
	CTagEnum
)

// CParamMeta stores per-parameter C ABI and interop metadata on a C function
// or function-pointer declaration.
type CParamMeta struct {
	ConstPtr   bool // C `const T *` parameter (read-only borrow)
	NoEscape   bool // clang::noescape / non-escaping pointer parameter
	IsCCharPtr bool // C `const char *` or `char *` (accepts string constants)
	IsVoidPtr  bool // C `void *` or `const void *` (accepts any *T)
	IsSlicePtr bool // C `T *` opting into direct []T slice-to-pointer decay
	IsFuncPtr  bool // C function pointer (accepts non-capturing Go funcs)
	IsVAList   bool // C `va_list` / `__builtin_va_list` parameter
}

// CObjectMeta attaches C-language metadata to an Object belonging to a C
// package (types, fields, functions, variables, and constants).
type CObjectMeta struct {
	Hidden     bool         // static or explicitly unexported C declaration
	TagKind    CTagKind     // struct, union, or enum tag kind
	IsUnion    bool         // C union type (overlapping fields)
	Packed     bool         // __attribute__((packed))
	Volatile   bool         // volatile field or global variable
	ConstPtr   bool         // const T * field/var/param
	NoEscape   bool         // known non-escaping call or parameter
	IsVariadic bool         // C variadic function (...)
	IsInline   bool         // static inline / inline header function
	IsCCharPtr bool         // C `const char *` or `char *` field/var
	IsVoidPtr  bool         // C `void *` or `const void *` field/var
	IsSlicePtr bool         // C `T *` opting into direct []T decay
	IsFuncPtr  bool         // C function pointer field/var
	IsVAList   bool         // C `va_list` / `__builtin_va_list` type
	BitOffset  int          // bitfield bit offset within storage unit
	BitWidth   int          // bitfield width in bits (> 0 if bitfield)
	ByteOffset int64        // exact target byte offset from Clang layout (-1 if unset)
	ByteSize   int64        // exact target byte size from Clang layout (-1 if unset)
	ByteAlign  int64        // exact target byte alignment from Clang layout (-1 if unset)
	LinkName   string       // exact C/assembly link symbol name
	HeaderFile string       // originating C header file path
	HeaderLine int          // originating C header 1-based line number
	CGoHelper  string       // built-in upstream CGo helper ("CString", "CBytes", "GoString", "GoStringN", "GoBytes")
	ParamMeta  []CParamMeta // optional per-parameter metadata for C functions
}

// MarkCPackage marks pkg as a C header/interop package whose declarations and
// struct/union fields are exported by default unless marked Hidden.
func (pkg *Package) MarkCPackage() {
	if pkg != nil {
		pkg.isCPackage = true
	}
}

// IsCPackage reports whether pkg is a C header/interop package.
func (pkg *Package) IsCPackage() bool {
	return pkg != nil && pkg.isCPackage
}

// InsertCTag registers a C tag type (struct/union/enum) in pkg's secondary tag
// namespace so type-position lookups (e.g. `var s posix.stat`) can disambiguate
// when the package scope also holds a value/function with the same name
// (e.g. `posix.stat(path, &s)`).
func (pkg *Package) InsertCTag(tn *TypeName) {
	if pkg == nil || tn == nil {
		return
	}
	if pkg.cTags == nil {
		pkg.cTags = make(map[string]*TypeName)
	}
	pkg.cTags[tn.name] = tn
}

// LookupCTag looks up a C tag type in pkg's secondary tag namespace.
func (pkg *Package) LookupCTag(name string) *TypeName {
	if pkg == nil || pkg.cTags == nil {
		return nil
	}
	return pkg.cTags[name]
}

// SetCObjectMeta attaches C interop metadata to obj.
func SetCObjectMeta(obj Object, meta *CObjectMeta) {
	o := baseObject(obj)
	if o == nil || o.pkg == nil {
		return
	}
	if o.pkg.cMeta == nil {
		o.pkg.cMeta = make(map[*object]*CObjectMeta)
	}
	if meta == nil {
		delete(o.pkg.cMeta, o)
		return
	}
	o.pkg.cMeta[o] = meta
}

// GetCObjectMeta returns the C interop metadata attached to obj, or nil.
func GetCObjectMeta(obj Object) *CObjectMeta {
	o := baseObject(obj)
	if o == nil || o.pkg == nil || o.pkg.cMeta == nil {
		return nil
	}
	return o.pkg.cMeta[o]
}

// IsCObject reports whether obj belongs to a C package.
func IsCObject(obj Object) bool {
	return obj != nil && obj.Pkg() != nil && obj.Pkg().isCPackage
}

// IsCType reports whether t originates from a C package (including pointers,
// aliases, and anonymous nested C structs/unions).
func IsCType(t Type) bool {
	if t == nil {
		return false
	}
	t = Unalias(t)
	switch u := t.(type) {
	case *Named:
		return u.obj != nil && u.obj.pkg != nil && u.obj.pkg.isCPackage
	case *Pointer:
		return IsCType(u.base)
	case *Struct:
		for _, f := range u.fields {
			if f != nil && f.pkg != nil && f.pkg.isCPackage {
				return true
			}
		}
	}
	return false
}

func baseObject(obj Object) *object {
	switch o := obj.(type) {
	case *PkgName:
		if o != nil {
			return &o.object
		}
	case *Const:
		if o != nil {
			return &o.object
		}
	case *TypeName:
		if o != nil {
			return &o.object
		}
	case *Var:
		if o != nil {
			return &o.object
		}
	case *Func:
		if o != nil {
			return &o.object
		}
	case *Label:
		if o != nil {
			return &o.object
		}
	case *Builtin:
		if o != nil {
			return &o.object
		}
	case *Nil:
		if o != nil {
			return &o.object
		}
	}
	return nil
}

func (obj *object) isExportedObj() bool {
	if obj.pkg != nil && obj.pkg.isCPackage {
		if obj.pkg.cMeta != nil {
			if m := obj.pkg.cMeta[obj]; m != nil && m.Hidden {
				return false
			}
		}
		return true
	}
	return isExported(obj.name)
}

// lookupCSymbol resolves sel inside a C package, preferring C tag types in type
// positions when the ordinary package scope holds a non-type symbol of the same
// name (e.g. `struct stat` vs `stat()`).
func (pkg *Package) lookupCSymbol(sel string, wantType bool) Object {
	exp := pkg.scope.Lookup(sel)
	if wantType {
		if exp == nil {
			if tag := pkg.LookupCTag(sel); tag != nil {
				return tag
			}
			return nil
		}
		if _, isType := exp.(*TypeName); !isType {
			if tag := pkg.LookupCTag(sel); tag != nil {
				return tag
			}
		}
		return exp
	}
	if exp == nil {
		if tag := pkg.LookupCTag(sel); tag != nil {
			return tag
		}
	}
	return exp
}

// checkCKeywordPkgSelector rejects Go keywords used as selectors on non-C
// packages (the parser accepts them syntactically so C packages can expose
// symbols such as C.select, C.type, C.chan).
func (check *Checker) checkCKeywordPkgSelector(sel *ast.Ident, pkg *Package) bool {
	if !token.Lookup(sel.Name).IsKeyword() {
		return true
	}
	if pkg != nil && pkg.isCPackage {
		return true
	}
	check.errorf(sel, InvalidSyntaxTree, "keyword %s cannot be used as selector on non-C package %s", sel.Name, pkg.name)
	return false
}

// checkCKeywordValueSelector rejects Go keywords used as selectors on non-C
// receivers/types.
func (check *Checker) checkCKeywordValueSelector(sel *ast.Ident, recv Type, resolved Object) bool {
	if !token.Lookup(sel.Name).IsKeyword() {
		return true
	}
	if IsCObject(resolved) || (resolved == nil && IsCType(recv)) {
		return true
	}
	check.errorf(sel, InvalidSyntaxTree, "keyword %s cannot be used as selector on non-C type %s", sel.Name, recv)
	return false
}

// checkCKeywordStructField rejects Go keywords used as keyed struct literal
// field names on non-C structs.
func (check *Checker) checkCKeywordStructField(key *ast.Ident, base Type, resolved Object) bool {
	if !token.Lookup(key.Name).IsKeyword() {
		return true
	}
	if IsCObject(resolved) || (resolved == nil && IsCType(base)) {
		return true
	}
	check.errorf(key, InvalidLitField, "keyword %s cannot be used as field name in non-C struct literal of type %s", key.Name, base)
	return false
}

// tryResolveCTagStar handles `(*cpkg.tag)(ptr)` when `cpkg` has both a
// non-pointer symbol (e.g. `func stat`) and a C tag type (`struct stat`).
// Because `*expr` was evaluated with wantType=false, re-resolve as a type if
// `expr` is `cpkg.name`, `cpkg` has a C tag for `name`, and `x` is not a
// dereferenceable pointer.
func (check *Checker) tryResolveCTagStar(x *operand, expr ast.Expr) {
	if x.mode() == typexpr || x.mode() == invalid {
		return
	}
	if _, isPtr := x.typ().Underlying().(*Pointer); isPtr {
		return
	}
	sel, ok := ast.Unparen(expr).(*ast.SelectorExpr)
	if !ok {
		return
	}
	ident, ok := sel.X.(*ast.Ident)
	if !ok {
		return
	}
	pname, _ := check.lookup(ident.Name).(*PkgName)
	if pname == nil || !pname.imported.isCPackage {
		return
	}
	if pname.imported.LookupCTag(sel.Sel.Name) == nil {
		return
	}
	check.selector(x, sel, true)
}

// cCallArgAssignment type-checks argument i in a call to a C function or C
// function pointer, applying SiGo's scoped C interop assignability rules.
func (check *Checker) cCallArgAssignment(a *operand, T Type, callee Object, paramIdx int, variadic bool, totalParams int, context string) {
	meta := GetCObjectMeta(callee)
	var pmeta CParamMeta
	if meta != nil && paramIdx < len(meta.ParamMeta) {
		pmeta = meta.ParamMeta[paramIdx]
	}
	// Trailing arguments of a C variadic function (`...`) accept any valid
	// C-compatible value (including string constants which materialize as
	// string/cstring, pointers, and scalars).
	if variadic && paramIdx >= totalParams-1 {
		check.assignment(a, T, context)
		return
	}
	check.cAssignment(a, T, pmeta, context)
}

// cFieldAssignment type-checks an assignment to a C struct/union field or C
// global variable, applying SiGo's scoped C interop assignability rules.
func (check *Checker) cFieldAssignment(x *operand, T Type, targetObj Object, context string) {
	var pmeta CParamMeta
	if meta := GetCObjectMeta(targetObj); meta != nil {
		pmeta = CParamMeta{
			ConstPtr:   meta.ConstPtr,
			NoEscape:   meta.NoEscape,
			IsCCharPtr: meta.IsCCharPtr,
			IsVoidPtr:  meta.IsVoidPtr,
			IsSlicePtr: meta.IsSlicePtr,
			IsFuncPtr:  meta.IsFuncPtr,
		}
	}
	check.cAssignment(x, T, pmeta, context)
}

// cAssignment checks assigning operand x to C target type T in a C call
// argument, C struct literal field, or C field/global assignment.
func (check *Checker) cAssignment(x *operand, T Type, pmeta CParamMeta, context string) {
	check.singleValue(x)
	if !x.isValid() || T == nil || !isValid(T) {
		check.assignment(x, T, context)
		return
	}

	Tu := Unalias(T).Underlying()

	// Rule 1: C function pointer target — allow non-capturing Go functions and
	// function literals, and explicitly reject capturing closures / method values
	// / arbitrary Go func variables even when signatures match.
	if tsig, ok := Tu.(*Signature); ok {
		if x.isNil() {
			check.assignment(x, T, context)
			return
		}
		if basic, ok := Unalias(x.typ()).Underlying().(*Basic); ok && basic.kind == UnsafePointer {
			return
		}
		if xsig, ok := Unalias(x.typ()).Underlying().(*Signature); ok {
			if !cSignaturesCompatible(xsig, tsig) {
				check.assignment(x, T, context)
				return
			}
			if !check.verifyNonCapturingCFunc(x, context) {
				x.invalidate()
				return
			}
			return
		}
		check.assignment(x, T, context)
		return
	}

	// Rule 2: String constant / literal -> C `const char *` / `char *`.
	if x.mode() == constant_ && isString(x.typ()) && isCCharPtrType(T, pmeta.IsCCharPtr) {
		if isUntyped(x.typ()) {
			check.updateExprType(x.expr, Typ[String], false)
			x.typ_ = Typ[String]
		}
		return
	}

	// Rule 2b: runtime/cgo.VAList <-> C `va_list`.
	if (pmeta.IsVAList || isVAListType(T)) && isVAListType(x.typ()) {
		return
	}

	// Rule 3: mem.Ref[U] / mem.Mut[U] borrow handles -> C pointers.
	if kind, elemT := unpackMemBorrowType(x.typ()); kind != "" {
		isVoid := isCVoidPtrType(T, pmeta.IsVoidPtr)
		tptr, isPtr := Tu.(*Pointer)
		if isVoid || (isPtr && Identical(elemT, tptr.base)) {
			if kind == "Ref" && !pmeta.ConstPtr {
				check.errorf(x, IncompatibleAssign, "cannot pass read-only %s to mutable C pointer %s in %s (expected const C pointer or mem.Mut)", x.typ(), T, context)
				x.invalidate()
				return
			}
			return
		}
	}

	// Rule 4: Any `*U` -> C `void *` (`unsafe.Pointer`).
	if isCVoidPtrType(T, pmeta.IsVoidPtr) {
		if _, isPtr := Unalias(x.typ()).Underlying().(*Pointer); isPtr {
			return
		}
	}

	// Rule 5: unsafe.Pointer (void *), fixed-size array pointer `*[N]E`, or
	// opted-in `[]E` -> C `E *`.
	if tptr, ok := Tu.(*Pointer); ok {
		switch xu := Unalias(x.typ()).Underlying().(type) {
		case *Basic:
			if xu.kind == UnsafePointer {
				return
			}
		case *Pointer:
			if arr, ok := Unalias(xu.base).Underlying().(*Array); ok && Identical(arr.elem, tptr.base) {
				return
			}
		case *Slice:
			if pmeta.IsSlicePtr && Identical(xu.elem, tptr.base) {
				return
			}
		}
	}

	// Fallback to standard Go assignment rules (untyped numeric constants,
	// identical types, nil pointers, etc.).
	check.assignment(x, T, context)
}

func isCVoidPtrType(T Type, explicit bool) bool {
	if explicit {
		return true
	}
	b, ok := Unalias(T).Underlying().(*Basic)
	return ok && b.kind == UnsafePointer
}

// unpackMemBorrowType inspects t and returns ("Ref", elem) for mem.Ref[T] or
// ("Mut", elem) for mem.Mut[T], or ("", nil) otherwise.
func unpackMemBorrowType(t Type) (string, Type) {
	named, ok := Unalias(t).(*Named)
	if !ok || named == nil || named.obj == nil || named.obj.pkg == nil {
		return "", nil
	}
	if named.obj.pkg.path != "mem" {
		return "", nil
	}
	name := named.obj.name
	if name != "Ref" && name != "Mut" {
		return "", nil
	}
	targs := named.TypeArgs()
	if targs == nil || targs.Len() != 1 {
		return "", nil
	}
	return name, targs.At(0)
}

func isCCharPtrType(T Type, explicit bool) bool {
	if explicit {
		return true
	}
	p, ok := Unalias(T).Underlying().(*Pointer)
	if !ok {
		return false
	}
	b, ok := Unalias(p.base).Underlying().(*Basic)
	return ok && (b.kind == Int8 || b.kind == Uint8)
}

func isVAListType(t Type) bool {
	if t == nil {
		return false
	}
	named, ok := Unalias(t).(*Named)
	if !ok || named == nil || named.obj == nil || named.obj.pkg == nil {
		return false
	}
	if named.obj.pkg.path == "runtime/cgo" && named.obj.name == "VAList" {
		return true
	}
	if meta := GetCObjectMeta(named.obj); meta != nil && meta.IsVAList {
		return true
	}
	return false
}

func isCFuncPtrTypedef(t Type) bool {
	if t == nil {
		return false
	}
	if alias, ok := t.(*Alias); ok && alias != nil && alias.obj != nil && IsCObject(alias.obj) {
		if _, isSig := Unalias(t).Underlying().(*Signature); isSig {
			return true
		}
	}
	if named, ok := t.(*Named); ok && named != nil && named.obj != nil && IsCObject(named.obj) {
		if _, isSig := named.Underlying().(*Signature); isSig {
			return true
		}
	}
	return false
}

func isCgoVarArgsType(t Type) bool {
	if t == nil {
		return false
	}
	named, ok := Unalias(t).(*Named)
	return ok && named != nil && named.obj != nil && named.obj.pkg != nil &&
		named.obj.pkg.path == "runtime/cgo" && named.obj.name == "VarArgs"
}

func cSignaturesCompatible(a, b *Signature) bool {
	// Allow a Go function with trailing `cgo.VarArgs` to match a C variadic
	// function pointer (`void (*)(..., ...)`).
	aParams := a.params.Len()
	aVar := a.variadic
	if !aVar && aParams > 0 && isCgoVarArgsType(a.params.vars[aParams-1].typ) {
		aParams--
		aVar = true
	}
	bParams := b.params.Len()
	bVar := b.variadic
	if bVar && bParams > 0 {
		// C variadic signatures in cimport append a synthetic `args ...any` param.
		bParams--
	}
	if aVar != bVar {
		return false
	}
	if aParams != bParams || a.results.Len() != b.results.Len() {
		return false
	}
	for i := 0; i < aParams; i++ {
		if !cParamCompatible(a.params.vars[i].typ, b.params.vars[i].typ) {
			return false
		}
	}
	for i := 0; i < a.results.Len(); i++ {
		if !cParamCompatible(a.results.vars[i].typ, b.results.vars[i].typ) {
			return false
		}
	}
	return true
}

func cParamCompatible(goParam, cParam Type) bool {
	if Identical(goParam, cParam) {
		return true
	}
	if isVAListType(goParam) && isVAListType(cParam) {
		return true
	}
	// C pointer (`*T`, `void *`) and C function-pointer (`void (*)(...)`)
	// parameters/results are all single raw pointers in the C ABI. Allow Go
	// callbacks to use `unsafe.Pointer` (or `*byte` for C `char *`).
	goU := Unalias(goParam).Underlying()
	cU := Unalias(cParam).Underlying()
	if b, ok := goU.(*Basic); ok && b.kind == UnsafePointer {
		switch cU.(type) {
		case *Pointer, *Signature:
			return true
		}
	}
	if gp, ok := goU.(*Pointer); ok {
		if cp, ok := cU.(*Pointer); ok {
			gb, gok := Unalias(gp.base).Underlying().(*Basic)
			cb, cok := Unalias(cp.base).Underlying().(*Basic)
			if gok && cok && (gb.kind == Int8 || gb.kind == Uint8) && (cb.kind == Int8 || cb.kind == Uint8) {
				return true
			}
		}
	}
	return false
}

// verifyNonCapturingCFunc checks that x represents a non-capturing function
// suitable for passing as a C function pointer. For *ast.FuncLit, the body
// capture check is scheduled with check.later so it runs after check.funcLit's
// delayed body type-checking completes.
func (check *Checker) verifyNonCapturingCFunc(x *operand, context string) bool {
	if x.expr == nil {
		return true
	}
	expr := ast.Unparen(x.expr)

	// Already a C-originated function, C function-pointer typedef, or `cgo.Func[Fn](ptr)`.
	if IsCObject(x.cObj) || IsCType(x.typ()) || isCFuncPtrTypedef(x.typ()) {
		return true
	}
	if call, ok := expr.(*ast.CallExpr); ok {
		if idx, ok := call.Fun.(*ast.IndexExpr); ok {
			if sel, ok := idx.X.(*ast.SelectorExpr); ok {
				if id, ok := sel.X.(*ast.Ident); ok {
					if pname, ok := check.lookup(id.Name).(*PkgName); ok && pname.imported != nil &&
						pname.imported.path == "runtime/cgo" && sel.Sel.Name == "Func" {
						return true
					}
				}
			}
		}
	}

	switch e := expr.(type) {
	case *ast.FuncLit:
		litSig, _ := x.typ().Underlying().(*Signature)
		if litSig == nil || litSig.scope == nil || e.Body == nil {
			return true
		}
		litScope := litSig.scope
		pkgScope := check.pkg.scope
		check.later(func() {
			if captured := check.findCapturedVar(e.Body, litScope, pkgScope); captured != nil {
				check.errorf(e, IncompatibleAssign, "cannot pass capturing closure (captures %s) as C function pointer in %s", captured.Name(), context)
			}
		}).describef(e, "c callback capture check")
		return true

	case *ast.Ident:
		obj := check.lookup(e.Name)
		if fn, ok := obj.(*Func); ok && fn.typ.(*Signature).recv == nil {
			return true
		}
		check.errorf(x, IncompatibleAssign, "cannot pass Go function variable %s as C function pointer in %s (may capture state)", e.Name, context)
		return false

	case *ast.SelectorExpr:
		// Qualified package-level function: pkg.FuncName
		if ident, ok := e.X.(*ast.Ident); ok {
			if pname, ok := check.lookup(ident.Name).(*PkgName); ok {
				if exp := pname.imported.scope.Lookup(e.Sel.Name); exp != nil {
					if _, isFunc := exp.(*Func); isFunc {
						return true
					}
				}
			}
		}
		// Method expression vs method value.
		if check.Selections != nil {
			if sel := check.Selections[e]; sel != nil {
				switch sel.Kind() {
				case MethodExpr:
					return true
				case MethodVal:
					check.errorf(x, IncompatibleAssign, "cannot pass method value %s as C function pointer in %s (captures receiver)", ExprString(e), context)
					return false
				}
			}
		}
		check.errorf(x, IncompatibleAssign, "cannot pass Go function value %s as C function pointer in %s (may capture state)", ExprString(e), context)
		return false

	default:
		check.errorf(x, IncompatibleAssign, "cannot pass Go function value %s as C function pointer in %s (may capture state)", ExprString(expr), context)
		return false
	}
}

// findCapturedVar inspects body and returns the first local variable/parameter
// declared outside litScope (and not at package or universe scope) referenced
// within body, or nil if body is non-capturing.
func (check *Checker) findCapturedVar(body *ast.BlockStmt, litScope, pkgScope *Scope) *Var {
	var captured *Var
	var walk func(n ast.Node)
	walk = func(n ast.Node) {
		if captured != nil || n == nil {
			return
		}
		ast.Inspect(n, func(cur ast.Node) bool {
			if captured != nil || cur == nil {
				return false
			}
			switch node := cur.(type) {
			case *ast.SelectorExpr:
				// Only inspect receiver X; Sel is a field/method/pkg member, never a captured local.
				walk(node.X)
				return false
			case *ast.KeyValueExpr:
				// Skip struct literal field key if it resolves to a struct field (parent == nil).
				if id, ok := node.Key.(*ast.Ident); ok {
					if check.Uses != nil {
						if v, ok := check.Uses[id].(*Var); ok && v.parent != nil {
							if !scopeContains(litScope, v.parent) && v.parent != pkgScope && v.parent != Universe {
								captured = v
								return false
							}
						}
					}
				} else {
					walk(node.Key)
				}
				walk(node.Value)
				return false
			case *ast.LabeledStmt:
				walk(node.Stmt)
				return false
			case *ast.BranchStmt:
				return false
			case *ast.Ident:
				captured = check.capturedVarForIdent(node, litScope, pkgScope)
			}
			return captured == nil
		})
	}
	walk(body)
	return captured
}

func (check *Checker) capturedVarForIdent(id *ast.Ident, litScope, pkgScope *Scope) *Var {
	if id.Name == "_" {
		return nil
	}
	var obj Object
	if check.Uses != nil {
		obj = check.Uses[id]
	} else if sc := litScope.Innermost(id.Pos()); sc != nil {
		_, obj = sc.LookupParent(id.Name, id.Pos())
	}
	v, ok := obj.(*Var)
	if !ok || v.parent == nil || v.parent == pkgScope || v.parent == Universe {
		return nil
	}
	if scopeContains(litScope, v.parent) {
		return nil
	}
	return v
}

func scopeContains(outer, inner *Scope) bool {
	for s := inner; s != nil; s = s.parent {
		if s == outer {
			return true
		}
	}
	return false
}
