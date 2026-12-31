package types_test

import (
	"fmt"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

type mapImporter map[string]*types.Package

func (m mapImporter) Import(path string) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
	}
	if pkg, ok := m[path]; ok {
		return pkg, nil
	}
	return nil, fmt.Errorf("unknown import %q", path)
}

func buildTestCPackage() *types.Package {
	cpkg := types.NewPackage("c/demo", "demo")
	cpkg.MarkCPackage()

	u8 := types.Typ[types.Uint8]
	i8 := types.Typ[types.Int8]
	u16 := types.Typ[types.Uint16]
	i32 := types.Typ[types.Int32]
	uptr := types.Typ[types.Uintptr]
	voidPtr := types.Typ[types.UnsafePointer]
	cstr := types.NewPointer(i8)
	anyType := types.Universe.Lookup("any").Type()

	// Callback typedef: type recv_cb func(arg unsafe.Pointer, code int32) int32
	cbSig := types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(
			types.NewParam(token.NoPos, cpkg, "arg", voidPtr),
			types.NewParam(token.NoPos, cpkg, "code", i32),
		),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	)
	cbName := types.NewTypeName(token.NoPos, cpkg, "recv_cb", nil)
	cbType := types.NewNamed(cbName, cbSig, nil)
	types.SetCObjectMeta(cbName, &types.CObjectMeta{IsFuncPtr: true})
	cpkg.Scope().Insert(cbName)

	// Struct with lowercase fields, bitfields, volatile, union flag, and Go-keyword fields.
	fType := types.NewField(token.NoPos, cpkg, "type", u8, false)
	fDefault := types.NewField(token.NoPos, cpkg, "default", u8, false)
	fChan := types.NewField(token.NoPos, cpkg, "chan", u16, false)
	fFunc := types.NewField(token.NoPos, cpkg, "func", cbType, false)
	fReturn := types.NewField(token.NoPos, cpkg, "return", i32, false)
	fLen := types.NewField(token.NoPos, cpkg, "len", u16, false)
	fPayload := types.NewField(token.NoPos, cpkg, "payload", voidPtr, false)
	fName := types.NewField(token.NoPos, cpkg, "name", cstr, false)
	fBuf := types.NewField(token.NoPos, cpkg, "buf", types.NewPointer(u8), false)
	fFlags := types.NewField(token.NoPos, cpkg, "flags", u8, false)
	types.SetCObjectMeta(fPayload, &types.CObjectMeta{IsVoidPtr: true})
	types.SetCObjectMeta(fName, &types.CObjectMeta{IsCCharPtr: true, ConstPtr: true})
	types.SetCObjectMeta(fFlags, &types.CObjectMeta{BitOffset: 2, BitWidth: 3, Volatile: true})

	pktStruct := types.NewStruct([]*types.Var{
		fType, fDefault, fChan, fFunc, fReturn, fLen, fPayload, fName, fBuf, fFlags,
	}, nil)
	pktName := types.NewTypeName(token.NoPos, cpkg, "packet", nil)
	_ = types.NewNamed(pktName, pktStruct, nil)
	types.SetCObjectMeta(pktName, &types.CObjectMeta{
		TagKind:    types.CTagStruct,
		Packed:     true,
		ByteSize:   32,
		ByteAlign:  1,
		HeaderFile: "/inc/demo.h",
		HeaderLine: 42,
	})
	cpkg.Scope().Insert(pktName)

	// C type named after a Go keyword: `type` (e.g. `typedef uint32_t type;`)
	kwTypeName := types.NewTypeName(token.NoPos, cpkg, "type", nil)
	_ = types.NewNamed(kwTypeName, types.Typ[types.Uint32], nil)
	cpkg.Scope().Insert(kwTypeName)

	// C function named after a Go keyword: `select(fd int32) int32`
	selectFn := types.NewFunc(token.NoPos, cpkg, "select", types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "fd", i32)),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	))
	cpkg.Scope().Insert(selectFn)

	// Lowercase C function with void*, const char*, *[N]u8, opt-in []u8, and callback params.
	setupFn := types.NewFunc(token.NoPos, cpkg, "setup", types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(
			types.NewParam(token.NoPos, cpkg, "user", voidPtr),
			types.NewParam(token.NoPos, cpkg, "label", cstr),
			types.NewParam(token.NoPos, cpkg, "arr", types.NewPointer(u8)),
			types.NewParam(token.NoPos, cpkg, "slice_in", types.NewPointer(u8)),
			types.NewParam(token.NoPos, cpkg, "cb", cbType),
		),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	))
	types.SetCObjectMeta(setupFn, &types.CObjectMeta{
		ParamMeta: []types.CParamMeta{
			{IsVoidPtr: true},
			{IsCCharPtr: true, ConstPtr: true},
			{},
			{IsSlicePtr: true},
			{IsFuncPtr: true},
		},
	})
	cpkg.Scope().Insert(setupFn)

	// Variadic C function: snprintf(buf *int8, n uintptr, fmt *int8, args ...any) int32
	snprintfFn := types.NewFunc(token.NoPos, cpkg, "snprintf", types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(
			types.NewParam(token.NoPos, cpkg, "buf", cstr),
			types.NewParam(token.NoPos, cpkg, "n", uptr),
			types.NewParam(token.NoPos, cpkg, "fmt", cstr),
			types.NewParam(token.NoPos, cpkg, "args", types.NewSlice(anyType)),
		),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		true,
	))
	types.SetCObjectMeta(snprintfFn, &types.CObjectMeta{
		IsVariadic: true,
		ParamMeta: []types.CParamMeta{
			{},
			{},
			{IsCCharPtr: true, ConstPtr: true},
		},
	})
	cpkg.Scope().Insert(snprintfFn)

	// Tag vs function collision: `struct stat { st_size int32 }` + `func stat(path *int8, out *stat) int32`
	stSize := types.NewField(token.NoPos, cpkg, "st_size", i32, false)
	statStruct := types.NewStruct([]*types.Var{stSize}, nil)
	statTag := types.NewTypeName(token.NoPos, cpkg, "stat", nil)
	statType := types.NewNamed(statTag, statStruct, nil)
	types.SetCObjectMeta(statTag, &types.CObjectMeta{TagKind: types.CTagStruct})
	cpkg.InsertCTag(statTag)

	statFn := types.NewFunc(token.NoPos, cpkg, "stat", types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(
			types.NewParam(token.NoPos, cpkg, "path", cstr),
			types.NewParam(token.NoPos, cpkg, "out", types.NewPointer(statType)),
		),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	))
	cpkg.Scope().Insert(statFn)

	// Lowercase C constant & global variable.
	errOK := types.NewConst(token.NoPos, cpkg, "err_ok", i32, constant.MakeInt64(0))
	cpkg.Scope().Insert(errOK)

	globalName := types.NewVar(token.NoPos, cpkg, "global_name", cstr)
	types.SetCObjectMeta(globalName, &types.CObjectMeta{IsCCharPtr: true, Volatile: true})
	cpkg.Scope().Insert(globalName)

	// Hidden (static) C function must NOT be exported.
	hiddenFn := types.NewFunc(token.NoPos, cpkg, "internal_helper", types.NewSignatureType(nil, nil, nil, nil, nil, false))
	types.SetCObjectMeta(hiddenFn, &types.CObjectMeta{Hidden: true})
	cpkg.Scope().Insert(hiddenFn)

	cpkg.MarkComplete()
	return cpkg
}

func buildTestGoPackage() *types.Package {
	gpkg := types.NewPackage("example.com/gopkg", "gopkg")
	f := types.NewField(token.NoPos, gpkg, "Val", types.Typ[types.Int], false)
	st := types.NewStruct([]*types.Var{f}, nil)
	tn := types.NewTypeName(token.NoPos, gpkg, "Box", nil)
	_ = types.NewNamed(tn, st, nil)
	gpkg.Scope().Insert(tn)
	gpkg.MarkComplete()
	return gpkg
}

func checkSource(t *testing.T, src string) (*types.Info, []error) {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "main.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	var errs []error
	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	cfg := &types.Config{
		Importer: mapImporter{
			"c/demo":            buildTestCPackage(),
			"example.com/gopkg": buildTestGoPackage(),
		},
		Error: func(e error) {
			errs = append(errs, e)
		},
	}
	_, _ = cfg.Check("main", fset, []*ast.File{f}, info)
	return info, errs
}

func expectNoErrors(t *testing.T, errs []error) {
	t.Helper()
	if len(errs) > 0 {
		t.Fatalf("expected no type errors, got:\n%v", errs)
	}
}

func expectErrorContaining(t *testing.T, errs []error, substr string) {
	t.Helper()
	for _, e := range errs {
		if strings.Contains(e.Error(), substr) {
			return
		}
	}
	t.Fatalf("expected error containing %q, got: %v", substr, errs)
}

func TestCInteropValidUsage(t *testing.T) {
	src := `package main

import (
	"c/demo"
	"unsafe"
)

func topCallback(arg unsafe.Pointer, code int32) int32 {
	return code + 1
}

type wrapper struct {
	demo.packet
}

func useAll() {
	var t demo.type = 7
	_ = t

	rc := demo.select(3)
	rc2, err := demo.select(4)
	_, _, _ = rc, rc2, err

	var state int32 = 99
	var arr [16]uint8
	sl := make([]uint8, 8)
	const lbl = "const-label"

	// Non-capturing package-level function and non-capturing func literal.
	_ = demo.setup(&state, "hello", &arr, sl, topCallback)
	_ = demo.setup(&state, lbl, &arr, sl, func(arg unsafe.Pointer, code int32) int32 {
		local := code * 2
		return local + demo.err_ok
	})

	// Keyword fields in C struct literal & field access + C field assignments.
	pkt := demo.packet{
		type:    1,
		default: 2,
		chan:    3,
		func:    topCallback,
		return:  4,
		len:     16,
		payload: &state,
		name:    "pkt0",
		buf:     &arr,
	}
	pkt.type = 5
	pkt.payload = &arr
	pkt.name = "updated"
	pkt.buf = &arr
	pkt.func = func(arg unsafe.Pointer, code int32) int32 { return 0 }
	_ = pkt.default + pkt.flags + uint8(pkt.chan) + uint8(pkt.return) + uint8(pkt.len)

	// Embedded C struct inside a Go struct still allows C keyword field access.
	var w wrapper
	w.type = 10
	_ = w.default

	// C global assignment with string constant.
	demo.global_name = "global-str"

	// Variadic C call.
	var cbuf [64]int8
	n := demo.snprintf(&cbuf, 64, "v=%d s=%s", 42, "ok")
	_ = n

	// Tag vs function collision: struct stat vs stat().
	var st demo.stat
	st2 := demo.stat{st_size: 128}
	ptr := (*demo.stat)(unsafe.Pointer(&st2))
	s1 := demo.stat("/tmp/x", &st)
	s2, serr := demo.stat("/tmp/x", ptr)
	_, _, _ = s1, s2, serr
}
`
	_, errs := checkSource(t, src)
	expectNoErrors(t, errs)
}

func TestCInteropHiddenDeclarationRejected(t *testing.T) {
	src := `package main
import "c/demo"
func f() { demo.internal_helper() }
`
	_, errs := checkSource(t, src)
	expectErrorContaining(t, errs, "not exported")
}

func TestCInteropKeywordsRejectedOnNonCGo(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "non-C package selector",
			src:  `package main; import "example.com/gopkg"; var _ = gopkg.select`,
			want: "keyword select cannot be used as selector on non-C package",
		},
		{
			name: "non-C package qualified type",
			src:  `package main; import "example.com/gopkg"; var _ gopkg.type`,
			want: "keyword type cannot be used as selector on non-C package",
		},
		{
			name: "non-C struct selector",
			src:  `package main; import "example.com/gopkg"; func f(b gopkg.Box) { _ = b.type }`,
			want: "keyword type cannot be used as selector on non-C type",
		},
		{
			name: "non-C struct literal key",
			src:  `package main; import "example.com/gopkg"; var _ = gopkg.Box{type: 1}`,
			want: "keyword type cannot be used as field name in non-C struct literal",
		},
		{
			name: "map literal keyword key",
			src:  `package main; var _ = map[int]int{type: 1}`,
			want: "unexpected keyword type",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, errs := checkSource(t, tc.src)
			expectErrorContaining(t, errs, tc.want)
		})
	}
}

func TestCInteropAssignabilityScopedOnlyToC(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "Go void* does not accept *T",
			src:  `package main; import "unsafe"; func f() { var x int; var p unsafe.Pointer = &x; _ = p }`,
			want: "cannot use &x",
		},
		{
			name: "Go *int8 does not accept string literal",
			src:  `package main; func g(p *int8) {}; func f() { g("hello") }`,
			want: `cannot use "hello"`,
		},
		{
			name: "Go *uint8 does not accept *[4]uint8",
			src:  `package main; func g(p *uint8) {}; func f() { var a [4]uint8; g(&a) }`,
			want: "cannot use &a",
		},
		{
			name: "C *int8 rejects dynamic Go string variable",
			src:  `package main; import "c/demo"; func f(s string) { demo.global_name = s }`,
			want: "cannot use s",
		},
		{
			name: "C *uint8 rejects []uint8 without IsSlicePtr opt-in",
			src:  `package main; import "c/demo"; func f(sl []uint8) { var p demo.packet; p.buf = sl }`,
			want: "cannot use sl",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, errs := checkSource(t, tc.src)
			expectErrorContaining(t, errs, tc.want)
		})
	}
}

func TestCInteropRejectsCapturingClosuresAndMethodValues(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "capturing local variable in func literal",
			src: `package main
import ("c/demo"; "unsafe")
func f() {
	delta := int32(5)
	var a [4]uint8
	var s int32
	_ = demo.setup(&s, "x", &a, nil, func(arg unsafe.Pointer, code int32) int32 {
		return code + delta
	})
}`,
			want: "cannot pass capturing closure (captures delta)",
		},
		{
			name: "capturing parameter in struct literal field",
			src: `package main
import ("c/demo"; "unsafe")
func f(delta int32) {
	_ = demo.packet{
		func: func(arg unsafe.Pointer, code int32) int32 {
			return code + delta
		},
	}
}`,
			want: "cannot pass capturing closure (captures delta)",
		},
		{
			name: "method value captures receiver",
			src: `package main
import ("c/demo"; "unsafe")
type S struct{ k int32 }
func (s *S) handle(arg unsafe.Pointer, code int32) int32 { return code + s.k }
func f(s *S) {
	var p demo.packet
	p.func = s.handle
}`,
			want: "captures receiver",
		},
		{
			name: "Go func variable may capture state",
			src: `package main
import ("c/demo"; "unsafe")
func f(cb func(unsafe.Pointer, int32) int32) {
	var p demo.packet
	p.func = cb
}`,
			want: "may capture state",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, errs := checkSource(t, tc.src)
			expectErrorContaining(t, errs, tc.want)
		})
	}
}

func TestCInteropMetadataAccessors(t *testing.T) {
	cpkg := buildTestCPackage()
	pktObj := cpkg.Scope().Lookup("packet")
	meta := types.GetCObjectMeta(pktObj)
	if meta == nil {
		t.Fatal("expected non-nil CObjectMeta on demo.packet")
	}
	if !meta.Packed || meta.ByteSize != 32 || meta.ByteAlign != 1 || meta.HeaderFile != "/inc/demo.h" || meta.HeaderLine != 42 {
		t.Fatalf("unexpected CObjectMeta: %+v", meta)
	}
	st := pktObj.Type().Underlying().(*types.Struct)
	var flagsMeta *types.CObjectMeta
	for i := 0; i < st.NumFields(); i++ {
		if st.Field(i).Name() == "flags" {
			flagsMeta = types.GetCObjectMeta(st.Field(i))
		}
	}
	if flagsMeta == nil || flagsMeta.BitOffset != 2 || flagsMeta.BitWidth != 3 || !flagsMeta.Volatile {
		t.Fatalf("unexpected bitfield metadata: %+v", flagsMeta)
	}
}

func TestCInteropCallbackPointerCompatibility(t *testing.T) {
	cpkg := buildTestCPackage()
	i8 := types.Typ[types.Int8]
	i32 := types.Typ[types.Int32]
	innerCb := types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "x", i32)),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	)
	regCbSig := types.NewSignatureType(
		nil, nil, nil,
		types.NewTuple(
			types.NewParam(token.NoPos, cpkg, "name", types.NewPointer(i8)),
			types.NewParam(token.NoPos, cpkg, "out", types.NewPointer(i32)),
			types.NewParam(token.NoPos, cpkg, "cb", innerCb),
		),
		types.NewTuple(types.NewParam(token.NoPos, cpkg, "", i32)),
		false,
	)
	fReg := types.NewField(token.NoPos, cpkg, "reg", regCbSig, false)
	types.SetCObjectMeta(fReg, &types.CObjectMeta{IsFuncPtr: true})
	opsName := types.NewTypeName(token.NoPos, cpkg, "ops", nil)
	_ = types.NewNamed(opsName, types.NewStruct([]*types.Var{fReg}, nil), nil)
	cpkg.Scope().Insert(opsName)

	src := `package main
import ("c/demo"; "unsafe")
func myReg(name *byte, out unsafe.Pointer, cb unsafe.Pointer) int32 { return 0 }
func f() {
	var o demo.ops
	o.reg = myReg
}
`
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "test.go", src, 0)
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	var errs []error
	conf := types.Config{
		Importer: mapImporter{"c/demo": cpkg},
		Error:    func(e error) { errs = append(errs, e) },
	}
	_, _ = conf.Check("main", fset, []*ast.File{file}, nil)
	if len(errs) > 0 {
		t.Fatalf("unexpected errors: %v", errs)
	}
}
