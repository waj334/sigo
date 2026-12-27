package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestThunkTailCallsAndNilChecks verifies that value-receiver __iface_thunk.*
// wrappers and promoted value-receiver __iface_ptr_nilcheck.* wrappers emit
// tail calls with nil-receiver guards, and that promoted trampolines tail-call
// the underlying embedded method.
func TestThunkTailCallsAndNilChecks(t *testing.T) {
	const src = `package main

type Caller interface {
	ValMethod(x int) int
	PromoMethod(x int) int
}

type Inner struct{ bias int }

//go:noinline
func (in Inner) PromoMethod(x int) int { return in.bias + x }

type Outer struct {
	pad int
	Inner
}

//go:noinline
func (o Outer) ValMethod(x int) int { return o.pad + x }

//go:noinline
//sigo:export
func invoke(c Caller, x int) int {
	return c.ValMethod(x) + c.PromoMethod(x)
}

func main() {
	var o Outer
	_ = invoke(&o, 5)
}
`

	ir := compileToLLVMIRWithOpt(t, "thunks_tail.go", src, "0")

	// Value-receiver thunk must check for nil receiver and tail-call main.Outer.ValMethod.
	thunkBody := extractLLVMFuncBody(t, ir, "__iface_thunk.main.Outer.ValMethod")
	if !strings.Contains(thunkBody, "@runtime.panicmem(") {
		t.Errorf("expected __iface_thunk.main.Outer.ValMethod to check nil receiver via runtime.panicmem:\n%s", thunkBody)
	}
	if !strings.Contains(thunkBody, "tail call i32 @main.Outer.ValMethod(") {
		t.Errorf("expected __iface_thunk.main.Outer.ValMethod to emit tail call:\n%s", thunkBody)
	}

	// Promoted value-receiver method must get a __iface_ptr_nilcheck.* tail thunk
	// AND the promoted trampoline itself must tail-call main.Inner.PromoMethod.
	nilThunkRe := regexp.MustCompile(`define private i32 @(__iface_ptr_nilcheck\.[^\s(]+)\(`)
	nm := nilThunkRe.FindStringSubmatch(ir)
	if nm == nil {
		t.Fatalf("expected __iface_ptr_nilcheck.* wrapper for promoted value-receiver method")
	}
	nilThunkBody := extractLLVMFuncBody(t, ir, nm[1])
	if !strings.Contains(nilThunkBody, "@runtime.panicmem(") || !strings.Contains(nilThunkBody, "tail call i32 @") {
		t.Errorf("expected %s to nil-check and tail-call promoted trampoline:\n%s", nm[1], nilThunkBody)
	}

	promoSym := strings.TrimPrefix(nm[1], "__iface_ptr_nilcheck.")
	promoBody := extractLLVMFuncBody(t, ir, promoSym)
	if !strings.Contains(promoBody, "tail call i32 @main.Inner.PromoMethod(") {
		t.Errorf("expected promoted trampoline @%s to tail-call @main.Inner.PromoMethod:\n%s", promoSym, promoBody)
	}
}

// TestInterfaceLookUpLICMAttributes verifies that runtime.interfaceLookUpNonNil
// carries memory(read)+nounwind+willreturn on its definition and
// memory(none)+nounwind+willreturn at InterfaceCallOp call sites so LLVM LICM
// and GVN can hoist and CSE lookups across loops and mutations.
func TestInterfaceLookUpLICMAttributes(t *testing.T) {
	const src = `package main

type Sink interface {
	Put(x int)
}

type S1 struct{ a int }
func (s *S1) Put(x int) { s.a += x }
type S2 struct{ a int }
func (s *S2) Put(x int) { s.a += x }
type S3 struct{ a int }
func (s *S3) Put(x int) { s.a += x }
type S4 struct{ a int }
func (s *S4) Put(x int) { s.a += x }

//go:noinline
//sigo:export
func writeLoop(s Sink, n int) {
	for i := 0; i < n; i++ {
		s.Put(i)
	}
}

func main() {
	var a S1
	var b S2
	var c S3
	var d S4
	writeLoop(&a, 1)
	writeLoop(&b, 1)
	writeLoop(&c, 1)
	writeLoop(&d, 1)
}
`

	ir := compileToLLVMIRWithOpt(t, "licm_lookup.go", src, "2")

	// Check attribute group on runtime.interfaceLookUpNonNil definition.
	defRe := regexp.MustCompile(`(?m)^define ptr @runtime\.interfaceLookUpNonNil\([^)]*\) #(\d+)`)
	dm := defRe.FindStringSubmatch(ir)
	if dm == nil {
		t.Fatalf("expected attribute group on @runtime.interfaceLookUpNonNil definition")
	}
	attrRe := regexp.MustCompile(`(?m)^attributes #` + dm[1] + ` = \{([^}]*)\}`)
	am := attrRe.FindStringSubmatch(ir)
	if am == nil || !strings.Contains(am[1], "nounwind") || !strings.Contains(am[1], "willreturn") || !strings.Contains(am[1], "memory(read") {
		t.Errorf("expected nounwind + willreturn + memory(read...) on @runtime.interfaceLookUpNonNil, got %v", am)
	}

	// Check call-site attribute group on call @runtime.interfaceLookUpNonNil in main.writeLoop.
	loopBody := extractLLVMFuncBody(t, ir, "main.writeLoop")
	callRe := regexp.MustCompile(`call ptr @runtime\.interfaceLookUpNonNil\([^)]*\) #(\d+)`)
	cm := callRe.FindStringSubmatch(loopBody)
	if cm == nil {
		t.Fatalf("expected call-site attribute group on @runtime.interfaceLookUpNonNil in main.writeLoop:\n%s", loopBody)
	}
	callAttrRe := regexp.MustCompile(`(?m)^attributes #` + cm[1] + ` = \{([^}]*)\}`)
	cam := callAttrRe.FindStringSubmatch(ir)
	if cam == nil || !strings.Contains(cam[1], "nounwind") || !strings.Contains(cam[1], "willreturn") || !strings.Contains(cam[1], "memory(none)") {
		t.Errorf("expected call-site nounwind + willreturn + memory(none) on @runtime.interfaceLookUpNonNil, got %v", cam)
	}
}

// TestConstantStructAndDirectScalarBoxing verifies zero-heap-allocation .rodata
// boxing for constant struct errors and direct-in-word zero-alloc boxing (with
// __iface_direct_thunk.* tail thunks) for runtime scalars up to pointer width.
func TestConstantStructAndDirectScalarBoxing(t *testing.T) {
	const src = `package main

type MyErr struct {
	code int
	msg  string
}

func (e MyErr) Error() string { return e.msg }

type ErrCode int

//go:noinline
func (c ErrCode) Error() string {
	if c == 0 {
		return "ok"
	}
	return "err"
}

type FloatErr float32

//go:noinline
func (f FloatErr) Error() string {
	if f == 0 {
		return "zero"
	}
	return "nonzero"
}

//go:noinline
//sigo:export
func returnConstStructErr() error {
	return MyErr{code: 42, msg: "bad"}
}

//go:noinline
//sigo:export
func boxRuntimeBool(b bool) any { return b }

//go:noinline
//sigo:export
func boxRuntimeByte(x uint8) any { return x }

//go:noinline
//sigo:export
func boxRuntimeInt8(x int8) any { return x }

//go:noinline
//sigo:export
func boxRuntimeInt16(x int16) any { return x }

//go:noinline
//sigo:export
func boxRuntimeInt(x int) any { return x }

//go:noinline
//sigo:export
func boxRuntimeFloat32(x float32) any { return x }

//go:noinline
//sigo:export
func boxNamedErrCode(c ErrCode) error { return c }

//go:noinline
//sigo:export
func boxNamedFloatErr(f FloatErr) error { return f }

//go:noinline
//sigo:export
func callErr(e error) string { return e.Error() }

func main() {
	_ = callErr(returnConstStructErr())
	_ = boxRuntimeBool(true)
	_ = boxRuntimeByte(7)
	_ = boxRuntimeInt8(-3)
	_ = boxRuntimeInt16(-1000)
	_ = boxRuntimeInt(123456)
	_ = boxRuntimeFloat32(3.5)
	_ = callErr(boxNamedErrCode(ErrCode(9)))
	_ = callErr(boxNamedFloatErr(FloatErr(1.25)))
}
`

	ir := compileToLLVMIRWithOpt(t, "boxing_direct.go", src, "0")

	for _, fn := range []string{
		"main.returnConstStructErr",
		"main.boxRuntimeBool",
		"main.boxRuntimeByte",
		"main.boxRuntimeInt8",
		"main.boxRuntimeInt16",
		"main.boxRuntimeInt",
		"main.boxRuntimeFloat32",
		"main.boxNamedErrCode",
		"main.boxNamedFloatErr",
	} {
		body := extractLLVMFuncBody(t, ir, fn)
		if strings.Contains(body, "@runtime.alloc(") {
			t.Errorf("expected %s to box without runtime.alloc:\n%s", fn, body)
		}
	}

	// Direct-in-word scalar value-receiver thunks must unpack directly without
	// nil checks or memory loads and tail-call the target method.
	for _, sym := range []string{
		"__iface_direct_thunk.main.ErrCode.Error",
		"__iface_direct_thunk.main.FloatErr.Error",
	} {
		body := extractLLVMFuncBody(t, ir, sym)
		if strings.Contains(body, "@runtime.panicmem(") {
			t.Errorf("expected direct scalar thunk %s not to emit nil-pointer panic:\n%s", sym, body)
		}
		if strings.Contains(body, " load ") {
			t.Errorf("expected direct scalar thunk %s not to load receiver from memory:\n%s", sym, body)
		}
		if !strings.Contains(body, "tail call ") {
			t.Errorf("expected direct scalar thunk %s to emit tail call:\n%s", sym, body)
		}
	}
}
