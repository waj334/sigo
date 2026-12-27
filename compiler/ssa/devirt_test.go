package ssa

import (
	"strings"
	"testing"
)

// TestDevirtLocalAndInlineSynergy verifies Phase A local devirtualization,
// non-empty interface TypeAssertOp folding (the io.WriteString pattern),
// ChangeInterfaceOp / uniform-BlockArgument propagation, round-2 inlining,
// and -O0 opt-out.
func TestDevirtLocalAndInlineSynergy(t *testing.T) {
	const src = `package main

type Writer interface {
	Write(p []byte) int
}

type StringWriter interface {
	WriteString(s string) int
}

type ReadWriter interface {
	Writer
	Read(p []byte) int
}

type FastBuf struct {
	n int
}

func (b *FastBuf) Write(p []byte) int {
	b.n += len(p)
	return len(p)
}

func (b *FastBuf) WriteString(s string) int {
	b.n += len(s)
	return len(s)
}

func (b *FastBuf) Read(p []byte) int {
	return b.n
}

type SlowBuf struct {
	n int
}

func (b *SlowBuf) Write(p []byte) int {
	b.n += len(p)
	return len(p)
}

//sigo:export
func writeStringHelper(w Writer, s string) int {
	if sw, ok := w.(StringWriter); ok {
		return sw.WriteString(s)
	}
	return w.Write([]byte(s))
}

//go:noinline
//sigo:export
func useFastBuf(s string) int {
	var b FastBuf
	return writeStringHelper(&b, s)
}

//go:noinline
//sigo:export
func useSlowBuf(s string) int {
	var b SlowBuf
	return writeStringHelper(&b, s)
}

//go:noinline
//sigo:export
func useChangeAndMerge(cond bool, p []byte) int {
	var a, b FastBuf
	var rw ReadWriter
	if cond {
		rw = &a
	} else {
		rw = &b
	}
	var w Writer = rw
	return w.Write(p)
}

func main() {
	_ = useFastBuf("hello")
	_ = useSlowBuf("world")
	_ = useChangeAndMerge(true, []byte{1, 2, 3})
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_local.go", src, "2")

	fastBody := extractLLVMFuncBody(t, irO2, "main.useFastBuf")
	if strings.Contains(fastBody, "runtime.interfaceAssert") {
		t.Errorf("-O2: expected useFastBuf to fold w.(StringWriter), still found runtime.interfaceAssert:\n%s", fastBody)
	}
	if strings.Contains(fastBody, "runtime.interfaceLookUp") || strings.Contains(fastBody, "!invariant.load") {
		t.Errorf("-O2: expected useFastBuf to devirtualize WriteString:\n%s", fastBody)
	}

	slowBody := extractLLVMFuncBody(t, irO2, "main.useSlowBuf")
	if strings.Contains(slowBody, "runtime.interfaceAssert") {
		t.Errorf("-O2: expected useSlowBuf to fold w.(StringWriter) to false, still found runtime.interfaceAssert:\n%s", slowBody)
	}
	if strings.Contains(slowBody, "runtime.interfaceLookUp") || strings.Contains(slowBody, "!invariant.load") {
		t.Errorf("-O2: expected useSlowBuf to devirtualize Write:\n%s", slowBody)
	}

	mergeBody := extractLLVMFuncBody(t, irO2, "main.useChangeAndMerge")
	if strings.Contains(mergeBody, "runtime.interfaceLookUp") || strings.Contains(mergeBody, "!invariant.load") {
		t.Errorf("-O2: expected useChangeAndMerge to devirtualize through ChangeInterface+BlockArg:\n%s", mergeBody)
	}

	// At -O0, DevirtualizePass is disabled so debugging remains 1:1 (retains itab dispatch).
	irO0 := compileToLLVMIRWithOpt(t, "devirt_local.go", src, "0")
	helperO0 := extractLLVMFuncBody(t, irO0, "main.writeStringHelper")
	if !strings.Contains(helperO0, "!invariant.load") {
		t.Errorf("-O0: expected writeStringHelper to retain indirect itab dispatch at -O0:\n%s", helperO0)
	}
}

// TestDevirtRTAMonomorphicAndPolymorphic verifies whole-program RTA:
// - monomorphic direct call without runtime.interfaceLookUp
// - static interface-subset filtering (ReadCloser vs Reader)
// - 2-way & 3-way inline polymorphic dispatch at -O2
// - -Oz polymorphic cap at K=2
// - 4-way exceeds default K=3 and keeps runtime.interfaceLookUp
func TestDevirtRTAMonomorphicAndPolymorphic(t *testing.T) {
	const src = `package main

type Reader interface {
	Read() int
}

type ReadCloser interface {
	Read() int
	Close() int
}

type R1 struct{ v int }
func (r *R1) Read() int  { return r.v + 1 }
func (r *R1) Close() int { return r.v + 10 }

type R2 struct{ v int }
func (r *R2) Read() int { return r.v + 2 }

type R3 struct{ v int }
func (r *R3) Read() int { return r.v + 3 }

type FourWay interface {
	Tag() int
}

type F1 struct{}
func (F1) Tag() int { return 1 }
type F2 struct{}
func (F2) Tag() int { return 2 }
type F3 struct{}
func (F3) Tag() int { return 3 }
type F4 struct{}
func (F4) Tag() int { return 4 }

//go:noinline
//sigo:export
func callReadCloser(rc ReadCloser) int {
	return rc.Read() + rc.Close()
}

//go:noinline
//sigo:export
func callReader(r Reader) int {
	return r.Read()
}

//go:noinline
//sigo:export
func callFourWay(f FourWay) int {
	return f.Tag()
}

func main() {
	var r1 R1
	var r2 R2
	var r3 R3
	_ = callReadCloser(&r1)
	_ = callReader(&r1)
	_ = callReader(&r2)
	_ = callReader(&r3)
	_ = callFourWay(F1{})
	_ = callFourWay(F2{})
	_ = callFourWay(F3{})
	_ = callFourWay(F4{})
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_rta.go", src, "2")

	// ReadCloser only has 1 implementer (*R1) -> monomorphic devirtualization.
	rcBody := extractLLVMFuncBody(t, irO2, "main.callReadCloser")
	if strings.Contains(rcBody, "runtime.interfaceLookUp") || strings.Contains(rcBody, "!invariant.load") {
		t.Errorf("-O2: expected callReadCloser (monomorphic via subset filtering) to eliminate indirect dispatch:\n%s", rcBody)
	}

	// Reader has 3 implementers (*R1, *R2, *R3) -> 3-way inline polymorphic at -O2.
	readerO2 := extractLLVMFuncBody(t, irO2, "main.callReader")
	if strings.Contains(readerO2, "runtime.interfaceLookUp") || strings.Contains(readerO2, "!invariant.load") {
		t.Errorf("-O2: expected callReader (3-way polymorphic) to eliminate indirect dispatch:\n%s", readerO2)
	}

	// FourWay has 4 implementers -> exceeds K=3, keeps O(1) itab dispatch.
	fourBody := extractLLVMFuncBody(t, irO2, "main.callFourWay")
	if !strings.Contains(fourBody, "!invariant.load") {
		t.Errorf("-O2: expected callFourWay (4-way > K=3) to retain indirect itab dispatch:\n%s", fourBody)
	}

	// At -Oz, polymorphic cap is K=2: monomorphic ReadCloser still devirtualizes,
	// while 3-way Reader keeps O(1) itab dispatch.
	irOz := compileToLLVMIRWithOpt(t, "devirt_rta.go", src, "z")
	rcOz := extractLLVMFuncBody(t, irOz, "main.callReadCloser")
	if strings.Contains(rcOz, "runtime.interfaceLookUp") || strings.Contains(rcOz, "!invariant.load") {
		t.Errorf("-Oz: expected monomorphic callReadCloser to eliminate indirect dispatch:\n%s", rcOz)
	}
	readerOz := extractLLVMFuncBody(t, irOz, "main.callReader")
	if !strings.Contains(readerOz, "!invariant.load") {
		t.Errorf("-Oz: expected 3-way callReader to retain indirect itab dispatch under -Oz cap:\n%s", readerOz)
	}
}

// TestDevirtGoAndDefer verifies devirtualization of `go` and `defer` interface
// calls, direct CallPass wrapper emission (no runtime.interfaceLookUp), and
// deferred pointer-to-value helper thunk generation for (*U) value receivers.
func TestDevirtGoAndDefer(t *testing.T) {
	const src = `package main

type Runner interface {
	Run(x int)
}

type PtrRunner struct {
	total int
}

//go:noinline
func (r *PtrRunner) Run(x int) {
	r.total += x
}

type ValRunner struct {
	base int
}

//go:noinline
func (v ValRunner) Run(x int) {
	_ = v.base + x
}

type ValOnly interface {
	Step(x int)
}

//go:noinline
func (v ValRunner) Step(x int) {
	_ = v.base + x
}

//go:noinline
//sigo:export
func launchPtr(r Runner) {
	go r.Run(1)
	defer r.Run(2)
}

//go:noinline
//sigo:export
func launchPtrToVal(v ValOnly) {
	go v.Step(3)
	defer v.Step(4)
}

func main() {
	var p PtrRunner
	launchPtr(&p)
	var v ValRunner
	launchPtrToVal(&v)
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_go_defer.go", src, "2")

	// Neither main.launchPtr, main.launchPtrToVal, nor any generated
	// _call_wrapper_ / _defer_wrapper_ should call runtime.interfaceLookUp,
	// because both interfaces are devirtualized to direct symbol calls.
	for _, fn := range []string{"main.launchPtr", "main.launchPtrToVal"} {
		body := extractLLVMFuncBody(t, irO2, fn)
		if strings.Contains(body, "runtime.interfaceLookUp") {
			t.Errorf("-O2: expected %s to eliminate runtime.interfaceLookUp:\n%s", fn, body)
		}
	}
	for _, line := range strings.Split(irO2, "\n") {
		if strings.HasPrefix(line, "define ") && (strings.Contains(line, "_call_wrapper_") || strings.Contains(line, "_defer_wrapper_")) {
			at := strings.Index(line, "@")
			paren := strings.Index(line[at:], "(")
			sym := strings.Trim(line[at+1:at+paren], "\"")
			body := extractLLVMFuncBody(t, irO2, sym)
			if strings.Contains(body, "runtime.interfaceLookUp") {
				t.Errorf("-O2: expected devirtualized wrapper @%s to call callee directly without runtime.interfaceLookUp:\n%s", sym, body)
			}
		}
	}

	// (*ValRunner).Step is a value-receiver method called on a pointer *ValRunner,
	// so DevirtualizePass must emit the deferred nil-check + load helper thunk.
	if !strings.Contains(irO2, "__devirt_ptr_val_thunk.") {
		t.Errorf("-O2: expected __devirt_ptr_val_thunk helper for deferred/spawned (*ValRunner).Step")
	}
}

// TestDevirtPromotedAndGeneric verifies devirtualization of promoted embedded
// struct methods and instantiated generic concrete types.
func TestDevirtPromotedAndGeneric(t *testing.T) {
	const src = `package main

type Getter interface {
	Get() int
}

type Inner struct {
	val int
}

func (in Inner) Get() int {
	return in.val + 5
}

type Outer struct {
	pad int
	Inner
}

type Box[T any] struct {
	elem T
}

type Unwrapper interface {
	Unwrap() int
}

func (b *Box[T]) Unwrap() int {
	return 77
}

//go:noinline
//sigo:export
func readGetter(g Getter) int {
	return g.Get()
}

//go:noinline
//sigo:export
func readUnwrapper(u Unwrapper) int {
	return u.Unwrap()
}

func main() {
	o := &Outer{pad: 1, Inner: Inner{val: 40}}
	_ = readGetter(o)
	b := &Box[int]{elem: 10}
	_ = readUnwrapper(b)
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_promoted_generic.go", src, "2")

	gBody := extractLLVMFuncBody(t, irO2, "main.readGetter")
	if strings.Contains(gBody, "runtime.interfaceLookUp") {
		t.Errorf("-O2: expected promoted method readGetter to devirtualize:\n%s", gBody)
	}

	uBody := extractLLVMFuncBody(t, irO2, "main.readUnwrapper")
	if strings.Contains(uBody, "runtime.interfaceLookUp") {
		t.Errorf("-O2: expected generic concrete type readUnwrapper to devirtualize:\n%s", uBody)
	}
}

// TestDevirtEscapeElimination verifies that devirtualizing + inlining a helper
// taking an interface allows HeapEscapePass to keep the boxed struct on the stack.
func TestDevirtEscapeElimination(t *testing.T) {
	const src = `package main

type Adder interface {
	Add(x int) int
}

type Counter struct {
	n int
}

func (c *Counter) Add(x int) int {
	c.n += x
	return c.n
}

func applyAdd(a Adder, x int) int {
	return a.Add(x)
}

//go:noinline
//sigo:export
func stackOnly(x int) int {
	c := Counter{n: 10}
	return applyAdd(&c, x)
}

func main() {
	_ = stackOnly(5)
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_escape.go", src, "2")
	body := extractLLVMFuncBody(t, irO2, "main.stackOnly")
	if strings.Contains(body, "runtime.interfaceLookUp") {
		t.Errorf("-O2: expected stackOnly to devirtualize applyAdd:\n%s", body)
	}
	if strings.Contains(body, "@runtime.alloc(") {
		t.Errorf("-O2: expected devirtualized Counter in stackOnly to stay on stack without runtime.alloc:\n%s", body)
	}
}

// TestDevirtInlinedDebugInfo verifies that a devirtualized and round-2 inlined
// interface method produces valid DWARF metadata with inlinedAt locations.
func TestDevirtInlinedDebugInfo(t *testing.T) {
	const src = `package main

type Doubler interface {
	Double(x int) int
}

type FastDoubler struct {
	bias int
}

func (d *FastDoubler) Double(x int) int {
	y := x * 2
	return y + d.bias
}

//go:noinline
//sigo:export
func compute(d Doubler, x int) int {
	return d.Double(x)
}

func main() {
	d := &FastDoubler{bias: 3}
	_ = compute(d, 21)
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_dbg.go", src, "2")
	body := extractLLVMFuncBody(t, irO2, "main.compute")
	if strings.Contains(body, "runtime.interfaceLookUp") {
		t.Errorf("-O2: expected compute to devirtualize Double:\n%s", body)
	}
	if !strings.Contains(irO2, "inlinedAt:") {
		t.Errorf("-O2: expected devirtualized + round-2 inlined Double to preserve DWARF inlinedAt metadata")
	}
}

// TestDevirtOpenWorldReflectSoundness verifies that when reflect.Value.Interface
// (reflect.packEface) is present in the module, RTA does NOT assume closed-world
// exhaustiveness: monomorphic sites use a type-descriptor guard with a fallback
// to runtime.interfaceLookUp rather than a blind direct call.
func TestDevirtOpenWorldReflectSoundness(t *testing.T) {
	const src = `package main

import "reflect"

type Pinger interface {
	Ping() int
}

type PingA struct{ n int }

//go:noinline
func (p *PingA) Ping() int { return p.n + 1 }

//go:noinline
//sigo:export
func invokePinger(p Pinger) int {
	return p.Ping()
}

//go:noinline
//sigo:export
func touchReflect(x any) any {
	return reflect.ValueOf(x).Interface()
}

func main() {
	a := &PingA{n: 10}
	_ = invokePinger(a)
	_ = touchReflect(a)
}
`

	irO2 := compileToLLVMIRWithOpt(t, "devirt_reflect.go", src, "2")
	body := extractLLVMFuncBody(t, irO2, "main.invokePinger")
	// Speculative guarded devirtualization at -O2 must emit BOTH a direct call
	// to main.PingA.Ping AND an indirect itab fallback for reflect soundness.
	if !strings.Contains(body, "@main.PingA.Ping(") {
		t.Errorf("-O2 open-world: expected speculative direct call to @main.PingA.Ping:\n%s", body)
	}
	if !strings.Contains(body, "!invariant.load") {
		t.Errorf("-O2 open-world: expected fallback indirect itab dispatch for reflect soundness:\n%s", body)
	}
}
