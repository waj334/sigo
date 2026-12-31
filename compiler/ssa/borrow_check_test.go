package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type borrowCheckResult struct {
	passed      bool
	diagnostics []string
	llvmIR      string
}

func runBorrowCheckPipeline(t *testing.T, filename, src, safetyMode string) borrowCheckResult {
	t.Helper()
	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, filename, src, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	pkg, err := env.checkPackageFiles("main", []*ast.File{parsed}, nil, nil)
	if err != nil {
		t.Fatalf("checkPackageFiles: %v", err)
	}
	program, err := env.buildProgram(pkg)
	if err != nil {
		t.Fatalf("buildProgram: %v", err)
	}
	program.MainFunc = "main.main"

	mlirCtx := mlir.NewContext()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)
	defer mlirCtx.Destroy()

	module := env.NewMLIRModule(mlirCtx)
	builder := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx,
		Sizes:             env.sizes,
		Module:            module,
		Program:           program,
		ForceEmitPackages: map[string]bool{"main": true},
		SafetyMode:        safetyMode,
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}
	if !module.Operation().Verify() {
		t.Fatalf("initial MLIR verification failed")
	}

	if safetyMode != "" {
		pipeline.SetSafetyMode(module, safetyMode)
	}
	var failed bool
	diagStr := captureStderr(t, func() {
		failed = pipeline.RunGoIR(module, false).IsFailure()
	})
	var diags []string
	if diagStr != "" {
		diags = []string{diagStr}
	}
	if failed {
		return borrowCheckResult{passed: false, diagnostics: diags}
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmMod := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmMod.IsNil() {
		t.Fatalf("translation to LLVM IR failed")
	}
	defer llvmMod.Dispose()
	return borrowCheckResult{passed: true, diagnostics: diags, llvmIR: llvmMod.String()}
}

func assertBorrowCheckPasses(t *testing.T, name, src, safetyMode string) string {
	t.Helper()
	res := runBorrowCheckPipeline(t, name+".go", src, safetyMode)
	if !res.passed {
		t.Fatalf("%s: expected borrow check to pass, but failed with diagnostics:\n%s",
			name, strings.Join(res.diagnostics, "\n"))
	}
	return res.llvmIR
}

func assertBorrowCheckFails(t *testing.T, name, src, safetyMode, wantSubstr string) {
	t.Helper()
	res := runBorrowCheckPipeline(t, name+".go", src, safetyMode)
	if res.passed {
		t.Fatalf("%s: expected borrow check to FAIL with %q, but it passed", name, wantSubstr)
	}
	joined := strings.Join(res.diagnostics, "\n")
	if !strings.Contains(joined, wantSubstr) {
		t.Fatalf("%s: expected diagnostic containing %q, got:\n%s", name, wantSubstr, joined)
	}
}

// ---------------------------------------------------------------------------
// Must-Pass BorrowCheck + AutoDrop + StrictSafety Tests
// ---------------------------------------------------------------------------

func TestBorrowCheckValidPatterns(t *testing.T) {
	const src = `//sigo:safe
package main

import (
	"arena"
	"mem"
)

type Link struct {
	TX uint32
	RX uint32
}

//sigo:ro
func (l *Link) ReadTX() uint32 {
	return l.TX
}

//sigo:mut
func (l *Link) AddTX(v uint32) {
	l.TX += v
}

type Packet struct {
	Seq     uint32
	Payload mem.Slice[byte]
}

func consumePacket(p Packet) {
	p.Payload.Free()
}

// Concrete multi-input function without explicit //sigo:lifetime: inferred bottom-up.
//go:noinline
func pickFirst(a, b mem.Ref[Link]) mem.Ref[Link] {
	_ = b.Ptr().RX
	return a
}

//go:noinline
func validPatterns(flag bool) uint32 {
	// 1. NLL shared borrows -> end at last use -> mutable borrow succeeds
	box := mem.New[Link]()
	r1 := box.Ref()
	r2 := r1
	sum := r1.Ptr().TX + r2.Ptr().RX
	// r1, r2 dead here (NLL)
	m := box.Mut()
	m.Ptr().TX = 42
	sum += m.Ref().Ptr().TX
	// m dead here -> explicit Free allowed
	box.Free()

	// 2. Disjoint struct field borrows (local and through Mut)
	local := Link{TX: 1, RX: 2}
	txMut := mem.BorrowMut(&local.TX)
	rxMut := mem.BorrowMut(&local.RX)
	txMut.Set(10)
	rxMut.Set(20)
	sum += txMut.Load() + rxMut.Load()

	// 3. MutSlice.SplitAt disjoint concurrent mutation
	sl := mem.MakeSlice[uint32](4, 4)
	left, right := sl.Mut().SplitAt(2)
	left.Set(0, 100)
	right.Set(0, 200)
	sum += left.At(0) + right.At(0)
	sl.Free()

	// 4. Re-initializing a moved affine variable restores Live
	pkt := Packet{Seq: 1, Payload: mem.MakeSlice[byte](0, 8)}
	consumePacket(pkt)
	pkt = Packet{Seq: 2, Payload: mem.MakeSlice[byte](0, 8)}
	sum += pkt.Seq
	consumePacket(pkt)

	// 5. Fresh owned value constructed and consumed inside loop
	for i := 0; i < 3; i++ {
		iter := Packet{Seq: uint32(i), Payload: mem.MakeSlice[byte](0, 4)}
		consumePacket(iter)
	}

	// 6. Arena region reset AFTER last use of arena-allocated value
	a := arena.New(256)
	av := arena.NewValue[Link](a)
	av.TX = 7
	sum += av.TX // last use of av
	a.Reset()
	a.Free()

	// 7. Inferred lifetime: pickFirst only borrows a, so b can be mutated while res is live!
	other := Link{TX: 5, RX: 6}
	chosen := pickFirst(mem.Borrow(&local), mem.Borrow(&other))
	other.RX = 99 // OK: chosen only ties to local, not other
	sum += chosen.Ptr().TX + other.RX

	// 8. //sigo:ro method callable through mem.Ref.Ptr()
	lr := mem.Borrow(&local)
	sum += lr.Ptr().ReadTX()

	_ = flag
	return sum
}

func main() {
	_ = validPatterns(true)
}
`
	assertBorrowCheckPasses(t, "valid_patterns", src, "check")
}

// ---------------------------------------------------------------------------
// Must-Fail BorrowCheck Diagnostic Tests
// ---------------------------------------------------------------------------

func TestBorrowCheckRejectsViolations(t *testing.T) {
	t.Run("UseAfterMove", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Packet struct {
	Seq     uint32
	Payload mem.Slice[byte]
}

func bad() uint32 {
	pkt := Packet{Seq: 1, Payload: mem.MakeSlice[byte](0, 8)}
	pkt2 := pkt
	_ = pkt2.Seq
	pkt2.Payload.Free()
	return pkt.Seq
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "use_after_move", src, "check", "use of moved value")
	})

	t.Run("DoubleFree", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() {
	b := mem.New[uint32]()
	b.Free()
	b.Free()
}

func main() { bad() }
`
		assertBorrowCheckFails(t, "double_free", src, "check", "double free")
	})

	t.Run("ConditionalMove", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func consume(b mem.Box[uint32]) { b.Free() }

func bad(flag bool) uint32 {
	b := mem.New[uint32]()
	if flag {
		consume(b)
	}
	return b.Ref().Load()
}

func main() { _ = bad(true) }
`
		assertBorrowCheckFails(t, "conditional_move", src, "check", "cannot borrow moved value")
	})

	t.Run("MoveInsideLoop", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func consume(b mem.Box[uint32]) { b.Free() }

func bad() {
	b := mem.New[uint32]()
	for i := 0; i < 3; i++ {
		consume(b)
	}
}

func main() { bad() }
`
		assertBorrowCheckFails(t, "move_in_loop", src, "check", "use of possibly-moved value")
	})

	t.Run("MutateWhileSharedBorrowLive", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Stats struct {
	Frames uint32
	Drops  uint32
}

func bad() uint32 {
	var st Stats
	r := mem.Borrow(&st)
	st.Drops = 1
	return r.Ptr().Frames
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "mutate_while_ref", src, "check", "cannot mutate `st` while it has an active shared borrow")
	})

	t.Run("TwoSimultaneousMutBorrows", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() uint32 {
	b := mem.New[uint32]()
	m1 := b.Mut()
	m2 := b.Mut()
	m1.Set(1)
	m2.Set(2)
	v := m1.Load()
	b.Free()
	return v
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "two_muts", src, "check", "cannot mutably borrow `b` while it has an active mutable borrow")
	})

	t.Run("SharedAndMutConflict", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() uint32 {
	b := mem.New[uint32]()
	m := b.Mut()
	r := b.Ref()
	m.Set(5)
	v := r.Load() + m.Load()
	b.Free()
	return v
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "shared_and_mut", src, "check", "cannot borrow `b` while it has an active mutable borrow")
	})

	t.Run("OverlappingParentAndFieldBorrow", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Pair struct {
	A uint32
	B uint32
}

func bad() uint32 {
	p := Pair{A: 1, B: 2}
	whole := mem.BorrowMut(&p)
	field := mem.BorrowMut(&p.A)
	whole.Ptr().B = 3
	field.Set(4)
	return whole.Ptr().A + field.Load()
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "overlapping_field", src, "check", "cannot mutably borrow `p` while it has an active mutable borrow")
	})

	t.Run("FreeWhileBorrowed", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() uint32 {
	b := mem.New[uint32]()
	r := b.Ref()
	b.Free()
	return r.Load()
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "free_while_borrowed", src, "check", "cannot free `b` while it has an active shared borrow")
	})

	t.Run("SliceAppendWhileSubBorrowLive", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() int {
	buf := mem.MakeSlice[byte](0, 16)
	buf.Append(1, 2, 3, 4)
	hdr := buf.Ref().Sub(0, 2)
	buf.Append(5)
	n := hdr.Len()
	buf.Free()
	return n
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "slice_append_while_borrowed", src, "check", "cannot mutate `buf` while it has an active shared borrow")
	})

	t.Run("UseAfterArenaReset", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "arena"

type Node struct{ Val uint32 }

func bad() uint32 {
	a := arena.New(256)
	v := arena.NewValue[Node](a)
	v.Val = 42
	a.Reset()
	out := v.Val
	a.Free()
	return out
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "use_after_arena_reset", src, "check", "cannot reset or free arena while arena-allocated value is still live")
	})

	t.Run("ReturnLocalBorrow", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func dangling() mem.Ref[uint32] {
	var x uint32 = 7
	return mem.Borrow(&x)
}

func main() { _ = dangling() }
`
		assertBorrowCheckFails(t, "return_local_borrow", src, "check", "cannot return borrow of local variable")
	})

	t.Run("WriteThroughRefPtr", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Cfg struct {
	Gain uint32
}

func bad(r mem.Ref[Cfg]) {
	r.Ptr().Gain = 4
}

func main() {
	var c Cfg
	bad(mem.Borrow(&c))
}
`
		assertBorrowCheckFails(t, "write_through_ref", src, "check", "cannot assign through read-only borrow")
	})

	t.Run("WriteThroughROReceiver", func(t *testing.T) {
		const src = `//sigo:safe
package main

type Cfg struct {
	Gain uint32
}

//sigo:ro
func (c *Cfg) Bad() {
	c.Gain = 4
}

func main() {
	var c Cfg
	c.Bad()
}
`
		assertBorrowCheckFails(t, "write_through_ro_recv", src, "check", "cannot assign through read-only borrow or //sigo:ro receiver")
	})

	t.Run("CallMutMethodThroughRef", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Cfg struct {
	Gain uint32
}

//sigo:mut
func (c *Cfg) SetGain(g uint32) {
	c.Gain = g
}

func bad(r mem.Ref[Cfg]) {
	r.Ptr().SetGain(4)
}

func main() {
	var c Cfg
	bad(mem.Borrow(&c))
}
`
		assertBorrowCheckFails(t, "mut_method_on_ref", src, "check", "cannot call mutating method")
	})

	t.Run("GoWithBorrowedArg", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func worker(r mem.Ref[uint32]) {
	_ = r.Load()
}

func bad() {
	var x uint32 = 9
	go worker(mem.Borrow(&x))
}

func main() { bad() }
`
		assertBorrowCheckFails(t, "go_borrowed_arg", src, "check", "cannot pass borrowed reference to goroutine")
	})

	t.Run("UntrustedUnsafeRawPtr", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad(r mem.Ref[uint32]) *uint32 {
	return mem.UnsafeRawPtr(r)
}

func main() {
	var x uint32
	_ = bad(mem.Borrow(&x))
}
`
		assertBorrowCheckFails(t, "untrusted_raw", src, "check", "only allowed inside //sigo:trusted functions")
	})
}

// ---------------------------------------------------------------------------
// AutoDropPass & StrictSafetyPass Tests
// ---------------------------------------------------------------------------

func TestAutoDropInsertsDropsAndDropFlags(t *testing.T) {
	const src = `//sigo:safe
package main

type Counter struct {
	id uint32
}

var dropCount uint32

//go:noinline
//sigo:drop
func (c *Counter) Drop() {
	dropCount += c.id
}

//go:noinline
func consume(c Counter) {
	c.Drop()
}

// Unmoved local: AutoDropPass inserts unconditional call to Counter.Drop before return.
//go:noinline
func autoDropStraightLine() {
	c := Counter{id: 1}
	_ = c.id
}

// Explicitly dropped local: AutoDropPass inserts NO second drop call.
//go:noinline
func explicitDropNoDuplicate() {
	c := Counter{id: 2}
	c.Drop()
}

// Conditionally moved local: AutoDropPass emits a boolean drop flag guarding the exit drop.
//go:noinline
func conditionalMoveDropFlag(flag bool) {
	c := Counter{id: 3}
	if flag {
		consume(c)
	}
}

func main() {
	autoDropStraightLine()
	explicitDropNoDuplicate()
	conditionalMoveDropFlag(false)
}
`
	ir := assertBorrowCheckPasses(t, "auto_drop", src, "check")

	straight := extractLLVMFuncBody(t, ir, "main.autoDropStraightLine")
	if strings.Count(straight, "call void @main.Counter.Drop(") != 1 {
		t.Errorf("expected exactly 1 auto-inserted Counter.Drop call in autoDropStraightLine; body:\n%s", straight)
	}

	explicit := extractLLVMFuncBody(t, ir, "main.explicitDropNoDuplicate")
	if strings.Count(explicit, "call void @main.Counter.Drop(") != 1 {
		t.Errorf("expected exactly 1 Counter.Drop call (no duplicate) in explicitDropNoDuplicate; body:\n%s", explicit)
	}

	cond := extractLLVMFuncBody(t, ir, "main.conditionalMoveDropFlag")
	if !strings.Contains(cond, "call void @main.Counter.Drop(") {
		t.Errorf("expected guarded Counter.Drop call in conditionalMoveDropFlag; body:\n%s", cond)
	}
}

func TestStrictSafetyRejectsImplicitHeapEscape(t *testing.T) {
	const badSrc = `package main

type Node struct {
	Val uint32
}

var sink *Node

func leaky() {
	n := Node{Val: 7}
	sink = &n
}

func main() { leaky() }
`
	assertBorrowCheckFails(t, "strict_heap_escape", badSrc, "strict", "implicit GC heap allocation")

	const goodSrc = `package main

import "mem"

type Node struct {
	Val uint32
}

//go:noinline
func readVal(r mem.Ref[Node]) uint32 {
	return r.Ptr().Val
}

func stackOnly() uint32 {
	n := Node{Val: 7}
	return readVal(mem.Borrow(&n))
}

//sigo:trusted
func trustedRaw(r mem.Ref[Node]) *Node {
	return mem.UnsafeRawPtr(r)
}

func main() {
	_ = stackOnly()
}
`
	assertBorrowCheckPasses(t, "strict_stack_only", goodSrc, "strict")
}
