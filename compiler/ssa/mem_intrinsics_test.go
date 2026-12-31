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

func compileToLLVMIRWithNoGC(t *testing.T, filename, src string, noGC bool) string {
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
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}
	if !module.Operation().Verify() {
		t.Fatalf("initial MLIR verification failed")
	}
	if noGC {
		pipeline.SetNoGC(module)
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR pipeline failed (noGC=%v)", noGC)
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed (noGC=%v)", noGC)
	}
	defer llvmModule.Dispose()
	return llvmModule.String()
}

// TestMemHasPointersFolding verifies that mem.HasPointers[T]() folds to a
// compile-time constant boolean in GoIR so dead branches are eliminated for
// pointer-free types and retained for pointer-bearing types.
func TestMemHasPointersFolding(t *testing.T) {
	const src = `package main

import (
	"mem"
	"unsafe"
)

type PODStruct struct {
	A uint32
	B [4]float64
	C uintptr
	D [0]*int
}

type PtrStruct struct {
	A uint32
	S string
}

//go:noinline
func podHook() {}

//go:noinline
func ptrHook() {}

//go:noinline
func checkPOD() bool {
	if mem.HasPointers[PODStruct]() {
		podHook()
	}
	return mem.HasPointers[uint32]()
}

//go:noinline
func checkPtr() bool {
	if mem.HasPointers[PtrStruct]() {
		ptrHook()
	}
	return mem.HasPointers[unsafe.Pointer]()
}

//go:noinline
func genericCheck[T any]() bool {
	if mem.HasPointers[T]() {
		ptrHook()
	}
	return mem.HasPointers[T]()
}

func main() {
	_ = checkPOD()
	_ = checkPtr()
	_ = genericCheck[uint64]()
	_ = genericCheck[[]byte]()
}
`
	ir := compileToLLVMIRWithOpt(t, "mem_has_pointers.go", src, "2")

	podBody := extractLLVMFuncBody(t, ir, "main.checkPOD")
	if strings.Contains(podBody, "main.podHook") {
		t.Errorf("expected dead branch for mem.HasPointers[PODStruct]() to be eliminated; body:\n%s", podBody)
	}
	if !strings.Contains(podBody, "ret i1 false") {
		t.Errorf("expected checkPOD to return constant false; body:\n%s", podBody)
	}

	ptrBody := extractLLVMFuncBody(t, ir, "main.checkPtr")
	if !strings.Contains(ptrBody, "main.ptrHook") {
		t.Errorf("expected live branch for mem.HasPointers[PtrStruct]() to remain; body:\n%s", ptrBody)
	}
	if !strings.Contains(ptrBody, "ret i1 true") {
		t.Errorf("expected checkPtr to return constant true; body:\n%s", ptrBody)
	}
}

// TestMemNoEscapeKeepsLocalOnStack verifies that wrapping &local in
// mem.NoEscape prevents HeapEscapePass from heap-allocating the local even
// when passed through an interface method.
func TestMemNoEscapeKeepsLocalOnStack(t *testing.T) {
	const src = `package main

import "mem"

type Desc struct {
	Src   uintptr
	Dst   uintptr
	Count uint32
}

type Submitter interface {
	Submit(d *Desc)
}

type FakeDMA struct{}

//go:noinline
func (FakeDMA) Submit(d *Desc) {
	_ = d.Count
}

var sink Submitter = FakeDMA{}

//go:noinline
func submitNoEscape(n uint32) {
	d := Desc{Src: 0x1000, Dst: 0x2000, Count: n}
	sink.Submit(mem.NoEscape(&d))
}

//go:noinline
func submitEscaping(n uint32) {
	d := Desc{Src: 0x1000, Dst: 0x2000, Count: n}
	sink.Submit(&d)
}

func main() {
	submitNoEscape(16)
	submitEscaping(16)
}
`
	ir := compileToLLVMIRWithOpt(t, "mem_noescape.go", src, "0")

	noEscBody := extractLLVMFuncBody(t, ir, "main.submitNoEscape")
	if strings.Contains(noEscBody, "@runtime.alloc") {
		t.Errorf("expected mem.NoEscape(&d) to keep Desc on the stack without @runtime.alloc; body:\n%s", noEscBody)
	}

	escBody := extractLLVMFuncBody(t, ir, "main.submitEscaping")
	if !strings.Contains(escBody, "@runtime.alloc") {
		t.Errorf("expected escaping &d passed to interface to call @runtime.alloc; body:\n%s", escBody)
	}
}

// TestNoGCPipelineSkipsWriteBarriers verifies that SetNoGC disables
// InsertGCWriteBarrierPass on heap pointer stores.
func TestNoGCPipelineSkipsWriteBarriers(t *testing.T) {
	const src = `package main

type Node struct {
	Next *Node
}

var globalNode *Node

//go:noinline
func link(a, b *Node) {
	a.Next = b
}

func main() {
	a := &Node{}
	b := &Node{}
	link(a, b)
	globalNode = a
}
`
	irDefault := compileToLLVMIRWithNoGC(t, "nogc_wb.go", src, false)
	linkDefault := extractLLVMFuncBody(t, irDefault, "main.link")
	if !strings.Contains(linkDefault, "@runtime.gcWriteBarrier") {
		t.Errorf("expected default GC mode to emit @runtime.gcWriteBarrier; body:\n%s", linkDefault)
	}

	irNoGC := compileToLLVMIRWithNoGC(t, "nogc_wb.go", src, true)
	linkNoGC := extractLLVMFuncBody(t, irNoGC, "main.link")
	if strings.Contains(linkNoGC, "@runtime.gcWriteBarrier") {
		t.Errorf("expected --gc=none mode to omit @runtime.gcWriteBarrier; body:\n%s", linkNoGC)
	}
}

// TestPointerReceiverNoFalseEscape verifies that calling a non-escaping pointer
// receiver method (such as mem.Slice.Free or a direct nil-checking/mutating
// method) does not falsely heap-allocate the caller's local struct, while a
// method that leaks its receiver still escapes.
func TestPointerReceiverNoFalseEscape(t *testing.T) {
	const src = `package main

type Handle struct {
	ptr uintptr
	n   int
}

var leaked *Handle

//go:noinline
func (h *Handle) Clear() {
	if h == nil || h.n == 0 {
		if h != nil {
			h.ptr = 0
		}
		return
	}
	h.ptr = 0
	h.n = 0
}

//go:noinline
func (h *Handle) Leak() {
	leaked = h
}

//go:noinline
func useNoEscape(n int) int {
	h := Handle{ptr: 0x1000, n: n}
	h.Clear()
	return h.n
}

//go:noinline
func useLeaking(n int) int {
	h := Handle{ptr: 0x1000, n: n}
	h.Leak()
	return h.n
}

func main() {
	_ = useNoEscape(4)
	_ = useLeaking(4)
}
`
	ir := compileToLLVMIRWithOpt(t, "ptr_recv_escape.go", src, "2")

	noEscBody := extractLLVMFuncBody(t, ir, "main.useNoEscape")
	if strings.Contains(noEscBody, "@runtime.alloc") {
		t.Errorf("expected non-escaping pointer-receiver method to keep Handle on stack without @runtime.alloc; body:\n%s", noEscBody)
	}

	leakBody := extractLLVMFuncBody(t, ir, "main.useLeaking")
	if !strings.Contains(leakBody, "@runtime.alloc") {
		t.Errorf("expected leaking pointer-receiver method to heap-allocate Handle via @runtime.alloc; body:\n%s", leakBody)
	}
}
