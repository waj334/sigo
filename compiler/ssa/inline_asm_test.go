package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestInlineAssemblyLoweringAndCodegen verifies the full inline assembly
// pipeline: AST validation -> GoIR inline_asm generation -> MLIR verification ->
// GoIR-to-LLVM lowering (constraint ordering, tied InOut loads/stores, alias
// index remapping, clobbers, FPU register classes) -> LLVM IR verification ->
// ARM Cortex-M7 assembly and object code emission.
func TestInlineAssemblyLoweringAndCodegen(t *testing.T) {
	const src = `package main

import (
	"asm"
	"asm/register"
)

//go:noinline
func NopBarrier() {
	asm.Inline("nop")
}

//go:noinline
func ByteSwap(v uint32) uint32 {
	var out uint32
	asm.Inline("rev {{out}}, {{v}}",
		asm.Out(register.L, &out),
		asm.In(register.L, v))
	return out
}

//go:noinline
func ReorderedArgs(v uint32) uint32 {
	// Input constraint intentionally appears before Output constraint in Go;
	// lowering must partition outputs before inputs and map {{out}}->$0, {{v}}->$1.
	var out uint32
	asm.Inline("rbit {{out}}, {{v}}",
		asm.In(register.R, v),
		asm.Out(register.R, &out))
	return out
}

//go:noinline
func AddSubEarlyClobber(x, y int) (int, int) {
	var sum, diff int
	asm.Inline("adds {{sum}}, {{x}}, {{y}}\nsubs {{diff}}, {{x}}, {{y}}",
		asm.Out(register.L, &sum, asm.Reserve),
		asm.Out(register.L, &diff),
		asm.In(register.L, x),
		asm.In(register.L, y),
		asm.Clobber(asm.Register("cc")))
	return sum, diff
}

//go:noinline
func CountDownInOut(loops uint32) uint32 {
	asm.Inline("subs {{loops}}, #1",
		asm.InOut(register.L, &loops),
		asm.Clobber(asm.Register("cc")))
	return loops
}

//go:noinline
func SimdMacInOut(pa, pb uint32, acc int32) int32 {
	// Exercise InOut followed by two pure inputs: tied input occupies $1, so
	// {{acc}}->$0, {{pa}}->$2, {{pb}}->$3 with constraint string "=r,0,r,r,~{cc}".
	asm.Inline("smlad {{acc}}, {{pa}}, {{pb}}, {{acc}}",
		asm.InOut(register.R, asm.Alias("acc"), &acc),
		asm.In(register.R, pa),
		asm.In(register.R, pb),
		asm.Clobber(asm.Register("cc")))
	return acc
}

//go:noinline
func MixedOutAndInOut(a, b uint32) (uint32, uint32) {
	// Mixing Out and InOut in the same inline block must emit all "=..." output
	// constraints before any tied-input constraint ("=r,=r,1,r"), never "=r,=r,1"
	// interleaved between outputs.
	var doubled uint32
	accum := a
	asm.Inline("lsls {{doubled}}, {{b}}, #1\nadds {{accum}}, {{accum}}, {{doubled}}",
		asm.Out(register.R, &doubled, asm.Reserve),
		asm.InOut(register.R, &accum),
		asm.In(register.R, b),
		asm.Clobber(asm.Register("cc")))
	return doubled, accum
}

//go:noinline
func FpuFmaAndSqrt(a, b, c float32) float32 {
	acc := c
	asm.Inline("vfma.f32 {{acc}}, {{a}}, {{b}}",
		asm.InOut(register.T, &acc),
		asm.In(register.T, a),
		asm.In(register.T, b))
	var root float32
	asm.Inline("vsqrt.f32 {{root}}, {{acc}}",
		asm.Out(register.T, &root),
		asm.In(register.T, acc))
	return root
}

//go:noinline
func PointerOperandAndDirectClobbers(dst *uint32, src uint32) {
	asm.Inline("mov r0, {{src}}\nrev {{dst}}, r0",
		asm.Out(register.L, dst),
		asm.In(register.L, src),
		asm.Clobber(register.A1),
		register.R1,
		register.LR,
		register.CC,
		register.Memory)
}

//go:noinline
func EvenOddThumbRegs(x, y uint32) (uint32, uint32) {
	var evenOut, oddOut uint32
	asm.Inline("mov {{evenOut}}, {{x}}\nmov {{oddOut}}, {{y}}",
		asm.Out(register.Te, &evenOut, asm.Reserve),
		asm.Out(register.To, &oddOut),
		asm.In(register.Te, x),
		asm.In(register.To, y),
		asm.Clobber(register.S0),
		asm.Clobber(register.FPSCR_NZCV))
	return evenOut, oddOut
}

func main() {
	NopBarrier()
	v := ByteSwap(0x12345678) + ReorderedArgs(0x80000001)
	s, d := AddSubEarlyClobber(42, 15)
	c := CountDownInOut(10)
	m := SimdMacInOut(0x00020001, 0x00040003, 100)
	d2, acc := MixedOutAndInOut(5, 7)
	e, o := EvenOddThumbRegs(11, 22)
	f := FpuFmaAndSqrt(1.5, 2.5, 0.25)
	var out uint32
	PointerOperandAndDirectClobbers(&out, v+uint32(s+d)+c+uint32(m)+d2+acc+e+o+uint32(f))
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}

	parsed, err := parser.ParseFile(env.fset, "inline_asm_test_fixture.go", src, parser.ParseComments)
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
		t.Fatalf("GoIR MLIR verification failed:\n%s", module.Operation().String())
	}

	goirText := module.Operation().String()
	for _, wantGoIR := range []string{
		`inline_asm {asm_string = "nop", registerClobbers = []}`,
		`#go.asm_constraint<"l" out alias "sum" index 0 reserve>`,
		`#go.asm_constraint<"r" in out alias "acc" index 0>`,
		`#go.asm_constraint<"t" in out alias "acc" index 0>`,
	} {
		if !strings.Contains(goirText, wantGoIR) {
			t.Errorf("expected GoIR to contain %q", wantGoIR)
		}
	}

	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR lowering failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()

	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("TranslateModuleToLLVMIR returned nil")
	}
	defer llvmModule.Dispose()

	if err := llvmModule.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verification failed: %v\n%s", err, llvmModule.String())
	}

	llvmIR := llvmModule.String()
	wantLLVMPatterns := []string{
		`call void asm sideeffect alignstack "nop", ""()`,
		`call i32 asm sideeffect alignstack "rev $0, $1", "=l,l"(i32`,
		`call i32 asm sideeffect alignstack "rbit $0, $1", "=r,r"(i32`,
		`call { i32, i32 } asm sideeffect alignstack "adds $0, $2, $3\0Asubs $1, $2, $3", "=&l,=l,l,l,~{cc}"(i32`,
		`call i32 asm sideeffect alignstack "subs $0, #1", "=l,0,~{cc}"(i32`,
		`call i32 asm sideeffect alignstack "smlad $0, $2, $3, $0", "=r,0,r,r,~{cc}"(i32`,
		`call { i32, i32 } asm sideeffect alignstack "lsls $0, $3, #1\0Aadds $1, $1, $0", "=&r,=r,1,r,~{cc}"(i32`,
		`call float asm sideeffect alignstack "vfma.f32 $0, $2, $3", "=t,0,t,t"(float`,
		`call float asm sideeffect alignstack "vsqrt.f32 $0, $1", "=t,t"(float`,
		`call i32 asm sideeffect alignstack "mov r0, $1\0Arev $0, r0", "=l,l,~{r0},~{r1},~{lr},~{cc},~{memory}"(i32`,
		`call { i32, i32 } asm sideeffect alignstack "mov $0, $2\0Amov $1, $3", "=&@2Te,=@2To,@2Te,@2To,~{s0},~{fpscr_nzcv}"(i32`,
	}
	for _, want := range wantLLVMPatterns {
		if !strings.Contains(llvmIR, want) {
			t.Errorf("expected LLVM IR to contain %q", want)
		}
	}

	// Ensure InOut operands never pass raw pointers as tied register inputs.
	for _, bad := range []string{
		`"=l,0,~{cc}"(ptr`,
		`"=r,0,r,r,~{cc}"(ptr`,
		`"=t,0,t,t"(ptr`,
	} {
		if strings.Contains(llvmIR, bad) {
			t.Errorf("InOut constraint lowered pointer instead of loaded value (%q)\nLLVM IR:\n%s", bad, llvmIR)
		}
	}

	// Run the ARM Cortex-M7 backend + integrated assembler to verify valid
	// Thumb-2/FPU machine instructions and ELF object emission.
	tmpDir := t.TempDir()
	asmPath := filepath.Join(tmpDir, "inline_asm.s")
	if err := env.machine.EmitToFile(llvmModule, asmPath, mlir.LLVMAssemblyFile); err != nil {
		t.Fatalf("EmitToFile(LLVMAssemblyFile) failed: %v", err)
	}
	asmBytes, err := os.ReadFile(asmPath)
	if err != nil {
		t.Fatalf("read emitted assembly: %v", err)
	}
	emittedAsm := string(asmBytes)
	for _, inst := range []string{
		"nop",
		"rev",
		"rbit",
		"adds",
		"subs",
		"smlad",
		"lsls",
		"vfma.f32",
		"vsqrt.f32",
	} {
		if !strings.Contains(emittedAsm, inst) {
			t.Errorf("expected emitted ARM assembly to contain %q\nAssembly:\n%s", inst, emittedAsm)
		}
	}

	objPath := filepath.Join(tmpDir, "inline_asm.o")
	if err := env.machine.EmitToFile(llvmModule, objPath, mlir.LLVMObjectFile); err != nil {
		t.Fatalf("EmitToFile(LLVMObjectFile) failed: %v", err)
	}
	if info, err := os.Stat(objPath); err != nil || info.Size() == 0 {
		t.Fatalf("expected non-empty object file at %s (err=%v)", objPath, err)
	}
}
