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

// TestDebugInfoConstantDeclarations verifies that package-level and
// function-local Go constant declarations emit valid DWARF metadata without
// failing MLIR or LLVM IR verification or introducing unreferenced global
// storage bloat.
func TestDebugInfoConstantDeclarations(t *testing.T) {
	const src = `package main

type Mode uint8

const (
	_                  = 123
	MaxRetries         = 5
	minTemp     int16  = -40
	Mask64             = 0xFFFFFFFFFFFFFFFF
	Port        uint16 = 8080
	EnableTLS          = true
	Ratio32    float32 = 1.5
	Pi64               = 3.25
	Phase    complex64 = 1 + 2i
	Banner             = "sigo-fw"
	HugeShift          = 1 << 100
	PeriphBase uintptr = 0x40000000
)

const (
	ModeIdle Mode = iota
	ModeActive
)

func scale[T ~int](x T) T {
	const Factor = 3
	return x * Factor
}

var (
	sinkA   string
	sinkB   string
	sinkAny any
)

func Run() int {
	const LocalUnused = 77
	const LocalNeg int32 = -13
	const LocalC128 = 2 + 4i
	const LocalStr = "local-const-str"
	const _ = 456
	const LocalHuge = 1 << 100

	sinkA = Banner
	sinkB = LocalStr
	sinkAny = ModeActive
	v := scale(10) + int(LocalNeg) + int(ModeActive) + int(Port) + int(minTemp) + (LocalHuge >> 98)
	if EnableTLS && v > 0 {
		const BlockConst = 99
		if BlockConst == 0 || real(Phase) < 0 || real(LocalC128) < 0 || Ratio32 < 0 || Pi64 < 0 || PeriphBase == 0 {
			println(MaxRetries)
		}
	}
	return v
}

func main() {
	_ = Run()
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}

	parsed, err := parser.ParseFile(env.fset, "const_debuginfo.go", src, parser.ParseComments)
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
		t.Fatalf("MLIR verification failed")
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR lowering with constant debug info failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()

	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()

	if err := llvmModule.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verification failed: %v", err)
	}

	ir := llvmModule.String()

	wantSubstrings := []string{
		`!DIGlobalVariable(name: "MaxRetries"`,
		`!DIGlobalVariable(name: "minTemp"`,
		`!DIGlobalVariable(name: "Mask64"`,
		`!DIGlobalVariable(name: "Port"`,
		`!DIGlobalVariable(name: "EnableTLS"`,
		`!DIGlobalVariable(name: "Ratio32"`,
		`!DIGlobalVariable(name: "Pi64"`,
		`!DIGlobalVariable(name: "Phase"`,
		`!DIGlobalVariable(name: "Banner"`,
		`!DIGlobalVariable(name: "PeriphBase"`,
		`!DIGlobalVariable(name: "ModeIdle"`,
		`!DIGlobalVariable(name: "ModeActive"`,
		`DW_TAG_const_type`,
		`DW_OP_consts`,
		`DW_OP_constu`,
		`DW_OP_stack_value`,
		`!DILocalVariable(name: "LocalUnused"`,
		`!DILocalVariable(name: "LocalNeg"`,
		`!DILocalVariable(name: "LocalC128"`,
		`!DILocalVariable(name: "LocalStr"`,
		`!DILocalVariable(name: "BlockConst"`,
		`!DILocalVariable(name: "Factor"`,
		`@__go_iface_const_`,
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(ir, want) {
			t.Errorf("expected LLVM IR to contain %q", want)
		}
	}

	unwantedSubstrings := []string{
		`!DIGlobalVariable(name: "_"`,
		`!DIGlobalVariable(name: "HugeShift"`,
		`!DILocalVariable(name: "_"`,
		`!DILocalVariable(name: "LocalHuge"`,
	}
	for _, bad := range unwantedSubstrings {
		if strings.Contains(ir, bad) {
			t.Errorf("expected LLVM IR NOT to contain %q", bad)
		}
	}
}

// TestDebugInfoUnsafeLayoutConstants verifies that constants derived directly
// or transitively from unsafe.Sizeof, unsafe.Alignof, and unsafe.Offsetof use
// SiGo's actual runtime/target DataLayout rather than go/types' StdSizes values
// in both executable code and DWARF debug metadata.
func TestDebugInfoUnsafeLayoutConstants(t *testing.T) {
	const src = `package main

import "unsafe"

type Embedded struct {
	tag byte
	ch  chan int
}

type LayoutStruct struct {
	Embedded
	m map[int]int
	f func()
	x int64
}

const (
	// On 32-bit ARM:
	//   StdSizes{WordSize:4, MaxAlign:4} folds MapSize=4, ChanSize=4, FuncSize=4, AlignI64=4.
	//   SiGo runtime layout uses 3-word descriptors (12 bytes) and 8-byte int64 ABI alignment.
	MapSize      = unsafe.Sizeof(map[int]int(nil))
	ChanSize     = unsafe.Sizeof((chan int)(nil))
	FuncSize     = unsafe.Sizeof((func())(nil))
	AlignI64     = unsafe.Alignof(int64(0))
	OffEmbeddedC = unsafe.Offsetof(LayoutStruct{}.ch)
	OffX         = unsafe.Offsetof(LayoutStruct{}.x)
	StructSize   = unsafe.Sizeof(LayoutStruct{})
	DerivedSize  = StructSize*2 + 3
	UntypedShift = 1 << unsafe.Sizeof(uintptr(0))
)

func ComputeLayoutSum() uintptr {
	const LocalMapSize = unsafe.Sizeof(map[string]int(nil))
	const LocalCombined = LocalMapSize + OffX + AlignI64
	return MapSize + ChanSize + FuncSize + OffEmbeddedC + StructSize + DerivedSize + LocalCombined + UntypedShift
}

func main() {
	_ = ComputeLayoutSum()
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}

	parsed, err := parser.ParseFile(env.fset, "unsafe_layout_const.go", src, parser.ParseComments)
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
		t.Fatalf("MLIR verification failed")
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR lowering with unsafe layout constants failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()

	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()

	if err := llvmModule.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verification failed: %v", err)
	}

	ir := llvmModule.String()

	// Expected SiGo 32-bit ARM layout values:
	//   Embedded: tag(0,1B) + pad(3B) + ch(4,12B) => size 16, align 4, OffEmbeddedC = 4
	//   LayoutStruct: Embedded(0,16B) + m(16,12B) + f(28,12B) => 40, x aligned to 8 => OffX = 40, size = 48
	//   DerivedSize = 48*2 + 3 = 99
	//   AlignI64 = 8
	//   UntypedShift = 1 << 4 = 16
	//   LocalMapSize = 12
	//   LocalCombined = 12 + 40 + 8 = 60
	//   Total ComputeLayoutSum = 12 + 12 + 12 + 4 + 48 + 99 + 60 + 16 = 263
	// (Note: StdSizes{WordSize:4,MaxAlign:4} would have folded OffX=16, StructSize=24, DerivedSize=51, sum=139!)
	wantSubstrings := []string{
		`!DIGlobalVariable(name: "MapSize"`,
		`!DIGlobalVariable(name: "ChanSize"`,
		`!DIGlobalVariable(name: "FuncSize"`,
		`!DIGlobalVariable(name: "AlignI64"`,
		`!DIGlobalVariable(name: "OffEmbeddedC"`,
		`!DIGlobalVariable(name: "OffX"`,
		`!DIGlobalVariable(name: "StructSize"`,
		`!DIGlobalVariable(name: "DerivedSize"`,
		`!DIGlobalVariable(name: "UntypedShift"`,
		`!DIExpression(DW_OP_constu, 12, DW_OP_stack_value)`,
		`!DIExpression(DW_OP_constu, 40, DW_OP_stack_value)`,
		`!DIExpression(DW_OP_constu, 48, DW_OP_stack_value)`,
		`!DIExpression(DW_OP_constu, 99, DW_OP_stack_value)`,
		`!DILocalVariable(name: "LocalMapSize"`,
		`!DILocalVariable(name: "LocalCombined"`,
		`ret i32 263`,
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(ir, want) {
			t.Errorf("expected LLVM IR to contain %q", want)
		}
	}

	if strings.Contains(ir, "ret i32 139") {
		t.Errorf("ComputeLayoutSum used go/types StdSizes (139) instead of SiGo DataLayout (263)")
	}
}
