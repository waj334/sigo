package ssa

import (
	"context"
	"io"
	"os"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"strings"
	"syscall"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// freestandingPrelude is the part of a test loader that every case shares:
// the CMSIS entry points, exported with //sigo:export.
const freestandingPrelude = `package flmtest

//sigo:section DevDscr
//sigo:export FlashDevice
var FlashDevice = [4]uint32{0x0101, 0x9000_0000, 8 << 20, 256}

//sigo:export UnInit
func UnInit(fnc uint32) uint32 { return 0 }

//sigo:export EraseSector
func EraseSector(adr uint32) uint32 { return 0 }
`

// lowerFreestandingForTest lowers src, a package without main, in
// freestanding mode. It returns the lowered module (empty on failure) and
// the diagnostics the pipeline printed.
func lowerFreestandingForTest(t *testing.T, src string) (ir string, diags string) {
	t.Helper()

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "loader.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	pkg, err := env.checkPackageFiles("flmtest", []*ast.File{parsed}, nil, nil)
	if err != nil {
		t.Fatalf("checkPackageFiles: %v", err)
	}
	program, err := env.buildProgram(pkg)
	if err != nil {
		t.Fatalf("buildProgram: %v", err)
	}

	mlirCtx := mlir.NewContext()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)
	t.Cleanup(mlirCtx.Destroy)

	module := env.NewMLIRModule(mlirCtx)
	builder := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx,
		Sizes:             env.sizes,
		Module:            module,
		Program:           program,
		ForceEmitPackages: map[string]bool{"flmtest": true},
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}

	roots := program.Symbols.ExportedSymbols("flmtest")
	if len(roots) == 0 {
		t.Fatal("the test loader exports nothing")
	}
	pipeline.SetFreestanding(module, roots)

	var failed bool
	diags = captureStderr(t, func() {
		failed = pipeline.RunGoIR(module, false).IsFailure()
	})
	if failed {
		return "", diags
	}
	return module.Operation().String(), diags
}

// captureStderr runs fn with file descriptor 2 redirected and returns what
// was written to it. MLIR prints diagnostics there when no handler is set.
func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	saved, err := syscall.Dup(2)
	if err != nil {
		t.Fatal(err)
	}
	if err := syscall.Dup2(int(w.Fd()), 2); err != nil {
		t.Fatal(err)
	}

	out := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		out <- string(b)
	}()

	fn()

	_ = syscall.Dup2(saved, 2)
	_ = syscall.Close(saved)
	_ = w.Close()
	return <-out
}

// TestFreestandingLoader checks a loader that uses checked operations,
// slices and panics but no runtime services: it lowers, keeps only the
// exports public and has no checks, runtime panics or constructors left.
func TestFreestandingLoader(t *testing.T) {
	src := freestandingPrelude + `
var table [16]uint32

//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	table[fnc] = clk
	if adr == 0 {
		panic("zero address")
	}
	return clk / fnc << (adr & 31)
}

//sigo:export ProgramPage
func ProgramPage(adr, sz uint32, buf *byte) uint32 {
	data := unsafe.Slice(buf, sz)
	var sum uint32
	for _, b := range data[:sz/2] {
		sum += uint32(b)
	}
	return sum
}
`
	src = strings.Replace(src, "package flmtest\n", "package flmtest\n\nimport \"unsafe\"\n", 1)

	ir, diags := lowerFreestandingForTest(t, src)
	if ir == "" {
		t.Fatalf("freestanding lowering failed:\n%s", diags)
	}

	for _, want := range []string{
		"llvm.func @Init(",
		"llvm.func @ProgramPage(",
		"llvm.intr.trap",
	} {
		if !strings.Contains(ir, want) {
			t.Errorf("lowered module lacks %q", want)
		}
	}
	for _, bad := range []string{
		"runtime.panicindex",
		"runtime.panicdivide",
		"runtime.panicshift",
		"@runtime._panic",
		"runtime.alloc",
		"runtime.gcWriteBarrier",
		"llvm.mlir.global_ctors",
		"_ctor",
		"main.main",
	} {
		if strings.Contains(ir, bad) {
			t.Errorf("lowered module still contains %q", bad)
		}
	}
	// Defined functions other than the exports are private.
	for _, line := range strings.Split(ir, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "llvm.func @flmtest.") && !strings.HasPrefix(line, "llvm.func @runtime.") {
			continue
		}
		if strings.HasSuffix(line, "{") {
			t.Errorf("defined function is public: %s", line)
		}
	}
}

// TestFreestandingRejects checks the diagnostic for each runtime service a
// freestanding build rejects. Each is reported at the loader's own code.
func TestFreestandingRejects(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{
			name: "heap",
			body: `
var keep *uint32

//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	keep = new(uint32)
	return 0
}`,
			want: `"loader.go":17:9): error: freestanding build: heap allocation`,
		},
		{
			name: "interface",
			body: `
type device interface{ Reset() uint32 }

type chip struct{ id uint32 }

func (c *chip) Reset() uint32 { return c.id }

var dev chip

//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	var d device = &dev
	return d.Reset()
}`,
			want: "freestanding build: type descriptor (interface conversion, type switch, or reflection)",
		},
		{
			name: "needsInit",
			body: `
func makeTable() [4]uint32 { return [4]uint32{1, 2, 3, 4} }

var tbl = makeTable()

//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	return tbl[fnc&3]
}`,
			want: "freestanding build: global 'flmtest.tbl' needs package initialization",
		},
		{
			name: "devDscr",
			body: `
//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	return adr - FlashDevice[1]
}`,
			want: "freestanding build: 'FlashDevice' is in DevDscr, which hosts do not load into target RAM",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := freestandingPrelude + tc.body + `

//sigo:export ProgramPage
func ProgramPage(adr, sz uint32, buf *byte) uint32 { return 0 }
`
			ir, diags := lowerFreestandingForTest(t, src)
			if ir != "" {
				t.Fatalf("freestanding lowering accepted the %s case", tc.name)
			}
			if !strings.Contains(diags, tc.want) {
				t.Fatalf("diagnostics lack %q:\n%s", tc.want, diags)
			}
		})
	}
}
