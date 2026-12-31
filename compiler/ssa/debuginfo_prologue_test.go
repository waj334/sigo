package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"regexp"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestDebugInfoPrologueStores verifies that the stores spilling parameters,
// the receiver and a closure's captured variables to their stack slots have
// line 0 and are the first stores to those slots. LLVM places prologue_end on
// the first instruction with a line, so a debugger stopping on a function
// must find its parameters stored by then.
func TestDebugInfoPrologueStores(t *testing.T) {
	const src = `package main

type Counter struct{ n int }

func (c *Counter) Add(delta int, label string) int {
	c.n += delta
	return c.n + len(label)
}

func Parked(count int) int {
	return count * 2
}

func Run() int {
	c := &Counter{n: 40}
	base := 7
	f := func(x int) int {
		return x + base
	}
	return Parked(6) + c.Add(2, "two") + f(3)
}

func main() {
	_ = Run()
}
`
	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "prologue.go", src, parser.ParseComments)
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
		t.Fatalf("GoIR lowering failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()
	ir := llvmModule.String()

	lineOf := map[string]string{}
	for _, m := range regexp.MustCompile(`(?m)^(![0-9]+) = !DILocation\(line: ([0-9]+)`).FindAllStringSubmatch(ir, -1) {
		lineOf[m[1]] = m[2]
	}
	storeRe := regexp.MustCompile(`^\s*store \S+ (%[0-9]+), ptr (%[0-9]+).*!dbg (![0-9]+)`)
	loadRe := regexp.MustCompile(`^\s*(%[0-9]+) = load ptr, ptr (%[0-9]+).*!dbg (![0-9]+)`)

	// check verifies that every parameter of fn (minus skip leading ones) is
	// spilled with line 0 by the first store to its slot.
	check := func(fn string, params, skip int) {
		t.Helper()
		start := regexp.MustCompile(`(?m)^define [^@]*@` + fn + `\(`).FindStringIndex(ir)
		if start == nil {
			t.Errorf("%s: function not found", fn)
			return
		}
		body := ir[start[0]:]
		body = body[:strings.Index(body, "\n}\n")]

		isParam := map[string]bool{}
		for i := skip; i < params; i++ {
			isParam["%"+string(rune('0'+i))] = true
		}
		stored := map[string]bool{}
		for _, line := range strings.Split(body, "\n") {
			if m := loadRe.FindStringSubmatch(line); m != nil && skip > 0 && m[2] != "" {
				// A captured variable's address, loaded from the context.
				if l := lineOf[m[3]]; l == "0" {
					isParam[m[1]] = true
				}
			}
			m := storeRe.FindStringSubmatch(line)
			if m == nil {
				continue
			}
			value, slot, loc := m[1], m[2], m[3]
			if isParam[value] {
				if stored[slot] {
					t.Errorf("%s: slot %s of %s was stored to before the spill:\n%s", fn, slot, value, body)
				}
				if l := lineOf[loc]; l != "0" {
					t.Errorf("%s: spill of %s has line %s, want 0", fn, value, l)
				}
				delete(isParam, value)
			}
			stored[slot] = true
		}
		for value := range isParam {
			if strings.HasPrefix(value, "%") && len(value) == 2 {
				t.Errorf("%s: no spill of %s found:\n%s", fn, value, body)
			}
		}
	}
	check(`main.Parked`, 1, 0)
	check(`main.Counter.Add`, 3, 0)

	closure := regexp.MustCompile(`(?m)^define [^@]*@(anon_func_[0-9A-F]+)\(ptr %0, i32 %1\)`).FindStringSubmatch(ir)
	if closure == nil {
		t.Fatalf("closure not found")
	}
	check(closure[1], 2, 1)
}
