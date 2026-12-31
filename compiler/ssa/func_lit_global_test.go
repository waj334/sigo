package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"regexp"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestFuncLitDoesNotCapturePackageVars verifies that function literals
// referencing package-level variables access them directly as globals instead
// of capturing them in a heap-allocated closure context, while still capturing
// enclosing local variables (including locals that shadow a package variable).
func TestFuncLitDoesNotCapturePackageVars(t *testing.T) {
	const src = `package main

var pkgCounter int

func useGlobalOnly() func() int {
	return func() int {
		pkgCounter++
		return pkgCounter
	}
}

func useGlobalNested() func() func() int {
	return func() func() int {
		return func() int {
			return pkgCounter
		}
	}
}

func useGlobalAndLocal(delta int) func() int {
	return func() int {
		pkgCounter += delta
		return pkgCounter
	}
}

func useShadowedLocal() func() int {
	pkgCounter := 42
	return func() int {
		return pkgCounter
	}
}

func main() {
	println(useGlobalOnly()(), useGlobalNested()()(), useGlobalAndLocal(3)(), useShadowedLocal()())
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "func_lit_global.go", src, parser.ParseComments)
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
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)
	defer mlirCtx.Destroy()

	module := env.NewMLIRModule(mlirCtx)
	builder := NewBuilder(Config{
		NumWorkers:          1,
		Fset:                env.fset,
		Ctx:                 mlirCtx,
		Sizes:               env.sizes,
		Module:              module,
		Program:             program,
		ForceEmitPackages:   map[string]bool{"main": true},
		SkipRuntimeAutoEmit: true,
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}
	if !module.Operation().Verify() {
		t.Fatalf("MLIR verification failed")
	}

	goirText := module.Operation().String()

	goFuncBody := func(name string) string {
		t.Helper()
		re := regexp.MustCompile(`(?m)^\s*go\.func @` + regexp.QuoteMeta(name) + `\b`)
		loc := re.FindStringIndex(goirText)
		if loc == nil {
			t.Fatalf("go.func @%s not found in GoIR", name)
		}
		rest := goirText[loc[0]:]
		end := strings.Index(rest, "\n  }\n")
		if end < 0 {
			t.Fatalf("end of go.func @%s not found", name)
		}
		return rest[:end+len("\n  }\n")]
	}

	anonNameRe := regexp.MustCompile(`addressOf @(anon_func_[0-9A-F]+)`)

	// 1. useGlobalOnly: no closure context allocation, anon accesses @main.pkgCounter directly.
	useGlobalOnlyBody := goFuncBody("main.useGlobalOnly")
	if strings.Contains(useGlobalOnlyBody, "alloca") {
		t.Errorf("main.useGlobalOnly should not allocate a closure context:\n%s", useGlobalOnlyBody)
	}
	if strings.Contains(useGlobalOnlyBody, "at 1 : !runtime2E_func") {
		t.Errorf("main.useGlobalOnly should leave closure context pointer null:\n%s", useGlobalOnlyBody)
	}
	m := anonNameRe.FindStringSubmatch(useGlobalOnlyBody)
	if m == nil {
		t.Fatalf("anon_func not found in main.useGlobalOnly:\n%s", useGlobalOnlyBody)
	}
	anonGlobalOnlyBody := goFuncBody(m[1])
	if !strings.Contains(anonGlobalOnlyBody, "addressOf @main.pkgCounter") {
		t.Errorf("%s should reference @main.pkgCounter directly:\n%s", m[1], anonGlobalOnlyBody)
	}
	if strings.Contains(anonGlobalOnlyBody, "go.gep") {
		t.Errorf("%s should not unpack captures from context:\n%s", m[1], anonGlobalOnlyBody)
	}

	// 2. useGlobalNested: neither outer nor inner literal captures pkgCounter.
	useGlobalNestedBody := goFuncBody("main.useGlobalNested")
	if strings.Contains(useGlobalNestedBody, "alloca") {
		t.Errorf("main.useGlobalNested should not allocate a closure context:\n%s", useGlobalNestedBody)
	}
	mOuter := anonNameRe.FindStringSubmatch(useGlobalNestedBody)
	if mOuter == nil {
		t.Fatalf("outer anon_func not found in main.useGlobalNested:\n%s", useGlobalNestedBody)
	}
	outerBody := goFuncBody(mOuter[1])
	if strings.Contains(outerBody, "alloca") || strings.Contains(outerBody, "go.gep") {
		t.Errorf("outer %s should not capture pkgCounter:\n%s", mOuter[1], outerBody)
	}
	mInner := anonNameRe.FindStringSubmatch(outerBody)
	if mInner == nil {
		t.Fatalf("inner anon_func not found in %s:\n%s", mOuter[1], outerBody)
	}
	innerBody := goFuncBody(mInner[1])
	if !strings.Contains(innerBody, "addressOf @main.pkgCounter") {
		t.Errorf("inner %s should reference @main.pkgCounter directly:\n%s", mInner[1], innerBody)
	}
	if strings.Contains(innerBody, "go.gep") {
		t.Errorf("inner %s should not unpack captures from context:\n%s", mInner[1], innerBody)
	}

	// 3. useGlobalAndLocal: captures only delta (1-field struct), not pkgCounter.
	useGlobalAndLocalBody := goFuncBody("main.useGlobalAndLocal")
	if strings.Contains(useGlobalAndLocalBody, "addressOf @main.pkgCounter") {
		t.Errorf("main.useGlobalAndLocal should not take address of @main.pkgCounter for capture:\n%s", useGlobalAndLocalBody)
	}
	if !strings.Contains(useGlobalAndLocalBody, `zero : !go.struct<{("arg$0" !go.ptr<!go.si>)}>`) {
		t.Errorf("main.useGlobalAndLocal should build a 1-field capture struct for delta only:\n%s", useGlobalAndLocalBody)
	}
	mMixed := anonNameRe.FindStringSubmatch(useGlobalAndLocalBody)
	if mMixed == nil {
		t.Fatalf("anon_func not found in main.useGlobalAndLocal:\n%s", useGlobalAndLocalBody)
	}
	anonMixedBody := goFuncBody(mMixed[1])
	if !strings.Contains(anonMixedBody, "addressOf @main.pkgCounter") {
		t.Errorf("%s should reference @main.pkgCounter directly:\n%s", mMixed[1], anonMixedBody)
	}

	// 4. useShadowedLocal: captures the local shadowing pkgCounter, not the global.
	useShadowedBody := goFuncBody("main.useShadowedLocal")
	if !strings.Contains(useShadowedBody, "at 1 : !runtime2E_func") {
		t.Errorf("main.useShadowedLocal should capture the shadowing local:\n%s", useShadowedBody)
	}
	mShadow := anonNameRe.FindStringSubmatch(useShadowedBody)
	if mShadow == nil {
		t.Fatalf("anon_func not found in main.useShadowedLocal:\n%s", useShadowedBody)
	}
	anonShadowBody := goFuncBody(mShadow[1])
	if strings.Contains(anonShadowBody, "addressOf @main.pkgCounter") {
		t.Errorf("%s should read the captured local, not @main.pkgCounter:\n%s", mShadow[1], anonShadowBody)
	}

	// 5. Full lowering to LLVM IR succeeds and verifies cleanly.
	compileToLLVMIR(t, "func_lit_global.go", src)

	// 6. Freestanding mode accepts a function literal that only uses a package variable.
	freestandingSrc := freestandingPrelude + `
var globalState uint32

//sigo:export Init
func Init(adr, clk, fnc uint32) uint32 {
	fn := func(v uint32) uint32 {
		globalState = v
		return globalState
	}
	return fn(adr)
}
`
	if ir, diags := lowerFreestandingForTest(t, freestandingSrc); ir == "" {
		t.Fatalf("freestanding lowering rejected literal using package var:\n%s", diags)
	}
}
