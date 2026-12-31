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

func compileToLLVMIRWithOpt(t *testing.T, filename, src, optLevel string) string {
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
	if optLevel != "" {
		pipeline.SetOptimizationLevel(module, optLevel)
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR pipeline failed (optLevel=%q)", optLevel)
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed (optLevel=%q)", optLevel)
	}
	defer llvmModule.Dispose()
	return llvmModule.String()
}

func extractLLVMFuncBody(t *testing.T, ir, sym string) string {
	t.Helper()
	re := regexp.MustCompile(`(?m)^define [^@]*@"?` + regexp.QuoteMeta(sym) + `"?\(`)
	loc := re.FindStringIndex(ir)
	if loc == nil {
		t.Fatalf("LLVM function @%s not found in IR", sym)
	}
	rest := ir[loc[0]:]
	end := strings.Index(rest, "\n}\n")
	if end < 0 {
		t.Fatalf("unterminated LLVM function @%s", sym)
	}
	return rest[:end+3]
}

// TestGoInlineDirectivesAndHeuristics verifies that GoInlinePass honors
// //go:inline, //go:noinline (including precedence over //go:inline),
// -O0 vs -O2/-Oz heuristic thresholds, safety rules (defer/recover/recursion),
// and named-return isolation.
func TestGoInlineDirectivesAndHeuristics(t *testing.T) {
	const src = `package main

//go:inline
func forcedAdd(a, b int) int {
	if a > b {
		return a + b + 1
	}
	return a + b
}

//go:noinline
func neverInline(a int) int {
	return a + 7
}

//go:inline
//go:noinline
func noinlineWins(a int) int {
	return a * 3
}

func smallHeuristic(a int) int {
	return a + 42
}

func hasDefer(a int) (res int) {
	res = a + 1
	defer func() { res += 2 }()
	return
}

func alwaysPanics(msg string) int {
	panic(msg)
}

func selfRec(n int) int {
	if n <= 0 {
		return 1
	}
	return n * selfRec(n-1)
}

func mutA(n int) int {
	if n <= 0 {
		return 0
	}
	return mutB(n - 1)
}

func mutB(n int) int {
	if n <= 0 {
		return 1
	}
	return mutA(n - 1)
}

//go:inline
func calleeNamedRet(x int) (r int) {
	r = x + 5
	return
}

//go:noinline
func callerWithDeferAndNamedRet(x int) (out int) {
	defer func() { out += 10 }()
	out = calleeNamedRet(x)
	return
}

//go:noinline
//sigo:export
func driver(x int) int {
	v := forcedAdd(x, 2)
	v += neverInline(v)
	v += noinlineWins(v)
	v += smallHeuristic(v)
	v += hasDefer(v)
	if x < -1000 {
		v += alwaysPanics("boom")
	}
	v += selfRec(v)
	v += mutA(v)
	v += callerWithDeferAndNamedRet(v)
	return v
}

func main() {
	_ = driver(3)
}
`

	// At -O0: //go:inline IS inlined; heuristic & //go:noinline are NOT inlined.
	irO0 := compileToLLVMIRWithOpt(t, "inline_directives.go", src, "0")
	driverO0 := extractLLVMFuncBody(t, irO0, "main.driver")
	if strings.Contains(driverO0, "@main.forcedAdd(") {
		t.Errorf("-O0: expected //go:inline main.forcedAdd to be inlined into main.driver")
	}
	if !strings.Contains(driverO0, "@main.neverInline(") {
		t.Errorf("-O0: expected //go:noinline main.neverInline NOT to be inlined")
	}
	if !strings.Contains(driverO0, "@main.noinlineWins(") {
		t.Errorf("-O0: expected //go:noinline to take precedence over //go:inline")
	}
	if !strings.Contains(driverO0, "@main.smallHeuristic(") {
		t.Errorf("-O0: expected normal function main.smallHeuristic NOT to be inlined at -O0")
	}
	if !strings.Contains(driverO0, "@main.hasDefer(") {
		t.Errorf("-O0: expected deferring function main.hasDefer NOT to be inlined")
	}
	if !strings.Contains(driverO0, "@main.selfRec(") {
		t.Errorf("-O0: expected recursive function main.selfRec NOT to be inlined")
	}

	// Verify callerWithDeferAndNamedRet inlined calleeNamedRet without corrupting IR.
	namedRetBody := extractLLVMFuncBody(t, irO0, "main.callerWithDeferAndNamedRet")
	if strings.Contains(namedRetBody, "@main.calleeNamedRet(") {
		t.Errorf("-O0: expected //go:inline main.calleeNamedRet to be inlined into main.callerWithDeferAndNamedRet")
	}

	// Verify LLVM noinline attribute is emitted on //go:noinline functions so LLVM
	// won't inline them later either.
	checkNoInlineAttr := func(ir, sym string) {
		t.Helper()
		defRe := regexp.MustCompile(`(?m)^define [^@]*@` + regexp.QuoteMeta(sym) + `\([^)]*\)[^{]*#([0-9]+)`)
		m := defRe.FindStringSubmatch(ir)
		if m == nil {
			t.Errorf("expected attribute group on @%s", sym)
			return
		}
		attrRe := regexp.MustCompile(`(?m)^attributes #` + m[1] + ` = \{([^}]*)\}`)
		am := attrRe.FindStringSubmatch(ir)
		if am == nil || !strings.Contains(am[1], "noinline") {
			t.Errorf("expected LLVM noinline attribute on @%s, got %v", sym, am)
		}
		if am != nil && strings.Contains(am[1], "alwaysinline") {
			t.Errorf("expected noinline to suppress alwaysinline on @%s, got %q", sym, am[1])
		}
	}
	checkNoInlineAttr(irO0, "main.neverInline")
	checkNoInlineAttr(irO0, "main.noinlineWins")

	// At -O2: smallHeuristic IS inlined by GoInlinePass; noinline, defer, and recursion still NOT inlined.
	irO2 := compileToLLVMIRWithOpt(t, "inline_directives.go", src, "2")
	driverO2 := extractLLVMFuncBody(t, irO2, "main.driver")
	if strings.Contains(driverO2, "@main.forcedAdd(") {
		t.Errorf("-O2: expected main.forcedAdd to be inlined")
	}
	if strings.Contains(driverO2, "@main.smallHeuristic(") {
		t.Errorf("-O2: expected smallHeuristic to be inlined by GoInlinePass at -O2")
	}
	if !strings.Contains(driverO2, "@main.neverInline(") {
		t.Errorf("-O2: expected //go:noinline main.neverInline NOT to be inlined")
	}
	if !strings.Contains(driverO2, "@main.noinlineWins(") {
		t.Errorf("-O2: expected //go:noinline to beat //go:inline at -O2")
	}
	if !strings.Contains(driverO2, "@main.hasDefer(") {
		t.Errorf("-O2: expected deferring function main.hasDefer NOT to be inlined")
	}
	if !strings.Contains(driverO2, "@main.selfRec(") {
		t.Errorf("-O2: expected recursive function main.selfRec NOT to be inlined")
	}
	if !strings.Contains(driverO2, "@main.alwaysPanics(") {
		t.Errorf("-O2: expected panicking function main.alwaysPanics NOT to be inlined")
	}
	checkNoInlineAttr(irO2, "main.neverInline")
	checkNoInlineAttr(irO2, "main.noinlineWins")
}

// TestGoInlineDebugInfoMatchesOriginalFunction verifies that when functions are
// inlined (including nested inlining outer -> middle -> leaf and promoted
// parameter debug values), the resulting LLVM instructions carry DILocation
// scopes belonging to the original inlined function's DISubprogram with valid
// inlinedAt chains pointing back to the caller.
func TestGoInlineDebugInfoMatchesOriginalFunction(t *testing.T) {
	const src = `package main

func leaf(a, b int) int {
	sum := a + b
	if sum > 10 {
		return sum * 2
	}
	return sum + 1
}

func middle(x int) int {
	y := leaf(x, 4)
	return y + 3
}

//go:noinline
//sigo:export
func outer(z int) int {
	return middle(z)
}

func main() {
	_ = outer(7)
}
`

	ir := compileToLLVMIRWithOpt(t, "inline_debug.go", src, "2")
	outerBody := extractLLVMFuncBody(t, ir, "main.outer")
	if strings.Contains(outerBody, "@main.middle(") {
		t.Fatalf("expected main.middle to be inlined into main.outer")
	}
	if strings.Contains(outerBody, "@main.leaf(") {
		t.Fatalf("expected main.leaf to be transitively inlined into main.outer")
	}

	// Map DISubprogram metadata IDs -> linkageName.
	spName := map[string]string{}
	spRe := regexp.MustCompile(`(?m)^(![0-9]+) = distinct !DISubprogram\([^)]*linkageName: "([^"]+)"`)
	for _, m := range spRe.FindAllStringSubmatch(ir, -1) {
		spName[m[1]] = m[2]
	}

	// Map DILexicalBlock -> parent scope so we can resolve any scope to its DISubprogram.
	lexParent := map[string]string{}
	lexRe := regexp.MustCompile(`(?m)^(![0-9]+) = distinct !DILexicalBlock\(scope: (![0-9]+)`)
	for _, m := range lexRe.FindAllStringSubmatch(ir, -1) {
		lexParent[m[1]] = m[2]
	}
	resolveSubprogram := func(scope string) string {
		for i := 0; i < 32; i++ {
			if name, ok := spName[scope]; ok {
				return name
			}
			parent, ok := lexParent[scope]
			if !ok {
				return ""
			}
			scope = parent
		}
		return ""
	}

	// Parse DILocations: id -> (scope, inlinedAt).
	type diLoc struct {
		scope     string
		inlinedAt string
	}
	locs := map[string]diLoc{}
	locRe := regexp.MustCompile(`(?m)^(![0-9]+) = !DILocation\([^)]*scope: (![0-9]+)(?:[^)]*inlinedAt: (![0-9]+))?`)
	for _, m := range locRe.FindAllStringSubmatch(ir, -1) {
		locs[m[1]] = diLoc{scope: m[2], inlinedAt: m[3]}
	}

	// Inspect every !dbg attachment inside main.outer and verify we see:
	// 1) ops attributed to main.middle with inlinedAt in main.outer
	// 2) ops attributed to main.leaf with inlinedAt in main.middle -> inlinedAt in main.outer
	var sawMiddleInOuter, sawLeafInMiddleInOuter bool
	dbgRe := regexp.MustCompile(`!dbg (![0-9]+)`)
	for _, m := range dbgRe.FindAllStringSubmatch(outerBody, -1) {
		l, ok := locs[m[1]]
		if !ok {
			continue
		}
		fn0 := resolveSubprogram(l.scope)
		if l.inlinedAt == "" {
			continue
		}
		parentLoc := locs[l.inlinedAt]
		fn1 := resolveSubprogram(parentLoc.scope)
		if fn0 == "main.middle" && fn1 == "main.outer" {
			sawMiddleInOuter = true
		}
		if fn0 == "main.leaf" && fn1 == "main.middle" && parentLoc.inlinedAt != "" {
			grandLoc := locs[parentLoc.inlinedAt]
			if resolveSubprogram(grandLoc.scope) == "main.outer" {
				sawLeafInMiddleInOuter = true
			}
		}
	}

	if !sawMiddleInOuter {
		t.Errorf("expected inlined ops in main.outer to carry DILocation scope=main.middle with inlinedAt=main.outer")
	}
	if !sawLeafInMiddleInOuter {
		t.Errorf("expected transitively inlined ops in main.outer to carry nested DILocation chain leaf -> middle -> outer")
	}
}

// TestGoInlineInterfaceCanonicalization verifies that inlining a helper taking
// an interface argument with a concrete value folds concrete TypeAssertOp and
// ChangeInterfaceOp without emitting runtime.interfaceAssert.
func TestGoInlineInterfaceCanonicalization(t *testing.T) {
	const src = `package main

type box struct{ v int }

func unwrapBox(x any) (int, bool) {
	b, ok := x.(*box)
	if !ok {
		return 0, false
	}
	return b.v, true
}

//go:noinline
//sigo:export
func readBox(b *box) (int, bool) {
	return unwrapBox(b)
}

func main() {
	b := &box{v: 99}
	_, _ = readBox(b)
}
`

	ir := compileToLLVMIRWithOpt(t, "inline_iface.go", src, "2")
	body := extractLLVMFuncBody(t, ir, "main.readBox")
	if strings.Contains(body, "@main.unwrapBox(") {
		t.Errorf("expected main.unwrapBox to be inlined into main.readBox")
	}
	if strings.Contains(body, "@runtime.interfaceAssert(") {
		t.Errorf("expected concrete type assertion on inlined MakeInterfaceOp to fold away runtime.interfaceAssert:\n%s", body)
	}
}

// TestGoInlineAndNotAndNamedBoolReturn verifies two regressions exposed by
// microcontroller register-builder inlining at -Oz:
//  1. LowerToCore's AndNotOpLowering when an inlined `andnot` becomes the first
//     op in a basic block (`op->getPrevNode() == nullptr`).
//  2. GoInlinerInterface::handleTerminator inserting a BitcastOp when a callee
//     returns an untyped/underlying `!go.bool` from a named-bool return type.
func TestGoInlineAndNotAndNamedBoolReturn(t *testing.T) {
	const src = `package main

type regVal uint32
type namedBool bool

const namedFalse namedBool = false

func (v regVal) withId(x uint8) regVal {
	return (v &^ 0xF) | (regVal(x) & 0xF)
}

func (v regVal) withFlag(set bool) regVal {
	if set {
		return v | 0x20000
	}
	return v &^ 0x20000
}

func getFlag(x uint32) namedBool {
	return (x & 0x100) != 0
}

var sink regVal

//go:noinline
//sigo:export
func exercise(x uint32) int {
	sink = regVal(0).withId(1).withFlag(true).withFlag(false)
	if getFlag(x) == namedFalse {
		return 1
	}
	return 2
}

func main() {
	_ = exercise(0x100)
}
`

	ir := compileToLLVMIRWithOpt(t, "inline_andnot_namedbool.go", src, "z")
	body := extractLLVMFuncBody(t, ir, "main.exercise")
	if strings.Contains(body, "@main.getFlag(") {
		t.Errorf("expected main.getFlag to be inlined into main.exercise at -Oz")
	}
}
