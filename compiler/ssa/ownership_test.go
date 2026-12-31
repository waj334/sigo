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

// compileToPreLoweringGoIR parses, type-checks, and runs SSA emission into
// GoIR (verifying the module and its roundtrip print/parse), returning the
// pre-lowering GoIR text so tests can assert exact `go.own.*` ops and
// `go.func` ownership attributes before `LowerToCore` erases them.
func compileToPreLoweringGoIR(t *testing.T, filename, src string) string {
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

	irText := module.Operation().String()

	// Verify MLIR roundtrip parsing of all emitted go.own.* ops and attrs.
	roundtripCtx := mlir.NewContext()
	goir.InitModuleTranslation(roundtripCtx)
	goir.DialectHandle().RegisterDialect(roundtripCtx)
	roundtripCtx.LoadAllAvailableDialects()
	roundtripCtx.EnableMultithreading(false)
	defer roundtripCtx.Destroy()

	reparsed := mlir.NewModuleFromString(roundtripCtx, irText)
	if reparsed.IsNull() || !reparsed.Operation().Verify() {
		t.Fatalf("roundtrip MLIR parse/verify failed for ownership IR")
	}

	// Verify the full GoIR lowering pipeline erases every go.own.* op cleanly.
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR lowering pipeline failed")
	}
	lowered := module.Operation().String()
	if strings.Contains(lowered, "go.own.") {
		t.Fatalf("expected LowerToCore to erase all go.own.* ops; remaining IR:\n%s", lowered)
	}

	return irText
}

func extractGoIRFuncBody(t *testing.T, ir, sym string) string {
	t.Helper()
	// Free functions print as `go.func @sym(`, while methods print with their
	// receiver first: `go.func (%arg0: ...) @sym(`.
	start := -1
	for _, needle := range []string{"@" + sym + "(", `@"` + sym + `"(`} {
		idx := strings.Index(ir, needle)
		for idx >= 0 {
			lineStart := strings.LastIndex(ir[:idx], "\n") + 1
			if strings.HasPrefix(strings.TrimSpace(ir[lineStart:idx]), "go.func") {
				start = lineStart
				break
			}
			next := strings.Index(ir[idx+len(needle):], needle)
			if next < 0 {
				break
			}
			idx = idx + len(needle) + next
		}
		if start >= 0 {
			break
		}
	}
	if start < 0 {
		t.Fatalf("GoIR function %q not found", sym)
	}
	rest := ir[start:]
	end := strings.Index(rest, "\n  }\n")
	if end < 0 {
		return rest
	}
	return rest[:end+5]
}

// TestOwnershipGoIROpsAndAttrs verifies Phase 2 GoIR emission:
// - all 6 go.own.* ops (move, borrow, reborrow, drop, region_reset, check_access)
// - GEP field_indices extraction on &local.Field and &m.Ptr().Field
// - disjoint SplitAt reborrow
// - named borrow wrapper types (`type NamedRef mem.Ref[T]`, `type NamedMut mem.Mut[T]`)
// - //sigo:affine, //sigo:drop, //sigo:lifetime, //sigo:ro, //sigo:mut, //sigo:trusted, //sigo:safe
// - MLIR roundtrip verification & complete erasure in LowerToCore.
func TestOwnershipGoIROpsAndAttrs(t *testing.T) {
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

//sigo:affine
type Guard struct {
	id uint32
}

//sigo:drop
func (g *Guard) Release() {
	g.id = 0
}

type Packet struct {
	Seq     uint32
	Payload mem.Slice[byte]
}

type NamedRef mem.Ref[Link]
type NamedMut mem.Mut[Link]

func (m NamedMut) BumpTX() {
	mem.Mut[Link](m).Ptr().TX++
}

//sigo:ro
func (l *Link) ReadTX() uint32 {
	return l.TX
}

//sigo:mut
func (l *Link) WriteTX(v uint32) {
	l.TX = v
}

//sigo:lifetime a|b, b
func pickBoth(a, b mem.Ref[Link]) (mem.Ref[Link], mem.Ref[Link]) {
	return a, b
}

//sigo:trusted
func rawPeek(r mem.Ref[Link]) *Link {
	return mem.UnsafeRawPtr(r)
}

//go:noinline
func exerciseOwnership() uint32 {
	// 1. Box borrow + drop + Mut downgrade/reborrow + check_access
	box := mem.New[Link]()
	bm := box.Mut()
	bm.Set(Link{TX: 10, RX: 20})
	txField := mem.BorrowMut(&bm.Ptr().TX)
	txField.Set(11)
	br := bm.Ref()
	sum := br.Load().TX
	box.Free()

	// 2. Stack local field borrow + Replace
	local := Link{TX: 1, RX: 2}
	fRef := mem.Borrow(&local.RX)
	sum += fRef.Load()
	prev := mem.Replace(mem.BorrowMut(&local), Link{TX: 3, RX: 4})
	sum += prev.TX

	// 3. Slice borrow + Sub + SplitAt disjoint
	sl := mem.MakeSlice[uint32](4, 4)
	ms := sl.Mut()
	left, right := ms.SplitAt(2)
	left.Set(0, 5)
	rightSub := right.Sub(0, 1)
	rightSub.Set(0, 6)
	sum += sl.Ref().Sub(0, 2).At(0)
	sl.Free()

	// 4. Transitive affine move & custom //sigo:affine + //sigo:drop
	pkt := Packet{Seq: 9, Payload: mem.MakeSlice[byte](0, 8)}
	pkt2 := pkt
	sum += pkt2.Seq
	pkt2.Payload.Free()

	g := Guard{id: 1}
	g2 := g
	g2.Release()

	// 5. Named Mut wrapper auto-reborrows on method calls
	nm := NamedMut(mem.BorrowMut(&local))
	nm.BumpTX()
	nm.BumpTX()

	// 6. Arena region borrow + reset + free
	a := arena.New(256)
	av := arena.NewValue[Link](a)
	av.TX = 7
	sum += av.TX
	a.Reset()
	a.Free()

	// 7. Call annotated helpers
	r1, r2 := pickBoth(mem.Borrow(&local), mem.Borrow(&local))
	sum += r1.Ptr().TX + r2.Ptr().RX
	_ = rawPeek(mem.Borrow(&local))
	sum += local.ReadTX()
	local.WriteTX(sum)

	return sum
}

func main() {
	_ = exerciseOwnership()
}
`
	ir := compileToPreLoweringGoIR(t, "ownership_ops.go", src)

	body := extractGoIRFuncBody(t, ir, "main.exerciseOwnership")
	for _, want := range []string{
		"go.own.borrow shared",
		"go.own.borrow mut",
		"go.own.borrow region",
		"fields [1]",
		"fields [0]",
		"go.own.reborrow shared",
		"go.own.reborrow mut",
		"disjoint",
		"go.own.move",
		"go.own.drop",
		"go.own.region_reset",
		"go.own.check_access read",
		"go.own.check_access write",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("expected %q in exerciseOwnership GoIR; got:\n%s", want, body)
		}
	}

	// Verify function attributes attached to go.func declarations.
	if !strings.Contains(body, "go.safe") {
		t.Errorf("expected file-level //sigo:safe to attach go.safe to exerciseOwnership:\n%s", body)
	}

	pickBody := extractGoIRFuncBody(t, ir, "main.pickBoth")
	if !strings.Contains(pickBody, "go.lifetime_map = [[0, 0], [0, 1], [1, 1]]") {
		t.Errorf("expected explicit //sigo:lifetime a|b, b -> [[0, 0], [0, 1], [1, 1]] on pickBoth:\n%s", pickBody)
	}

	readBody := extractGoIRFuncBody(t, ir, "main.Link.ReadTX")
	if !strings.Contains(readBody, `go.receiver_mode = "ro"`) {
		t.Errorf("expected //sigo:ro on Link.ReadTX:\n%s", readBody)
	}

	writeBody := extractGoIRFuncBody(t, ir, "main.Link.WriteTX")
	if !strings.Contains(writeBody, `go.receiver_mode = "mut"`) {
		t.Errorf("expected //sigo:mut on Link.WriteTX:\n%s", writeBody)
	}

	releaseBody := extractGoIRFuncBody(t, ir, "main.Guard.Release")
	if !strings.Contains(releaseBody, `go.drop_type = "main.Guard"`) {
		t.Errorf("expected //sigo:drop on Guard.Release to attach go.drop_type:\n%s", releaseBody)
	}

	rawPeekBody := extractGoIRFuncBody(t, ir, "main.rawPeek")
	if !strings.Contains(rawPeekBody, "go.trusted") {
		t.Errorf("expected //sigo:trusted on rawPeek:\n%s", rawPeekBody)
	}
	if strings.Contains(rawPeekBody, "go.safe") {
		t.Errorf("expected //sigo:trusted function to override file-level go.safe:\n%s", rawPeekBody)
	}
}

// TestBorrowDoesNotCauseSpuriousHeapEscape verifies that borrowing a stack
// local via mem.Borrow / mem.BorrowMut (including field borrows) keeps the
// local on the stack with zero @runtime.alloc calls after lowering.
func TestBorrowDoesNotCauseSpuriousHeapEscape(t *testing.T) {
	const src = `package main

import "mem"

type Stats struct {
	Frames uint32
	Drops  uint32
}

//go:noinline
func addFrame(s mem.Mut[Stats]) {
	s.Ptr().Frames++
}

//go:noinline
func readFrames(s mem.Ref[Stats]) uint32 {
	return s.Ptr().Frames
}

//go:noinline
func useStackBorrows() uint32 {
	var st Stats
	addFrame(mem.BorrowMut(&st))
	r := mem.Borrow(&st.Frames)
	return readFrames(mem.Borrow(&st)) + r.Load()
}

func main() {
	_ = useStackBorrows()
}
`
	ir := compileToLLVMIRWithOpt(t, "borrow_no_escape.go", src, "0")
	body := extractLLVMFuncBody(t, ir, "main.useStackBorrows")
	if strings.Contains(body, "@runtime.alloc") {
		t.Errorf("expected stack borrows to keep Stats on stack without @runtime.alloc; body:\n%s", body)
	}
}
