package ssa

import (
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestIRRoundTrip prints the GoIR module of each _testdata program as sigoc
// build --dump-ir does, parses it back, and checks that the parsed module
// verifies and prints the same text: go-opt can only load a dump, to rerun
// the GoIR passes on it, if every type, attribute and operation reads back.
func TestIRRoundTrip(t *testing.T) {
	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("Failed to initialize staged SiGo stdlib: %v", err)
	}

	sourceFiles, _ := filepath.Glob("./_testdata/*.go")
	for _, sourceFile := range sourceFiles {
		t.Run(filepath.Base(sourceFile), func(t *testing.T) {
			if strings.Contains(sourceFile, "_disabled") {
				t.Skip("disabled")
			}

			mlirCtx := newGoIRContext()
			defer mlirCtx.Destroy()
			_, module := buildTestdataModule(t, env, mlirCtx, sourceFile)
			if !module.Operation().Verify() {
				t.Skip("the module does not verify; TestSSA reports it")
			}
			printed := printForDump(module.Operation())

			// Parse into a fresh context, as go-opt does: named types are
			// completed by the text alone.
			parseCtx := newGoIRContext()
			defer parseCtx.Destroy()
			parsed := mlir.NewModuleFromString(parseCtx, printed)
			if parsed.IsNull() {
				t.Fatalf("the printed module does not parse (the diagnostic is on stderr):\n%s", printed)
			}
			defer parsed.Destroy()
			if !parsed.Operation().Verify() {
				t.Fatalf("the parsed module does not verify")
			}

			if reprinted := printForDump(parsed.Operation()); reprinted != printed {
				want := strings.Split(printed, "\n")
				got := strings.Split(reprinted, "\n")
				for i := 0; i < len(want) || i < len(got); i++ {
					var w, g string
					if i < len(want) {
						w = want[i]
					}
					if i < len(got) {
						g = got[i]
					}
					if w != g {
						t.Fatalf("the parsed module prints differently, from line %d:\nprinted:  %s\nreparsed: %s", i+1, w, g)
					}
				}
			}
		})
	}
}

func newGoIRContext() mlir.Context {
	ctx := mlir.NewContext()
	goir.DialectHandle().RegisterDialect(ctx)
	ctx.LoadAllAvailableDialects()
	return ctx
}

// printForDump prints op as sigoc build --dump-ir writes its dumps: with
// locations, in their parseable form.
func printForDump(op mlir.Operation) string {
	flags := mlir.NewOpPrintingFlags().
		WithEnableDebugInfo(true, false).
		WithPrintNameLocAsPrefix()
	defer flags.Destroy()
	return op.StringWithFlags(flags)
}
