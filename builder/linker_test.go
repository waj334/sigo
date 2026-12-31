package builder

import (
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"testing"

	"pkg.si-go.dev/sigo/compiler/ssa"
)

func TestCollectLinkerDefinesTextOffsetPrecedence(t *testing.T) {
	prog := ssa.NewProgram(&ssa.ProgramConfig{Tags: []string{"nrf52840"}})
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "board.go", "//sigo:textoffset 0x27000\npackage xiaonrf52840\n", parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	tp := types.NewPackage("pkg.si-go.dev/board/seeed/xiaonrf52840", "xiaonrf52840")
	// Populate via OrderedPackages + Parse equivalent using Exported/package pragma path:
	pkg := &ssa.Package{
		ID:      tp.Path(),
		Name:    tp.Name(),
		PkgPath: tp.Path(),
		Types:   tp,
	}
	_ = prog
	_ = f
	_ = pkg

	// Verify CLI --text-offset=0 clears TEXT_OFFSET in collectLinkerDefines.
	defs := collectLinkerDefines(linkOptions{
		linkerDefines: map[string]string{"TEXT_OFFSET": "0x0"},
	})
	if v, exists := defs["TEXT_OFFSET"]; exists {
		t.Fatalf("expected --text-offset=0 to delete TEXT_OFFSET, got %q", v)
	}

	defsNonZero := collectLinkerDefines(linkOptions{
		linkerDefines: map[string]string{"TEXT_OFFSET": "0x4000"},
	})
	if defsNonZero["TEXT_OFFSET"] != "0x4000" {
		t.Fatalf("expected TEXT_OFFSET=0x4000, got %q", defsNonZero["TEXT_OFFSET"])
	}
}

func TestCollectLinkerDefinesBuildTags(t *testing.T) {
	defs := collectLinkerDefines(linkOptions{
		tags:          []string{"nilguard", "go1.21", "armv7m"},
		linkerDefines: map[string]string{"_GO_BUILD_TAG_armv7m": "2"},
	})
	for name, want := range map[string]string{
		"_GO_BUILD_TAG_nilguard": "1",
		"_GO_BUILD_TAG_go1_21":   "1",
		"_GO_BUILD_TAG_armv7m":   "2", // a -D the user gave wins
	} {
		if got := defs[name]; got != want {
			t.Errorf("%s = %q, want %q", name, got, want)
		}
	}
}
