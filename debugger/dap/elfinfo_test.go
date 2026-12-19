package dap

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const fixtureSource = `package main

//go:noinline
func target(x int) int {
	return x*3 + 1
}

func main() {
	println(target(len("abc")))
}
`

// buildFixture builds a small Go program, statically and with Go's own
// linker, for an ELF with symbols and a line table. It returns the ELF and
// its source file.
func buildFixture(t *testing.T) (elfPath, source string) {
	t.Helper()
	dir := t.TempDir()
	source = filepath.Join(dir, "main.go")
	if err := os.WriteFile(source, []byte(fixtureSource), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module fixture\n\ngo 1.21\n"), 0o644)
	elfPath = filepath.Join(dir, "fixture")
	cmd := exec.Command("go", "build", "-o", elfPath, "-ldflags=-linkmode=internal", "-gcflags=all=-N -l", ".")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOFLAGS=", "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("can't build the fixture: %v\n%s", err, out)
	}
	return elfPath, source
}

func findSymbol(t *testing.T, info *elfInfo, name string) elfSymbol {
	t.Helper()
	for _, s := range info.symbols {
		if s.Name == name {
			return s
		}
	}
	t.Fatalf("no symbol %s", name)
	return elfSymbol{}
}

// TestELFInfo reads a program's symbols and line table: a function's
// bounds, and the source line of its instructions.
func TestELFInfo(t *testing.T) {
	elfPath, source := buildFixture(t)
	info, err := loadELFInfo(elfPath)
	if err != nil {
		t.Fatal(err)
	}
	target := findSymbol(t, info, "main.target")
	if target.Kind != "func" || target.Size == 0 {
		t.Fatalf("main.target: %+v", target)
	}
	fn, ok := info.function(target.Address + 2)
	if !ok || fn != target {
		t.Errorf("function(main.target+2) = %+v, %v", fn, ok)
	}
	path, line := info.lineFor(target.Address)
	if path != source || line < 4 || line > 5 {
		t.Errorf("lineFor(main.target) = %s:%d, want %s:4 or 5", path, line, source)
	}
	if _, ok := info.function(0); ok {
		t.Error("found a function at 0")
	}
}

// TestDisassembleRequest checks sigo/disassemble asks GDB for the whole
// function holding the address, from its start, and sigo/symbols lists the
// program's symbols.
func TestDisassembleRequest(t *testing.T) {
	elfPath, _ := buildFixture(t)
	info, err := loadELFInfo(elfPath)
	if err != nil {
		t.Fatal(err)
	}
	target := findSymbol(t, info, "main.target")
	s := startFakeSession(t, func(b *Backend) { b.ELF = elfPath })
	m := s.await("sigo/disassemble", response(s.send("sigo/disassemble", map[string]any{"address": fmt.Sprintf("%#x", target.Address+4)})))
	var body struct {
		Name       string
		Start, End uint64
	}
	if err := json.Unmarshal(m.Body, &body); err != nil || m.Success == nil || !*m.Success {
		t.Fatalf("sigo/disassemble: %+v %s", m, m.Body)
	}
	if body.Name != "main.target" || body.Start != target.Address || body.End != target.Address+target.Size {
		t.Errorf("got %+v, want main.target %+v", body, target)
	}
	s.waitFor("disassemble")

	// The code before the function's end is the function.
	m = s.await("sigo/disassemble", response(s.send("sigo/disassemble", map[string]any{"address": target.Address + target.Size, "before": true})))
	body.Name, body.Start, body.End = "", 0, 0
	if err := json.Unmarshal(m.Body, &body); err != nil || m.Success == nil || !*m.Success {
		t.Fatalf("sigo/disassemble before: %+v %s", m, m.Body)
	}
	if body.Name != "main.target" || body.Start != target.Address || body.End != target.Address+target.Size {
		t.Errorf("before: got %+v, want main.target %+v", body, target)
	}
	s.waitFor("disassemble")

	m = s.await("sigo/symbols", response(s.send("sigo/symbols", nil)))
	if m.Success == nil || !*m.Success || !strings.Contains(string(m.Body), `"main.target"`) {
		t.Errorf("sigo/symbols: %+v", m.Message)
	}
}

func TestParseAddress(t *testing.T) {
	for raw, want := range map[string]uint64{`4096`: 4096, `"0x1000"`: 4096, `"4096"`: 4096} {
		if got, err := parseAddress(json.RawMessage(raw)); err != nil || got != want {
			t.Errorf("parseAddress(%s) = %d, %v", raw, got, err)
		}
	}
	if _, err := parseAddress(nil); err == nil {
		t.Error("parsed a missing address")
	}
}

func TestDataDirective(t *testing.T) {
	for in, want := range map[string]string{
		"00fe0000":   ".word\t0x0000fe00",
		"0420":       ".short\t0x2004",
		"0102030405": ".word\t0x04030201; .byte\t0x05",
		"zz":         ".data",
	} {
		if got := dataDirective(in); got != want {
			t.Errorf("dataDirective(%s) = %q, want %q", in, got, want)
		}
	}
	info := &elfInfo{mapping: []mappingSymbol{{address: 0x100}, {address: 0x1f0, data: true}, {address: 0x200}}}
	for addr, want := range map[uint64]bool{0x50: false, 0x100: false, 0x1f0: true, 0x1fc: true, 0x200: false} {
		if got := info.isData(addr); got != want {
			t.Errorf("isData(%#x) = %v", addr, got)
		}
	}
}

// TestSizesRequest: sigo/sizes gives each of the firmware's images its
// report and its sized symbols, by size, with where each is declared.
func TestSizesRequest(t *testing.T) {
	elfPath, source := buildFixture(t)
	s := startFakeSession(t, func(b *Backend) {
		b.ELF = elfPath
		b.Sizes = func() Sizes {
			return Sizes{Combined: map[string]any{"total": 3}, Images: []SizeImage{
				{Name: "cm7", Path: elfPath, Primary: true, Built: true, Report: map[string]any{"total": 1}},
				{Name: "cm4", Path: elfPath, Report: map[string]any{"total": 2}},
				{Name: "gone", Path: filepath.Join(t.TempDir(), "missing.elf")},
			}}
		}
	})
	m := s.await("sigo/sizes", response(s.send("sigo/sizes", nil)))
	if m.Success == nil || !*m.Success {
		t.Fatalf("sigo/sizes: %+v %s", m.Message, m.Body)
	}
	var body struct {
		Combined struct{ Total int }
		Images   []struct {
			Name    string
			Primary bool
			Error   string
			Report  struct{ Total int }
			Symbols []sizedSymbol
		}
	}
	if err := json.Unmarshal(m.Body, &body); err != nil {
		t.Fatal(err)
	}
	if body.Combined.Total != 3 || len(body.Images) != 3 {
		t.Fatalf("got %s", m.Body)
	}
	if body.Images[0].Name != "cm7" || !body.Images[0].Primary || body.Images[1].Report.Total != 2 || body.Images[2].Error == "" {
		t.Errorf("images: %s", m.Body)
	}
	symbols := body.Images[0].Symbols
	if len(symbols) == 0 || len(body.Images[1].Symbols) != len(symbols) {
		t.Fatalf("symbols: %d, %d", len(symbols), len(body.Images[1].Symbols))
	}
	for i := 1; i < len(symbols); i++ {
		if symbols[i].Size > symbols[i-1].Size {
			t.Fatalf("not by size at %d: %+v after %+v", i, symbols[i], symbols[i-1])
		}
	}
	var target *sizedSymbol
	for i := range symbols {
		if symbols[i].Name == "main.target" {
			target = &symbols[i]
		}
	}
	if target == nil || target.Section != ".text" || target.Path != source || target.Line == 0 {
		t.Errorf("main.target: %+v (want %s)", target, source)
	}
}
