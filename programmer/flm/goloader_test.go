package flm

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"golang.org/x/mod/modfile"
)

// TestBuildGoLoader builds the FANKE FK750M1-VBT6 board's QSPI flash
// loader, a Go package, with bin/sigoc and checks the geometry and entry
// points ParseFile reads from it. It needs a built sigoc and the board
// module, found through the examples' go.work, and skips without them.
func TestBuildGoLoader(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a loader with sigoc")
	}

	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "..", "..")
	sigoc := filepath.Join(root, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skip("bin/sigoc is not built")
	}

	work := filepath.Join(root, "examples", "go.work")
	pkgDir := ""
	if data, err := os.ReadFile(work); err == nil {
		if wf, err := modfile.ParseWork(work, data, nil); err == nil {
			for _, use := range wf.Use {
				dir := filepath.Join(use.Path, "fanke", "fk750m1", "qspiloader")
				if _, err := os.Stat(dir); err == nil {
					pkgDir = dir
					break
				}
			}
		}
	}
	if pkgDir == "" {
		t.Skip("the board module with fanke/fk750m1/qspiloader is not in examples/go.work")
	}

	out := filepath.Join(t.TempDir(), "qspiloader.flm")
	cmd := exec.Command(sigoc, "build", "--no-tui", "--cpu", "stm32h750vb", "--opt", "z", "-o", out, ".")
	cmd.Dir = pkgDir
	// The build picks its own toolchain; a host CC or LD would override it.
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CC=") && !strings.HasPrefix(kv, "LD=") && !strings.HasPrefix(kv, "GOWORK=") {
			cmd.Env = append(cmd.Env, kv)
		}
	}
	cmd.Env = append(cmd.Env, "GOWORK="+work)
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("sigoc build failed: %v\n%s", err, output)
	}

	ldr, err := ParseFile(out)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	if ldr.BaseAddr != 0x9000_0000 || ldr.Size != 8<<20 || ldr.PageSize != 256 || ldr.EmptyValue != 0xFF {
		t.Errorf("unexpected geometry: base %#x size %#x page %d empty %#x",
			ldr.BaseAddr, ldr.Size, ldr.PageSize, ldr.EmptyValue)
	}
	if len(ldr.Sectors) != 1 || ldr.Sectors[0] != (Sector{Size: 4 << 10, Offset: 0}) {
		t.Errorf("unexpected sectors: %+v", ldr.Sectors)
	}
	if ldr.DeviceType != 5 {
		t.Errorf("device type %d, want 5 (external SPI)", ldr.DeviceType)
	}
	if !strings.Contains(ldr.Name, "W25Q64") {
		t.Errorf("unexpected name %q", ldr.Name)
	}
	if ldr.PCEraseAll == nil {
		t.Error("EraseChip entry point missing")
	}

	// Thumb entry points have bit 0 set and lie inside the code.
	code := len(ldr.InstructionsB64) * 3 / 4
	for name, pc := range map[string]uint64{
		"Init":        ldr.PCInit,
		"UnInit":      ldr.PCUnInit,
		"EraseSector": ldr.PCEraseSector,
		"ProgramPage": ldr.PCProgramPage,
	} {
		if pc&1 == 0 || pc >= uint64(code) {
			t.Errorf("%s at %#x is not a Thumb address inside the %d-byte image", name, pc, code)
		}
	}
	if ldr.DataSectionOffset == 0 || ldr.DataSectionOffset >= uint64(code) {
		t.Errorf("PrgData offset %#x is outside the %d-byte image", ldr.DataSectionOffset, code)
	}
}
