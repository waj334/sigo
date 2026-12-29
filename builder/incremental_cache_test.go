package builder

import (
	"bytes"
	"context"
	"debug/elf"
	"os"
	"path/filepath"
	"testing"
)

func TestPersistentGoRootAndIncrementalCaches(t *testing.T) {
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	chipDir := filepath.Clean(filepath.Join(sigoRoot, "..", "chip"))
	if _, err := os.Stat(filepath.Join(chipDir, "go.mod")); err != nil {
		t.Skipf("sibling chip checkout not found at %s", chipDir)
	}
	if _, err := os.Stat(filepath.Join(sigoRoot, "sysroots")); err != nil {
		t.Skip("sysroots not installed")
	}

	env, err := Environment()
	if err != nil {
		t.Skipf("toolchain environment unavailable: %v", err)
	}

	cacheDir := t.TempDir()
	env["SIGOCACHE"] = cacheDir

	// Phase 1A: EnsurePersistentGoRoot stages once and reuses the same directory.
	gr1, err := EnsurePersistentGoRoot(env)
	if err != nil {
		t.Fatalf("EnsurePersistentGoRoot #1: %v", err)
	}
	gr2, err := EnsurePersistentGoRoot(env)
	if err != nil {
		t.Fatalf("EnsurePersistentGoRoot #2: %v", err)
	}
	if gr1 != gr2 {
		t.Fatalf("expected stable persistent GOROOT path, got %q vs %q", gr1, gr2)
	}

	// Build examples/qemu/mps2an521/smp-pinning at -O z (monolithic LLVM + Phase 1B .goir.bc cache).
	examplesDir := filepath.Join(sigoRoot, "examples")
	exampleDir := filepath.Join(examplesDir, "qemu", "mps2an521", "smp-pinning")
	if _, err := os.Stat(exampleDir); err != nil {
		t.Skipf("example not found: %v", err)
	}

	outZ1 := filepath.Join(t.TempDir(), "smp-z1.elf")
	cloneEnv := func() Env {
		e := make(Env, len(env))
		for k, v := range env {
			e[k] = v
		}
		return e
	}

	if err := BuildPackages(context.Background(), BuildOptions{
		Packages:     map[string]string{examplesDir: "./qemu/mps2an521/smp-pinning"},
		Output:       outZ1,
		Environment:  cloneEnv(),
		Cpu:          "mps2an521",
		Float:        "hardfp",
		Optimization: "z",
		StackSize:    4096,
		Quiet:        true,
	}); err != nil {
		t.Fatalf("-Oz cold cached build failed: %v", err)
	}

	// Verify Phase 1B populated .goir.bc files and -Oz did NOT create partitioned LLVM .o files.
	bcMatches, _ := filepath.Glob(filepath.Join(cacheDir, "goir-pkg-v1", "*", "*.goir.bc"))
	if len(bcMatches) == 0 {
		t.Fatalf("expected cached .goir.bc files under %s/goir-pkg-v1", cacheDir)
	}
	partMatchesZ, _ := filepath.Glob(filepath.Join(cacheDir, "llvm-part-v1", "*.o"))
	if len(partMatchesZ) != 0 {
		t.Fatalf("expected -Oz build NOT to create partitioned llvm-part-v1/*.o, found %d", len(partMatchesZ))
	}

	// Warm -Oz build must succeed and match ELF size.
	outZ2 := filepath.Join(t.TempDir(), "smp-z2.elf")
	if err := BuildPackages(context.Background(), BuildOptions{
		Packages:     map[string]string{examplesDir: "./qemu/mps2an521/smp-pinning"},
		Output:       outZ2,
		Environment:  cloneEnv(),
		Cpu:          "mps2an521",
		Float:        "hardfp",
		Optimization: "z",
		StackSize:    4096,
		Quiet:        true,
	}); err != nil {
		t.Fatalf("-Oz warm cached build failed: %v", err)
	}

	f1, err := elf.Open(outZ1)
	if err != nil {
		t.Fatal(err)
	}
	defer f1.Close()
	f2, err := elf.Open(outZ2)
	if err != nil {
		t.Fatal(err)
	}
	defer f2.Close()

	compared := 0
	for _, s1 := range f1.Sections {
		if s1.Flags&elf.SHF_ALLOC == 0 || s1.Type != elf.SHT_PROGBITS {
			continue
		}
		s2 := f2.Section(s1.Name)
		if s2 == nil {
			t.Fatalf("section %s missing in warm -Oz ELF", s1.Name)
		}
		d1, err := s1.Data()
		if err != nil {
			t.Fatal(err)
		}
		d2, err := s2.Data()
		if err != nil {
			t.Fatal(err)
		}
		if s1.Addr != s2.Addr || !bytes.Equal(d1, d2) {
			t.Fatalf("cold vs warm -Oz section %s mismatch (%d bytes @ %#x vs %d bytes @ %#x)",
				s1.Name, len(d1), s1.Addr, len(d2), s2.Addr)
		}
		compared++
	}
	if compared == 0 {
		t.Fatal("expected at least one SHF_ALLOC SHT_PROGBITS section")
	}

	// Phase 1C: -O0 build MUST populate llvm-part-v1/*.o partitions and succeed on warm reuse.
	outO0Cold := filepath.Join(t.TempDir(), "smp-o0-cold.elf")
	if err := BuildPackages(context.Background(), BuildOptions{
		Packages:     map[string]string{examplesDir: "./qemu/mps2an521/smp-pinning"},
		Output:       outO0Cold,
		Environment:  cloneEnv(),
		Cpu:          "mps2an521",
		Float:        "hardfp",
		Optimization: "0",
		StackSize:    4096,
		Quiet:        true,
	}); err != nil {
		t.Fatalf("-O0 cold partitioned build failed: %v", err)
	}
	partMatchesO0, _ := filepath.Glob(filepath.Join(cacheDir, "llvm-part-v1", "*.o"))
	if len(partMatchesO0) == 0 {
		t.Fatalf("expected -O0 build to populate llvm-part-v1/*.o")
	}

	outO0Warm := filepath.Join(t.TempDir(), "smp-o0-warm.elf")
	if err := BuildPackages(context.Background(), BuildOptions{
		Packages:     map[string]string{examplesDir: "./qemu/mps2an521/smp-pinning"},
		Output:       outO0Warm,
		Environment:  cloneEnv(),
		Cpu:          "mps2an521",
		Float:        "hardfp",
		Optimization: "0",
		StackSize:    4096,
		Quiet:        true,
	}); err != nil {
		t.Fatalf("-O0 warm partitioned build failed: %v", err)
	}
}
