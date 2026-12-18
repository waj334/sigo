package builder

import (
	"bytes"
	"debug/elf"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const reproGoMod = `module example.com/repro

go 1.27

require pkg.si-go.dev/chip v0.0.0
`

// reproMain uses what used to be named or ordered differently from build to
// build: go and defer wrappers, closures capturing several variables, generic
// instances and a function-local type.
const reproMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

type number interface{ ~int | ~uint8 | ~uint32 | ~float32 }

func sum[T number](values ...T) (total T) {
	for _, v := range values {
		total += v
	}
	return
}

func pair[A, B any](a A, b B) func() (A, B) {
	return func() (A, B) { return a, b }
}

var sink = make(chan int, 16)

func work(id int, scale uint8, done chan<- bool) {
	defer func() { done <- true }()
	type local struct{ id, scale int }
	l := local{id, int(scale)}
	a, b, c := l.id, l.scale, id*int(scale)
	f := func() int { return a + b*c }
	sink <- f() + int(sum[uint8](scale, 1)) + int(sum[float32](1.5, 2.5))
}

func main() {
	done := make(chan bool)
	for i := 0; i < 4; i++ {
		go work(i, uint8(i+1), done)
	}
	p := pair("x", 3)
	s, n := p()
	_ = sum[int](len(s), n)
	_ = sum[uint32](1, 2)
	for i := 0; i < 4; i++ {
		<-done
	}
}
`

const reproTarget = `cpu: mps2an500
float: hardfp
output: firmware.elf
flash:
  programmer: qemu
`

// TestReproducibleBuild builds the same firmware twice and checks the loaded
// image is the same. A debug session that rebuilds the program to get its
// symbols relies on this to match the chip.
func TestReproducibleBuild(t *testing.T) {
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := os.Getenv("SIGOC")
	if sigoc == "" {
		sigoc = filepath.Join(sigoRoot, "bin", "sigoc")
	}
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("sigoc not built at %s", sigoc)
	}
	chipDir := os.Getenv("SIGO_CHIP_DIR")
	if chipDir == "" {
		chipDir = filepath.Join(filepath.Dir(sigoRoot), "chip")
	}
	if _, err := os.Stat(filepath.Join(chipDir, "arm", "cortexm", "platform", "qemu", "mps2an500")); err != nil {
		t.Skipf("chip repo not found at %s", chipDir)
	}

	dir := t.TempDir()
	files := map[string]string{
		"go.mod":      reproGoMod + fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", filepath.ToSlash(chipDir)),
		"main.go":     reproMain,
		"target.yaml": reproTarget,
	}
	for name, text := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "GOROOT=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)

	build := func(out string) *elf.File {
		t.Helper()
		cmd := exec.Command(sigoc, "build", "--no-tui", "target.yaml", "-o", out)
		cmd.Dir = dir
		cmd.Env = env
		if output, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("sigoc build: %v\n%s", err, output)
		}
		f, err := elf.Open(filepath.Join(dir, out))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = f.Close() })
		return f
	}
	first, second := build("first.elf"), build("second.elf")

	compared := 0
	for _, s := range first.Sections {
		if s.Flags&elf.SHF_ALLOC == 0 || s.Type != elf.SHT_PROGBITS {
			continue
		}
		other := second.Section(s.Name)
		if other == nil {
			t.Errorf("section %s is missing from the second build", s.Name)
			continue
		}
		a, errA := s.Data()
		b, errB := other.Data()
		if errA != nil || errB != nil {
			t.Fatalf("reading %s: %v %v", s.Name, errA, errB)
		}
		if s.Addr != other.Addr || !bytes.Equal(a, b) {
			t.Errorf("section %s differs between builds (%d and %d bytes at %#x and %#x)",
				s.Name, len(a), len(b), s.Addr, other.Addr)
		}
		compared++
	}
	if compared == 0 {
		t.Fatal("no loaded sections compared")
	}

	symbols := func(f *elf.File) []string {
		syms, err := f.Symbols()
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, s := range syms {
			names = append(names, fmt.Sprintf("%s %#x", s.Name, s.Value))
		}
		slices.Sort(names)
		return names
	}
	if a, b := symbols(first), symbols(second); !slices.Equal(a, b) {
		for _, name := range a {
			if !slices.Contains(b, name) {
				t.Errorf("symbol %s is only in the first build", name)
			}
		}
	}
}
