package debugger_test

import (
	"context"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
)

const testFirmwareGoMod = `module example.com/gdbqemutest

go 1.27

require pkg.si-go.dev/chip v0.0.0
`

const testFirmwareMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

//go:noinline
func allWorkersParked(count int) {
	println("workers ready:", count)
}

//go:noinline
func parkedWorker(ready chan<- int, hold <-chan struct{}, id int) {
	ready <- id
	<-hold
}

func main() {
	ready := make(chan int, 3)
	hold := make(chan struct{})

	for i := 1; i <= 3; i++ {
		go parkedWorker(ready, hold, i)
	}

	got := 0
	for i := 0; i < 3; i++ {
		got += <-ready
	}

	allWorkersParked(got)
	close(hold)
}
`

func cleanCrossEnv(sigoRoot string) []string {
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") ||
			strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)
	return env
}

func TestQEMUMPS2AN500EndToEndGDB(t *testing.T) {
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}

	sigoc := os.Getenv("SIGOC")
	if sigoc == "" {
		sigoc = filepath.Join(sigoRoot, "bin", "sigoc")
	}
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("skipping QEMU GDB integration test: sigoc binary not built at %s", sigoc)
	}

	qemuBin := os.Getenv("QEMU_SYSTEM_ARM")
	if qemuBin == "" {
		qemuBin = "qemu-system-arm"
	}
	qemuPath, err := exec.LookPath(qemuBin)
	if err != nil {
		t.Skipf("skipping QEMU GDB integration test: %s not found on PATH", qemuBin)
	}

	var gdbPath string
	for _, cand := range []string{"gdb-multiarch", "arm-none-eabi-gdb"} {
		if p, lErr := exec.LookPath(cand); lErr == nil {
			gdbPath = p
			break
		}
	}
	if gdbPath == "" {
		t.Skip("skipping QEMU GDB integration test: neither gdb-multiarch nor arm-none-eabi-gdb found on PATH")
	}

	chipDir := os.Getenv("SIGO_CHIP_DIR")
	if chipDir == "" {
		chipDir = filepath.Join(filepath.Dir(sigoRoot), "chip")
	}
	if _, err := os.Stat(filepath.Join(chipDir, "arm", "cortexm", "platform", "qemu", "mps2an500")); err != nil {
		t.Skipf("skipping QEMU GDB integration test: chip repo not found at %s", chipDir)
	}

	tmp := t.TempDir()
	goMod := testFirmwareGoMod + fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", filepath.ToSlash(chipDir))
	if err := os.WriteFile(filepath.Join(tmp, "go.mod"), []byte(goMod), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "main.go"), []byte(testFirmwareMain), 0o644); err != nil {
		t.Fatal(err)
	}

	elfPath := filepath.Join(tmp, "firmware.elf")
	env := cleanCrossEnv(sigoRoot)

	ctx, cancel := context.WithTimeout(context.Background(), 270*time.Second)
	defer cancel()

	// Build firmware once with DWARF debug info enabled.
	buildCmd := exec.CommandContext(ctx, sigoc,
		"build", "--no-tui",
		"--cpu", "mps2an500",
		"--float", "hardfp",
		"-O", "0",
		"-g",
		"-o", elfPath,
		".",
	)
	buildCmd.Dir = tmp
	buildCmd.Env = env
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("building mps2an500 test firmware failed: %v\n%s", err, string(out))
	}

	runSigocGDBBatch := func(t *testing.T, extraFlags ...string) string {
		t.Helper()
		args := []string{
			"gdb", "--no-tui",
			"-p", "qemu",
			"--gdb", gdbPath,
			"--listen", "127.0.0.1:0",
			"--image", elfPath,
			"--ex", "set pagination off",
			"--ex", "set confirm off",
			"--ex", "break 'example.com/gdbqemutest.allWorkersParked'",
			"--ex", "continue",
			"--ex", "info threads",
			"--ex", "thread 2",
			"--ex", "bt",
			"--ex", "monitor sigo goroutines",
			"--ex", "monitor sigo heap",
			"--ex", "kill",
			"--ex", "quit",
		}
		args = append(args, extraFlags...)
		c := exec.CommandContext(ctx, sigoc, args...)
		c.Dir = tmp
		c.Env = env
		out, err := c.CombinedOutput()
		if err != nil {
			t.Fatalf("sigoc gdb (%v) failed: %v\n--- output ---\n%s", extraFlags, err, string(out))
		}
		return string(out)
	}

	// 1. Auto-spawn mode: `sigoc gdb -p qemu` spawns qemu-system-arm on an
	//    ephemeral port and attaches GDB through the goroutine middleware.
	t.Run("AutoSpawnWithGoroutines", func(t *testing.T) {
		out := runSigocGDBBatch(t)
		for _, want := range []string{
			"Breakpoint 1",
			"allWorkersParked",
			"main.main [Running,",
			"runtime.gcmain",
			"parkedWorker",
			"SiGo Goroutines (5):",
			"SiGo Heap Usage:",
			"Sbrk arena:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("auto-spawn GDB output missing %q:\n%s", want, out)
			}
		}
	})

	// 2. `--remote <host:port>` mode: launch an external qemu-system-arm
	//    directly and attach `sigoc gdb -p qemu --remote ...` without spawning.
	t.Run("RemoteAttachWithGoroutines", func(t *testing.T) {
		remPort, err := forward.AllocEphemeralPort()
		if err != nil {
			t.Fatal(err)
		}
		remAddr := fmt.Sprintf("127.0.0.1:%d", remPort)
		qCmd := exec.CommandContext(ctx, qemuPath,
			"-machine", "mps2-an500",
			"-nographic", "-monitor", "none", "-serial", "none",
			"-semihosting-config", "enable=on,target=native",
			"-S", "-gdb", "tcp:"+remAddr,
			"-kernel", elfPath,
		)
		if err := qCmd.Start(); err != nil {
			t.Fatalf("starting external QEMU: %v", err)
		}
		defer func() {
			if qCmd.Process != nil {
				_ = qCmd.Process.Kill()
				_ = qCmd.Wait()
			}
		}()

		// Wait for external QEMU GDB port to open.
		deadline := time.Now().Add(15 * time.Second)
		for {
			c, dErr := net.DialTimeout("tcp", remAddr, 100*time.Millisecond)
			if dErr == nil {
				_ = c.Close()
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("timed out waiting for external QEMU on %s", remAddr)
			}
			time.Sleep(50 * time.Millisecond)
		}

		out := runSigocGDBBatch(t, "--remote", remAddr)
		for _, want := range []string{
			"Breakpoint 1",
			"allWorkersParked",
			"main.main [Running,",
			"runtime.gcmain",
			"parkedWorker",
			"SiGo Goroutines (5):",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("--remote GDB output missing %q:\n%s", want, out)
			}
		}
	})

	// 3. `--no-goroutines` raw passthrough mode.
	t.Run("NoGoroutinesPassthrough", func(t *testing.T) {
		args := []string{
			"gdb", "--no-tui",
			"-p", "qemu",
			"--no-goroutines",
			"--gdb", gdbPath,
			"--listen", "127.0.0.1:0",
			"--image", elfPath,
			"--ex", "set pagination off",
			"--ex", "set confirm off",
			"--ex", "break 'example.com/gdbqemutest.allWorkersParked'",
			"--ex", "continue",
			"--ex", "info threads",
			"--ex", "kill",
			"--ex", "quit",
		}
		c := exec.CommandContext(ctx, sigoc, args...)
		c.Dir = tmp
		c.Env = env
		outBytes, err := c.CombinedOutput()
		out := string(outBytes)
		if err != nil {
			t.Fatalf("sigoc gdb --no-goroutines failed: %v\n%s", err, out)
		}
		if !strings.Contains(out, "Breakpoint 1") || strings.Contains(out, "main.main [Running,") {
			t.Fatalf("unexpected --no-goroutines output:\n%s", out)
		}
	})
}
