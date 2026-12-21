//go:build linux

package mcpserver

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// The debug tools against real sigoc, QEMU and GDB; skipped when any is
// missing (as debugger/dap's QEMU tests are).

const qemuGoMod = `module example.com/mcptest

go 1.27

require pkg.si-go.dev/chip v0.0.0
`

const qemuTarget = `cpu: mps2an500
float: hardfp
opt: "0"
output: firmware.elf
flash:
  programmer: qemu
`

const qemuMain = `package main

import _ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"

var n int

//go:noinline
func tick() {
	n++
	n += 2
}

func main() {
	for {
		tick()
	}
}
`

// qemuServer writes the firmware project and returns an MCP session on a
// server for it.
func qemuServer(t *testing.T) (*mcp.ClientSession, string) {
	t.Helper()
	sigoRoot, err := filepath.Abs("../..")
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
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not on PATH")
	}
	if _, err := exec.LookPath("gdb-multiarch"); err != nil {
		if _, err := exec.LookPath("arm-none-eabi-gdb"); err != nil {
			t.Skip("no GDB for ARM on PATH")
		}
	}
	chipDir := os.Getenv("SIGO_CHIP_DIR")
	if chipDir == "" {
		chipDir = filepath.Join(filepath.Dir(sigoRoot), "chip")
	}
	if _, err := os.Stat(filepath.Join(chipDir, "arm", "cortexm", "platform", "qemu", "mps2an500")); err != nil {
		t.Skipf("chip repo not found at %s", chipDir)
	}
	dir := t.TempDir()
	for name, text := range map[string]string{
		"go.mod":      qemuGoMod + fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", filepath.ToSlash(chipDir)),
		"main.go":     qemuMain,
		"target.yaml": qemuTarget,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") || strings.HasPrefix(kv, "GOWORK=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)
	server, err := New(Options{Sigoc: sigoc, Project: dir, AllowFlash: true, Env: env})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		server.Close()
		if pids := qemuFor(dir); len(pids) > 0 {
			t.Errorf("QEMU still running after the session: %v", pids)
			for _, pid := range pids {
				_ = syscall.Kill(pid, syscall.SIGKILL)
			}
		}
	})
	return connect(t, server.MCP()), dir
}

// qemuFor returns the QEMU processes running firmware from dir.
func qemuFor(dir string) []int {
	var pids []int
	procs, _ := filepath.Glob("/proc/[0-9]*/cmdline")
	for _, p := range procs {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		cmdline := strings.ReplaceAll(string(data), "\x00", " ")
		if strings.Contains(cmdline, "qemu-system") && strings.Contains(cmdline, dir) {
			pid, _ := strconv.Atoi(filepath.Base(filepath.Dir(p)))
			pids = append(pids, pid)
		}
	}
	return pids
}

func TestQEMUDebugTools(t *testing.T) {
	cs, dir := qemuServer(t)

	// n++ in tick, set before the session.
	var bps debugBreakpointsOut
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "main.go", "line": 9}}}, &bps); e != "" {
		t.Fatal(e)
	}
	var start debugStartOut
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540}, &start); e != "" {
		t.Fatal(e)
	}
	t.Logf("started: %+v", start.Session)
	if s := start.Session.State; s != stateRunning && s != stateStopped {
		t.Fatalf("after debug_start: %+v", start)
	}
	call(t, cs, "debug_breakpoints", nil, &bps)
	if len(bps.Breakpoints) != 1 || !bps.Breakpoints[0].Verified {
		t.Fatalf("breakpoint not placed: %+v", bps.Breakpoints)
	}

	var st sessionOut
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 60000}, &st); e != "" {
		t.Fatal(e)
	}
	loc := st.Session.Location
	if st.Session.Reason != "breakpoint" || loc == nil || loc.Line != 9 || !strings.HasSuffix(loc.Function, "tick") || loc.File != filepath.Join(dir, "main.go") {
		t.Fatalf("after continue: %+v %+v", st.Session, loc)
	}
	if e := call(t, cs, "debug_step", nil, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.Reason != "step" || st.Session.Location == nil || st.Session.Location.Line != 10 {
		t.Errorf("after a step: %+v %+v", st.Session, st.Session.Location)
	}

	var state debugStateOut
	if e := call(t, cs, "debug_state", map[string]any{"frames": 5}, &state); e != "" {
		t.Fatal(e)
	}
	if len(state.Stack) < 2 || !strings.HasSuffix(state.Stack[1].Function, "main") {
		t.Errorf("stack %+v", state.Stack)
	}

	// No breakpoints: the loop runs until the timeout pauses it.
	if e := call(t, cs, "debug_breakpoints", map[string]any{"clear_all": true}, &bps); e != "" {
		t.Fatal(e)
	}
	start2 := time.Now()
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 1000}, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.State != stateStopped || st.Session.Reason != "timeout" || st.Session.Location == nil {
		t.Errorf("continue into the loop: %+v", st.Session)
	}
	if took := time.Since(start2); took > 15*time.Second {
		t.Errorf("the timed-out continue took %v", took)
	}

	if e := call(t, cs, "target_reset", nil, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.State != stateStopped || st.Session.Reason != "entry" {
		t.Errorf("after reset: %+v", st.Session)
	}

	if e := call(t, cs, "debug_stop", nil, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.State != stateEnded {
		t.Errorf("after stop: %+v", st.Session)
	}
	deadline := time.Now().Add(10 * time.Second)
	for len(qemuFor(dir)) > 0 && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
	}
	if pids := qemuFor(dir); len(pids) > 0 {
		t.Errorf("QEMU %v still running after debug_stop", pids)
	}
}

// TestQEMUDebugServerExit: QEMU dying mid-session ends it, saying so.
func TestQEMUDebugServerExit(t *testing.T) {
	cs, dir := qemuServer(t)
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540}, nil); e != "" {
		t.Fatal(e)
	}
	pids := qemuFor(dir)
	if len(pids) != 1 {
		t.Fatalf("QEMU processes %v", pids)
	}
	if err := syscall.Kill(pids[0], syscall.SIGKILL); err != nil {
		t.Fatal(err)
	}
	var state debugStateOut
	deadline := time.Now().Add(60 * time.Second)
	for {
		call(t, cs, "debug_state", nil, &state)
		if state.Session.State == stateEnded || time.Now().After(deadline) {
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	if state.Session.State != stateEnded || state.Session.Reason != "the GDB server exited" {
		t.Errorf("after QEMU died: %+v", state.Session)
	}
}
