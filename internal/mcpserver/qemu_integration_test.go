//go:build linux

package mcpserver

import (
	"encoding/json"
	"errors"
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
func qemuServer(t *testing.T, mainSrc string) (*mcp.ClientSession, string) {
	t.Helper()
	sigoc, dir, env := qemuProject(t, mainSrc)
	server, err := New(Options{Sigoc: sigoc, Project: dir, AllowFlash: true, AllowWrites: true, Env: env})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		server.Close()
		killQEMUFor(t, dir)
	})
	return connect(t, server.MCP()), dir
}

// killQEMUFor fails the test if QEMU still runs firmware from dir, and
// stops it.
func killQEMUFor(t *testing.T, dir string) {
	if pids := qemuFor(dir); len(pids) > 0 {
		t.Errorf("QEMU still running after the session: %v", pids)
		for _, pid := range pids {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
	}
}

// qemuProject writes the firmware project, skipping the test when sigoc,
// QEMU, GDB or the chip repo is missing; it returns sigoc, the project
// and the environment to run sigoc in.
func qemuProject(t *testing.T, mainSrc string) (sigoc, dir string, env []string) {
	t.Helper()
	sigoRoot, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc = os.Getenv("SIGOC")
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
	dir = t.TempDir()
	for name, text := range map[string]string{
		"go.mod":      qemuGoMod + fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", filepath.ToSlash(chipDir)),
		"main.go":     mainSrc,
		"target.yaml": qemuTarget,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	env = slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") || strings.HasPrefix(kv, "GOWORK=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)
	return sigoc, dir, env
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
		// sigoc dap gives QEMU a copy of the image, outside dir: QEMU runs
		// in the project, though.
		cwd, _ := os.Readlink(filepath.Join(filepath.Dir(p), "cwd"))
		inDir := strings.Contains(cmdline, dir) || cwd == dir || strings.HasPrefix(cwd, dir+string(filepath.Separator))
		if strings.Contains(cmdline, "qemu-system") && inDir {
			pid, _ := strconv.Atoi(filepath.Base(filepath.Dir(p)))
			pids = append(pids, pid)
		}
	}
	return pids
}

func TestQEMUDebugTools(t *testing.T) {
	cs, dir := qemuServer(t, qemuMain)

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
	inspectAtTick(t, cs)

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
	cs, dir := qemuServer(t, qemuMain)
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

// inspectAtTick runs the inspection tools at the breakpoint in tick.
func inspectAtTick(t *testing.T, cs *mcp.ClientSession) {
	t.Helper()
	var ev debugEvaluateOut
	if e := call(t, cs, "debug_evaluate", map[string]any{"expression": "main.n"}, &ev); e != "" {
		t.Error(e)
	} else if _, err := strconv.Atoi(ev.Value.Value); err != nil || ev.Value.Type != "int" {
		t.Errorf("main.n = %+v", ev.Value)
	}
	var vars VariablesResult
	if e := call(t, cs, "debug_variables", map[string]any{"frame": 1}, &vars); e != "" {
		t.Error(e)
	} else if len(vars.Scopes) == 0 {
		t.Errorf("main's variables %+v", vars)
	}
	var g debugGoroutinesOut
	if e := call(t, cs, "debug_goroutines", map[string]any{"frames": 3}, &g); e != "" {
		t.Error(e)
	} else if len(g.Goroutines) == 0 || g.Goroutines[0].Function == "" {
		t.Errorf("goroutines %+v", g)
	}
	t.Logf("goroutines: %+v", g.Goroutines)
	var h map[string]any
	if e := call(t, cs, "heap_stats", nil, &h); e != "" || h["total"] == nil {
		t.Errorf("heap %v %s", h, e)
	}
	var pr peripheralsReadOut
	if e := call(t, cs, "peripherals_read", map[string]any{"peripheral": "SCB", "registers": []string{"CPUID"}}, &pr); e != "" {
		t.Error(e)
	} else if len(pr.Registers) != 1 || !strings.HasPrefix(pr.Registers[0].Value, "0x41") {
		t.Errorf("SCB.CPUID %+v: want ARM's implementer code 0x41", pr.Registers)
	}
	var mem debugMemoryOut
	if e := call(t, cs, "debug_memory", map[string]any{"symbol": "main.n"}, &mem); e != "" {
		t.Error(e)
	} else if mem.Length != 4 || len(mem.Rows) != 1 {
		t.Errorf("memory of main.n %+v", mem)
	}
	if e := call(t, cs, "debug_fault", nil, nil); !strings.Contains(e, "isn't stopped at an exception") {
		t.Errorf("debug_fault at a breakpoint: %q", e)
	}
}

const qemuBusFaultMain = `package main

import (
	"unsafe"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

//go:noinline
func poke(addr uintptr) {
	*(*uint32)(unsafe.Pointer(addr)) = 1
}

func main() {
	poke(0xf0000000)
}
`

// TestQEMUDebugFault: a hard fault stops the session as an exception that
// debug_state and debug_fault explain.
func TestQEMUDebugFault(t *testing.T) {
	cs, dir := qemuServer(t, qemuBusFaultMain)
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540, "stop_on_entry": true}, nil); e != "" {
		t.Fatal(e)
	}
	var st sessionOut
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 60000}, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.Reason != "exception" {
		t.Fatalf("after continue: %+v", st.Session)
	}
	var state debugStateOut
	if e := call(t, cs, "debug_state", nil, &state); e != "" {
		t.Fatal(e)
	}
	if state.Fault == nil || state.Fault.Summary != "precise data bus error at 0xf0000000" || state.Fault.Registers != nil {
		t.Errorf("debug_state's fault %+v", state.Fault)
	}
	var f debugFaultOut
	if e := call(t, cs, "debug_fault", nil, &f); e != "" {
		t.Fatal(e)
	}
	if l := f.Fault.Location; l == nil || !strings.HasSuffix(l.Function, "poke") || l.File != filepath.Join(dir, "main.go") || l.Line != 11 {
		t.Errorf("fault location %+v", f.Fault.Location)
	}
	if f.Fault.Registers["BFAR"] != "0xf0000000" {
		t.Errorf("registers %v", f.Fault.Registers)
	}
	raw, _ := json.Marshal(f)
	t.Logf("debug_fault: %d bytes", len(raw))
	call(t, cs, "debug_stop", nil, nil)
}

// TestQEMUWritesAndFlash: the write tools change the stopped program, and
// flash with the session open rebuilds and restarts it with the same
// breakpoints.
func TestQEMUWritesAndFlash(t *testing.T) {
	cs, dir := qemuServer(t, qemuMain)
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "main.go", "line": 9}}}, nil); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540}, nil); e != "" {
		t.Fatal(e)
	}
	var st sessionOut
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 60000}, &st); e != "" || st.Session.Reason != "breakpoint" {
		t.Fatalf("continue: %+v %s", st.Session, e)
	}
	evalN := func() string {
		t.Helper()
		var ev debugEvaluateOut
		if e := call(t, cs, "debug_evaluate", map[string]any{"expression": "main.n"}, &ev); e != "" {
			t.Fatal(e)
		}
		return ev.Value.Value
	}
	var set debugSetVariableOut
	if e := call(t, cs, "debug_set_variable", map[string]any{"expression": "main.n", "value": "100"}, &set); e != "" {
		t.Fatal(e)
	}
	if set.Value != "100" || evalN() != "100" {
		t.Errorf("set main.n: %+v, now %s", set, evalN())
	}
	var mw debugMemoryWriteOut
	if e := call(t, cs, "debug_memory_write", map[string]any{"symbol": "main.n", "hex": "07000000"}, &mw); e != "" {
		t.Fatal(e)
	}
	if evalN() != "7" {
		t.Errorf("after writing main.n's memory (%+v): %s", mw, evalN())
	}
	if e := call(t, cs, "debug_memory_write", map[string]any{"address": "0x0", "hex": "00"}, nil); !strings.Contains(e, "only RAM") {
		t.Errorf("writing flash: %q", e)
	}
	var pw peripheralsWriteOut
	if e := call(t, cs, "peripherals_write", map[string]any{"peripheral": "SCB", "register": "SHPR3", "fields": map[string]any{"PRI_14": 0xc0}}, &pw); e != "" {
		t.Fatal(e)
	}
	if pw.Register == nil || !slices.Contains(pw.Register.Fields, "PRI_14[23:16]=0xc0") {
		t.Errorf("SHPR3 after writing PRI_14: %+v", pw)
	}

	// Rebuild with a change and flash: the session starts again.
	changed := strings.Replace(qemuMain, "n += 2", "n += 5", 1)
	if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(changed), 0o644); err != nil {
		t.Fatal(err)
	}
	var fl flashOut
	if e := call(t, cs, "flash", map[string]any{"timeout_seconds": 540}, &fl); e != "" {
		t.Fatal(e)
	}
	if !fl.OK || fl.Session == nil || fl.Session.ID != 1 || fl.Session.Restarts != 1 || fl.SessionError != "" || fl.Session.Warning != "" {
		t.Fatalf("flash in the session: %+v", fl)
	}
	st = sessionOut{}
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 60000}, &st); e != "" || st.Session.Reason != "breakpoint" {
		t.Fatalf("continue after flash: %+v %s", st.Session, e)
	}
	if e := call(t, cs, "debug_step", nil, nil); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_step", nil, nil); e != "" {
		t.Fatal(e)
	}
	if n := evalN(); n != "6" {
		t.Errorf("main.n after one tick of the new firmware: %s, want 6", n)
	}
	var logs logsReadOut
	// The restarted session built the new firmware: no separate build.
	if e := call(t, cs, "logs_read", map[string]any{"source": "sigoc"}, &logs); e != "" || slices.ContainsFunc(logs.Lines, func(l string) bool { return strings.HasPrefix(l, "$ sigoc build") }) {
		t.Errorf("sigoc log %+v %s", logs, e)
	}
	logs = logsReadOut{}
	if e := call(t, cs, "logs_read", map[string]any{"cursor": 0, "max_lines": 1000}, &logs); e != "" || !slices.ContainsFunc(logs.Lines, func(l string) bool { return strings.HasPrefix(l, "Debugging firmware") }) {
		t.Errorf("console log %+v %s", logs.Lines, e)
	}
	call(t, cs, "debug_stop", nil, nil)
}

// procsIn returns the processes whose command name contains name and
// whose working directory is dir.
func procsIn(dir, name string) []int {
	var pids []int
	comms, _ := filepath.Glob("/proc/[0-9]*/comm")
	for _, c := range comms {
		comm, err := os.ReadFile(c)
		if err != nil || !strings.Contains(string(comm), name) {
			continue
		}
		pdir := filepath.Dir(c)
		if cwd, err := os.Readlink(filepath.Join(pdir, "cwd")); err == nil && cwd == dir {
			pid, _ := strconv.Atoi(filepath.Base(pdir))
			pids = append(pids, pid)
		}
	}
	return pids
}

// timedCall calls a tool and fails the test if it takes longer than max.
func timedCall(t *testing.T, cs *mcp.ClientSession, name string, args map[string]any, out any, max time.Duration) string {
	t.Helper()
	start := time.Now()
	e := call(t, cs, name, args, out)
	if d := time.Since(start); d > max {
		t.Errorf("%s took %v (limit %v)", name, d.Round(time.Millisecond), max)
	}
	return e
}

// TestQEMUGDBCrash: GDB dying mid-session ends the session promptly, every
// tool still answers, and a new session can start.
func TestQEMUGDBCrash(t *testing.T) {
	cs, dir := qemuServer(t, qemuMain)
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540, "stop_on_entry": true}, nil); e != "" {
		t.Fatal(e)
	}
	real, _ := filepath.EvalSymlinks(dir)
	gdbs := procsIn(real, "gdb")
	if len(gdbs) != 1 {
		t.Fatalf("GDB processes in %s: %v", real, gdbs)
	}
	if err := syscall.Kill(gdbs[0], syscall.SIGKILL); err != nil {
		t.Fatal(err)
	}
	limit := 15 * time.Second
	timedCall(t, cs, "debug_evaluate", map[string]any{"expression": "main.n"}, nil, limit)
	timedCall(t, cs, "debug_goroutines", nil, nil, limit)
	timedCall(t, cs, "debug_continue", map[string]any{"timeout_ms": 2000}, nil, limit)
	var state debugStateOut
	deadline := time.Now().Add(30 * time.Second)
	for {
		timedCall(t, cs, "debug_state", nil, &state, limit)
		if state.Session.State == stateEnded || time.Now().After(deadline) {
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Logf("after GDB died: %+v", state.Session)
	if state.Session.State != stateEnded || state.Session.Reason != "GDB exited" {
		t.Fatalf("after GDB died: %+v", state.Session)
	}
	if pids := qemuFor(dir); len(pids) > 0 {
		t.Errorf("QEMU left running after the session ended: %v", pids)
	}
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540, "stop_on_entry": true}, nil); e != "" {
		t.Fatalf("starting again: %s", e)
	}
	call(t, cs, "debug_stop", nil, nil)
}

// TestQEMUHungServer: a GDB server that stops answering (a wedged probe;
// here QEMU stopped with SIGSTOP) doesn't hang the tools: pause gives up,
// and debug_stop ends the session and its processes.
func TestQEMUHungServer(t *testing.T) {
	cs, dir := qemuServer(t, qemuMain)
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540}, nil); e != "" {
		t.Fatal(e)
	}
	pids := qemuFor(dir)
	if len(pids) != 1 {
		t.Fatalf("QEMU processes %v", pids)
	}
	if err := syscall.Kill(pids[0], syscall.SIGSTOP); err != nil {
		t.Fatal(err)
	}
	defer syscall.Kill(pids[0], syscall.SIGCONT)
	var st sessionOut
	e := timedCall(t, cs, "debug_pause", nil, &st, 30*time.Second)
	t.Logf("pause of a hung target: %q %+v", e, st.Session)
	if e == "" && !st.Session.Unresponsive {
		t.Errorf("pause of a hung target reported %+v", st.Session)
	}
	timedCall(t, cs, "debug_state", nil, nil, 15*time.Second)
	timedCall(t, cs, "debug_stop", nil, &st, 30*time.Second)
	deadline := time.Now().Add(15 * time.Second)
	for len(qemuFor(dir)) > 0 && time.Now().Before(deadline) {
		time.Sleep(200 * time.Millisecond)
	}
	if left := qemuFor(dir); len(left) > 0 {
		t.Errorf("QEMU still running after debug_stop: %v", left)
	}
}

// TestQEMUDaemon: the IDE (sigoc dap --connect) and an agent (sigoc mcp
// --connect) share one QEMU session through a daemon the IDE's bridge
// started; killing the daemon leaves no QEMU, GDB or adapter behind.
func TestQEMUDaemon(t *testing.T) {
	sigoc, dir, env := qemuProject(t, qemuMain)
	stateDir, err := os.MkdirTemp("", "sd")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(stateDir) })
	env = append(env, "SIGO_DAEMON_DIR="+stateDir)
	t.Cleanup(func() {
		_, _ = StopDaemon(dir, stateDir)
		killQEMUFor(t, dir)
	})

	// The IDE's debug adapter: a bridge to the daemon it starts.
	ideCmd := exec.Command(sigoc, "dap", "--connect", "--project", dir)
	ideCmd.Dir, ideCmd.Env = dir, env
	ideIn, _ := ideCmd.StdinPipe()
	ideOut, _ := ideCmd.StdoutPipe()
	ideCmd.Stderr = os.Stderr
	if err := ideCmd.Start(); err != nil {
		t.Fatal(err)
	}
	ideExited := make(chan struct{})
	go func() { _ = ideCmd.Wait(); close(ideExited) }()
	t.Cleanup(func() { ideIn.Close(); _ = ideCmd.Process.Kill() })
	ide := newIDEConn(t, ideOut, ideIn)

	if r := ide.request("initialize", map[string]any{"adapterID": "sigo"}, nil); !ok(r) {
		t.Fatalf("initialize: %s", r.Message)
	}
	src := filepath.Join(dir, "main.go")
	launch := ide.send("launch", map[string]any{"args": []string{}, "cwd": dir, "stopOnEntry": true})
	ide.wait = 5 * time.Minute // building
	ide.waitEvent("initialized", 0, nil)
	ide.wait = 20 * time.Second
	ide.request("setBreakpoints", map[string]any{"source": map[string]any{"path": src}, "breakpoints": []map[string]any{{"line": 9}}}, nil)
	ide.request("configurationDone", nil, nil)
	select {
	case r := <-launch:
		if !ok(r) {
			t.Fatalf("launch: %s", r.Message)
		}
	case <-time.After(5 * time.Minute):
		t.Fatal("launch didn't answer")
	}
	ide.waitEvent("stopped", 0, func(b map[string]any) bool { return b["reason"] == "entry" })

	// The agent joins through its own bridge.
	agentCmd := exec.Command(sigoc, "mcp", "--connect", "--project", dir)
	agentCmd.Dir, agentCmd.Env = dir, env
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	agent, err := client.Connect(t.Context(), &mcp.CommandTransport{Command: agentCmd}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var start debugStartOut
	if e := call(t, agent, "debug_start", nil, &start); e != "" || !start.Joined {
		t.Fatalf("debug_start: %q %+v", e, start)
	}
	mark := ide.eventCount()
	var cont sessionOut
	if e := timedCall(t, agent, "debug_continue", map[string]any{"timeout_ms": 20000}, &cont, 25*time.Second); e != "" || cont.Session.Location == nil || cont.Session.Location.Line != 9 {
		t.Fatalf("agent continue: %q %+v", e, cont.Session)
	}
	stop, _ := ide.waitEvent("stopped", mark, func(b map[string]any) bool { return b["reason"] == "breakpoint" })
	// The IDE reads the stop the agent caused, through the shared adapter.
	var stack struct {
		StackFrames []struct {
			Name string `json:"name"`
			Line int    `json:"line"`
		} `json:"stackFrames"`
	}
	if r := ide.request("stackTrace", map[string]any{"threadId": stop["threadId"], "levels": 5}, &stack); !ok(r) || len(stack.StackFrames) == 0 || stack.StackFrames[0].Line != 9 {
		t.Errorf("IDE stack at the agent's stop: %s %+v", r.Message, stack.StackFrames)
	}

	// The user steps: the agent is refused until they continue.
	if r := ide.request("next", map[string]any{"threadId": stop["threadId"]}, nil); !ok(r) {
		t.Fatalf("next: %s", r.Message)
	}
	if e := call(t, agent, "debug_continue", map[string]any{"timeout_ms": 1000}, nil); !strings.Contains(e, "ide-has-control") {
		t.Errorf("agent continue while the user steps: %q", e)
	}

	// Kill the daemon: its session's QEMU, GDB and adapter go with it.
	d, err := FindDaemon(dir, stateDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(qemuFor(dir)) == 0 {
		t.Fatal("no QEMU while debugging")
	}
	if err := syscall.Kill(d.PID, syscall.SIGKILL); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) && (len(qemuFor(dir)) > 0 || len(procsIn(dir, "gdb")) > 0 || len(procsIn(dir, "sigoc")) > 0) {
		time.Sleep(200 * time.Millisecond)
	}
	if q, g, s := qemuFor(dir), procsIn(dir, "gdb"), procsIn(dir, "sigoc"); len(q)+len(g)+len(s) > 0 {
		t.Errorf("left after the daemon died: qemu %v gdb %v sigoc %v", q, g, s)
	}
	select {
	case <-ideExited:
	case <-time.After(10 * time.Second):
		t.Error("the IDE's bridge outlived the daemon")
	}
	if _, err := FindDaemon(dir, stateDir); !errors.Is(err, ErrNoDaemon) {
		t.Errorf("after the daemon died: %v", err)
	}
}

// Two QEMU sessions at once (two boards): each its own firmware, built to
// the same output path (the module root's firmware.elf: each session
// debugs its own copy), one
// stopped by a breakpoint scoped to it with the other halted alongside,
// each inspected by its session id, and their console lines told apart.
func TestQEMUTwoSessions(t *testing.T) {
	cs, dir := qemuServer(t, qemuMain)
	other := strings.ReplaceAll(qemuMain, "var n int", "var m int")
	other = strings.ReplaceAll(other, "n++\n\tn += 2", "m++\n\tm += 2")
	if err := os.MkdirAll(filepath.Join(dir, "b"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, text := range map[string]string{"main.go": other, "target.yaml": qemuTarget} {
		if err := os.WriteFile(filepath.Join(dir, "b", name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var one, two debugStartOut
	if e := call(t, cs, "debug_start", map[string]any{"timeout_seconds": 540}, &one); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_start", map[string]any{"dir": "b", "new_session": true, "timeout_seconds": 540}, &two); e != "" {
		t.Fatal(e)
	}
	if one.Session.ID != 1 || two.Session.ID != 2 || two.Joined || two.Session.State != stateRunning {
		t.Fatalf("sessions %+v and %+v", one.Session, two.Session)
	}
	if pids := qemuFor(dir); len(pids) != 2 {
		t.Errorf("QEMU instances %v, want 2", pids)
	}

	var bps debugBreakpointsOut
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "b/main.go", "line": 9, "session": 2}}}, &bps); e != "" {
		t.Fatal(e)
	}
	if len(bps.Breakpoints) != 1 || !bps.Breakpoints[0].Verified {
		t.Fatalf("breakpoint %+v", bps.Breakpoints)
	}
	var run runOut
	if e := call(t, cs, "debug_continue", map[string]any{"all": true, "halt_others_on_stop": true, "timeout_ms": 20000}, &run); e != "" {
		t.Fatal(e)
	}
	if run.Session.ID != 2 || run.Session.Reason != "breakpoint" || len(run.Sessions) != 2 || run.Sessions[0].State != stateStopped || run.Sessions[0].Reason != "halted" {
		t.Fatalf("continue all: %+v", run)
	}
	var ev debugEvaluateOut
	if e := call(t, cs, "debug_evaluate", map[string]any{"session": 2, "expression": "main.m"}, &ev); e != "" || ev.Value.Type != "int" {
		t.Errorf("main.m in session 2: %q %+v", e, ev.Value)
	}
	if e := call(t, cs, "debug_evaluate", map[string]any{"session": 1, "expression": "main.n"}, &ev); e != "" || ev.Value.Type != "int" {
		t.Errorf("main.n in session 1: %q %+v", e, ev.Value)
	}
	if e := call(t, cs, "debug_evaluate", map[string]any{"expression": "main.n"}, nil); !strings.Contains(e, "several debug sessions") {
		t.Errorf("evaluate without a session: %q", e)
	}

	var logs logsReadOut
	if e := call(t, cs, "logs_read", map[string]any{"max_lines": 1000}, &logs); e != "" || len(logs.Sessions) != len(logs.Lines) || !slices.Contains(logs.Sessions, 1) || !slices.Contains(logs.Sessions, 2) {
		t.Errorf("console: %q %+v", e, logs.LogRead)
	}
	var logs2 logsReadOut
	if e := call(t, cs, "logs_read", map[string]any{"session": 2, "max_lines": 1000}, &logs2); e != "" || len(logs2.Lines) == 0 || logs2.Sessions != nil {
		t.Errorf("session 2's console: %q %+v", e, logs2.LogRead)
	}

	var pause runOut
	if e := call(t, cs, "debug_continue", map[string]any{"sessions": []int{1}, "timeout_ms": 300}, &pause); e != "" || pause.Session.Reason != "timeout" {
		t.Errorf("continue session 1 alone: %q %+v", e, pause)
	}
	for _, id := range []int{2, 1} {
		var stop sessionOut
		if e := call(t, cs, "debug_stop", map[string]any{"session": id}, &stop); e != "" || stop.Session.State != stateEnded {
			t.Errorf("stop %d: %q %+v", id, e, stop)
		}
	}
	deadline := time.Now().Add(10 * time.Second)
	for len(qemuFor(dir)) > 0 && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
	}
	if pids := qemuFor(dir); len(pids) > 0 {
		t.Errorf("QEMU %v still running after debug_stop", pids)
	}
}
