//go:build linux

package main

// Phase 0 spikes for 'sigoc mcp' (.local/sigoc_mcp_server_plan.md), run
// only with SIGO_MCP_SPIKE=1:
//
//   - an in-process DAP client drives dap.Proxy with dapLaunch, the way
//     'sigoc mcp' would, against QEMU mps2an500;
//   - everything written to file descriptor 1 while building, flashing and
//     debugging is caught, to find output that bypasses os.Stdout (which
//     'sigoc dap' would send into its protocol stream);
//   - readMemory and disassemble through GDB's DAP.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"pkg.si-go.dev/sigo/debugger/dap"
)

const spikeFirmwareMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

//go:noinline
func tally(n int) int {
	return n * 2 // spike breakpoint
}

var sink int

func main() {
	for i := 1; ; i++ {
		sink += tally(i)
	}
}
`

const spikeFirmwareTarget = `cpu: mps2an500
float: hardfp
opt: "0"
output: firmware.elf
flash:
  programmer: qemu
`

// spikeClient is a DAP client on in-process pipes.
type spikeClient struct {
	t       *testing.T
	w       *dap.Writer
	msgs    chan *dap.Message
	seq     int
	held    []*dap.Message
	console strings.Builder
}

func (c *spikeClient) send(command string, args any) int {
	c.seq++
	m := &dap.Message{Seq: c.seq, Type: "request", Command: command}
	if args != nil {
		m.Arguments, _ = json.Marshal(args)
	}
	if err := c.w.Write(m); err != nil {
		c.t.Fatalf("sending %s: %v", command, err)
	}
	return c.seq
}

func (c *spikeClient) await(what string, timeout time.Duration, match func(*dap.Message) bool) *dap.Message {
	c.t.Helper()
	for i, m := range c.held {
		if match(m) {
			c.held = append(c.held[:i], c.held[i+1:]...)
			return m
		}
	}
	deadline := time.After(timeout)
	for {
		select {
		case m, ok := <-c.msgs:
			if !ok {
				c.t.Fatalf("proxy ended waiting for %s; console:\n%s", what, c.console.String())
			}
			if m.Type == "event" && m.Event == "output" {
				var body struct{ Output string }
				_ = json.Unmarshal(m.Body, &body)
				c.console.WriteString(body.Output)
				continue
			}
			if match(m) {
				return m
			}
			c.held = append(c.held, m)
		case <-deadline:
			c.t.Fatalf("timed out waiting for %s; console:\n%s", what, c.console.String())
		}
	}
}

func (c *spikeClient) request(command string, args any, body any) {
	c.t.Helper()
	seq := c.send(command, args)
	r := c.await("response to "+command, 90*time.Second, func(m *dap.Message) bool {
		return m.Type == "response" && m.RequestSeq == seq
	})
	if r.Success == nil || !*r.Success {
		c.t.Fatalf("%s failed: %s", command, r.Message)
	}
	if body != nil {
		if err := json.Unmarshal(r.Body, body); err != nil {
			c.t.Fatalf("%s: %v", command, err)
		}
	}
}

func (c *spikeClient) stopped(timeout time.Duration) (reason string, thread int) {
	c.t.Helper()
	m := c.await("a stop", timeout, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "stopped" })
	var b struct {
		Reason   string `json:"reason"`
		ThreadID int    `json:"threadId"`
	}
	_ = json.Unmarshal(m.Body, &b)
	return b.Reason, b.ThreadID
}

type spikeFrame struct {
	ID                          int    `json:"id"`
	Name                        string `json:"name"`
	Line                        int    `json:"line"`
	InstructionPointerReference string `json:"instructionPointerReference"`
}

func (c *spikeClient) topFrame(thread int) spikeFrame {
	c.t.Helper()
	var body struct {
		StackFrames []spikeFrame `json:"stackFrames"`
	}
	c.request("stackTrace", map[string]any{"threadId": thread, "levels": 1}, &body)
	if len(body.StackFrames) == 0 {
		c.t.Fatal("no stack frames")
	}
	return body.StackFrames[0]
}

// captureFD1 sends everything written to file descriptor 1 into a buffer
// until the returned function restores it and returns what was written.
func captureFD1(t *testing.T) func() []byte {
	t.Helper()
	saved, err := unix.Dup(1)
	if err != nil {
		t.Fatal(err)
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := unix.Dup3(int(w.Fd()), 1, 0); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	done := make(chan struct{})
	go func() { _, _ = io.Copy(&buf, r); close(done) }()
	return func() []byte {
		_ = unix.Dup3(saved, 1, 0)
		_ = unix.Close(saved)
		_ = w.Close()
		<-done
		return buf.Bytes()
	}
}

func TestMCPSpikeInProcessDAP(t *testing.T) {
	if os.Getenv("SIGO_MCP_SPIKE") != "1" {
		t.Skip("set SIGO_MCP_SPIKE=1 to run the sigoc mcp Phase 0 spike")
	}
	for _, tool := range []string{"qemu-system-arm", "gdb-multiarch"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s not on PATH", tool)
		}
	}
	// Logs go to a file: with -v, the test's own output would go through
	// file descriptor 1, which the spike watches.
	logFile, err := os.Create(filepath.Join(os.Getenv("SIGO_MCP_SPIKE_LOG")))
	if err != nil {
		t.Fatalf("set SIGO_MCP_SPIKE_LOG to a log file path: %v", err)
	}
	defer logFile.Close()
	logf := func(format string, args ...any) {
		fmt.Fprintf(logFile, format+"\n", args...)
	}
	sigoRoot, _ := filepath.Abs("../..")
	chipDir := filepath.Join(filepath.Dir(sigoRoot), "chip")
	dir := t.TempDir()
	files := map[string]string{
		"go.mod":      fmt.Sprintf("module example.com/spike\n\ngo 1.27\n\nrequire pkg.si-go.dev/chip v0.0.0\n\nreplace pkg.si-go.dev/chip => %s\n", chipDir),
		"main.go":     spikeFirmwareMain,
		"target.yaml": spikeFirmwareTarget,
	}
	for name, text := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	bpLine := 0
	for i, line := range strings.Split(spikeFirmwareMain, "\n") {
		if strings.Contains(line, "spike breakpoint") {
			bpLine = i + 1
		}
	}
	t.Setenv("SIGOROOT", sigoRoot)
	t.Setenv("GOWORK", "off")
	for _, k := range []string{"CC", "LD"} {
		if v, ok := os.LookupEnv(k); ok {
			_ = os.Unsetenv(k)
			t.Cleanup(func() { _ = os.Setenv(k, v) })
		}
	}
	startDir, _ := os.Getwd()
	t.Cleanup(func() { _ = os.Chdir(startDir) })

	// What 'sigoc mcp' would do: os.Stdout to a console pipe, as runDAP
	// does. File descriptor 1 is caught separately: whatever reaches it
	// bypassed os.Stdout.
	restoreFD1 := captureFD1(t)
	fd1Restored := false
	var fd1 []byte
	defer func() {
		if !fd1Restored {
			fd1 = restoreFD1()
		}
	}()
	savedStdout := os.Stdout
	consoleR, consoleW, _ := os.Pipe()
	os.Stdout = consoleW
	defer func() { os.Stdout = savedStdout }()
	noTUIFlag = true

	toProxyR, toProxyW := io.Pipe()
	fromProxyR, fromProxyW := io.Pipe()
	proxy := dap.NewProxy(toProxyR, fromProxyW, dapLaunch)
	var consoleLines []string
	var consoleMu sync.Mutex
	go func() {
		s := bufio.NewScanner(consoleR)
		s.Buffer(make([]byte, 64*1024), 1024*1024)
		for s.Scan() {
			consoleMu.Lock()
			consoleLines = append(consoleLines, s.Text())
			consoleMu.Unlock()
			proxy.Output("console", s.Text()+"\n")
		}
	}()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	proxyDone := make(chan error, 1)
	go func() { proxyDone <- proxy.Run(ctx) }()

	c := &spikeClient{t: t, w: dap.NewWriter(toProxyW), msgs: make(chan *dap.Message, 256)}
	go func() {
		r := dap.NewReader(fromProxyR)
		for {
			m, err := r.ReadMessage()
			if err != nil {
				close(c.msgs)
				return
			}
			c.msgs <- m
		}
	}()

	step := time.Now()
	lap := func(what string) {
		logf("%-40s %v", what, time.Since(step).Round(time.Millisecond))
		step = time.Now()
	}

	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, nil)
	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}, "cwd": dir})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	lap("launch: build, flash, GDB up")
	if wd, _ := os.Getwd(); wd != startDir {
		logf("FINDING: dapLaunch changed the process working directory to %s", wd)
	}

	var bps struct {
		Breakpoints []struct {
			Verified bool `json:"verified"`
			Line     int  `json:"line"`
		} `json:"breakpoints"`
	}
	c.request("setBreakpoints", map[string]any{
		"source":      map[string]any{"path": filepath.Join(dir, "main.go")},
		"breakpoints": []map[string]any{{"line": bpLine}},
	}, &bps)
	logf("breakpoint at main.go:%d: %+v", bpLine, bps.Breakpoints)
	c.request("configurationDone", nil, nil)
	c.await("launch response", 3*time.Minute, func(m *dap.Message) bool {
		return m.Type == "response" && m.RequestSeq == launch
	})
	lap("configurationDone + launch response")

	reason, thread := c.stopped(2 * time.Minute)
	f := c.topFrame(thread)
	lap("first stop")
	logf("stop: reason=%s thread=%d frame=%s:%d pc=%s", reason, thread, f.Name, f.Line, f.InstructionPointerReference)
	if reason != "breakpoint" || f.Line != bpLine {
		t.Errorf("stopped for %s at line %d, want breakpoint at %d", reason, f.Line, bpLine)
	}
	var ev struct{ Result, Type string }
	c.request("evaluate", map[string]any{"expression": "n", "frameId": f.ID, "context": "watch"}, &ev)
	logf("evaluate n = %s (%s)", ev.Result, ev.Type)

	// readMemory and disassemble through GDB's DAP (spike 4).
	var mem struct {
		Address string `json:"address"`
		Data    string `json:"data"`
	}
	c.request("readMemory", map[string]any{"memoryReference": f.InstructionPointerReference, "count": 16}, &mem)
	logf("readMemory %s: %d base64 chars at %s", f.InstructionPointerReference, len(mem.Data), mem.Address)
	var dis struct {
		Instructions []struct{ Address, Instruction string } `json:"instructions"`
	}
	c.request("disassemble", map[string]any{"memoryReference": f.InstructionPointerReference, "instructionCount": 4}, &dis)
	for _, in := range dis.Instructions {
		logf("disassemble %s  %s", in.Address, in.Instruction)
	}
	lap("evaluate, readMemory, disassemble")

	// Continue to the breakpoint again, then a step over.
	c.request("continue", map[string]any{"threadId": thread}, nil)
	reason, thread = c.stopped(time.Minute)
	f = c.topFrame(thread)
	c.request("evaluate", map[string]any{"expression": "n", "frameId": f.ID, "context": "watch"}, &ev)
	logf("second stop: %s at %s:%d, n = %s", reason, f.Name, f.Line, ev.Result)
	c.request("next", map[string]any{"threadId": thread}, nil)
	reason, thread = c.stopped(time.Minute)
	f = c.topFrame(thread)
	logf("after next: %s at %s:%d", reason, f.Name, f.Line)
	lap("continue, evaluate, next")

	// debug_continue(timeout_ms) with nothing to stop it: pause after the
	// timeout and report where it stopped.
	c.request("setBreakpoints", map[string]any{
		"source":      map[string]any{"path": filepath.Join(dir, "main.go")},
		"breakpoints": []map[string]any{},
	}, nil)
	c.request("continue", map[string]any{"threadId": thread}, nil)
	time.Sleep(time.Second)
	c.request("pause", map[string]any{"threadId": thread}, nil)
	reason, thread = c.stopped(30 * time.Second)
	f = c.topFrame(thread)
	logf("continue + 1s + pause: %s at %s:%d", reason, f.Name, f.Line)
	lap("continue timeout -> pause")

	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
	select {
	case err := <-proxyDone:
		logf("proxy ended: %v", err)
	case <-time.After(10 * time.Second):
		_ = toProxyW.Close()
		logf("proxy still running 10s after disconnect; closed its input")
	}
	lap("disconnect")

	os.Stdout = savedStdout
	_ = consoleW.Close()
	fd1 = restoreFD1()
	fd1Restored = true
	consoleMu.Lock()
	logf("console (os.Stdout) lines: %d", len(consoleLines))
	for _, l := range consoleLines {
		logf("  console: %s", l)
	}
	consoleMu.Unlock()
	if len(fd1) == 0 {
		logf("fd 1: nothing bypassed os.Stdout")
	} else {
		t.Errorf("FINDING: %d bytes reached file descriptor 1, bypassing os.Stdout:\n%s", len(fd1), fd1)
	}
}
