//go:build unix

package dap_test

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

const dapFirmwareGoMod = `module example.com/daptest

go 1.27

require pkg.si-go.dev/chip v0.0.0
`

const dapFirmwareMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

//go:noinline
func workersDone(count int) {
	println("workers done:", count)
}

//go:noinline
func worker(ready chan<- int, hold <-chan struct{}, done chan<- bool, id int) {
	ready <- id
	<-hold
	done <- true
}

//go:noinline
func tally(n int) int {
	return n * 2
}

func main() {
	ready := make(chan int, 3)
	hold := make(chan struct{})
	done := make(chan bool, 3)

	for i := 1; i <= 3; i++ {
		go worker(ready, hold, done, i)
	}

	got := 0
	for i := 0; i < 3; i++ {
		got += <-ready
	}
	close(hold)
	for i := 0; i < 3; i++ {
		<-done
	}
	for i := 1; i <= 5; i++ {
		got += tally(i) - 2*i
	}

	workersDone(got)
	panic("done")
}
`

const dapFirmwareTarget = `cpu: mps2an500
float: hardfp
opt: "0"
output: firmware.elf
flash:
  programmer: qemu
`

// dapClient drives 'sigoc dap' in a test.
type dapClient struct {
	t      *testing.T
	cmd    *exec.Cmd
	in     io.WriteCloser
	w      *dap.Writer
	msgs   chan *dap.Message
	seq    int
	output strings.Builder
	// held are responses that came while waiting for something else: a
	// launch's can come before or after configurationDone's (GDB 15
	// answers attach first, GDB 17 last).
	held []*dap.Message
}

func startDAP(t *testing.T, sigoc, dir string, env []string) *dapClient {
	t.Helper()
	cmd := exec.Command(sigoc, "dap")
	cmd.Dir = dir
	cmd.Env = env
	in, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stderr = os.Stderr
	// Its own process group, so a cleanup that has to kill it also kills
	// the QEMU and GDB it started.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	c := &dapClient{t: t, cmd: cmd, in: in, w: dap.NewWriter(in), msgs: make(chan *dap.Message, 256)}
	go func() {
		r := dap.NewReader(out)
		for {
			m, err := r.ReadMessage()
			if err != nil {
				close(c.msgs)
				return
			}
			c.msgs <- m
		}
	}()
	t.Cleanup(func() {
		_ = in.Close()
		done := make(chan struct{})
		go func() { _ = cmd.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			t.Errorf("sigoc dap didn't exit: killing its process group")
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
			<-done
		}
	})
	return c
}

func (c *dapClient) send(command string, args any) int {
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

// await returns the first message match accepts, within timeout.
func (c *dapClient) await(what string, timeout time.Duration, match func(*dap.Message) bool) *dap.Message {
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
				c.t.Fatalf("adapter exited waiting for %s; output:\n%s", what, c.output.String())
			}
			if m.Type == "event" && m.Event == "output" {
				var body struct{ Output string }
				_ = json.Unmarshal(m.Body, &body)
				c.output.WriteString(body.Output)
				continue
			}
			if match(m) {
				return m
			}
			if m.Type == "response" {
				c.held = append(c.held, m)
			}
		case <-deadline:
			c.t.Fatalf("timed out waiting for %s; output:\n%s", what, c.output.String())
		}
	}
}

// waitOutput waits up to timeout for text in the console output, holding
// the responses that come meanwhile.
func (c *dapClient) waitOutput(text string, timeout time.Duration) bool {
	c.t.Helper()
	deadline := time.After(timeout)
	for !strings.Contains(c.output.String(), text) {
		select {
		case m, ok := <-c.msgs:
			if !ok {
				return false
			}
			switch {
			case m.Type == "event" && m.Event == "output":
				var body struct{ Output string }
				_ = json.Unmarshal(m.Body, &body)
				c.output.WriteString(body.Output)
			case m.Type == "response":
				c.held = append(c.held, m)
			}
		case <-deadline:
			return false
		}
	}
	return true
}

func (c *dapClient) response(seq int, timeout time.Duration) *dap.Message {
	c.t.Helper()
	return c.await(fmt.Sprintf("response to %d", seq), timeout, func(m *dap.Message) bool {
		return m.Type == "response" && m.RequestSeq == seq
	})
}

// request sends a request and decodes its successful response's body.
func (c *dapClient) request(command string, args any, body any) {
	c.t.Helper()
	r := c.response(c.send(command, args), 90*time.Second)
	if r.Success == nil || !*r.Success {
		c.t.Fatalf("%s failed: %s", command, r.Message)
	}
	if body != nil {
		if err := json.Unmarshal(r.Body, body); err != nil {
			c.t.Fatalf("%s: %v", command, err)
		}
	}
}

type stoppedBody struct {
	Reason           string `json:"reason"`
	ThreadID         int    `json:"threadId"`
	HitBreakpointIDs []int  `json:"hitBreakpointIds"`
	Description      string `json:"description"`
}

func (c *dapClient) stopped(timeout time.Duration) stoppedBody {
	c.t.Helper()
	m := c.await("a stop", timeout, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "stopped" })
	var b stoppedBody
	_ = json.Unmarshal(m.Body, &b)
	return b
}

func (c *dapClient) evaluate(expr string, frameID int) string {
	c.t.Helper()
	var body struct{ Result string }
	c.request("evaluate", map[string]any{"expression": expr, "frameId": frameID, "context": "watch"}, &body)
	return body.Result
}

func (c *dapClient) topFrame(thread int) (id int, name string, line int) {
	c.t.Helper()
	var body struct {
		StackFrames []struct {
			ID   int    `json:"id"`
			Name string `json:"name"`
			Line int    `json:"line"`
		} `json:"stackFrames"`
	}
	c.request("stackTrace", map[string]any{"threadId": thread, "levels": 1}, &body)
	if len(body.StackFrames) == 0 {
		c.t.Fatal("no stack frames")
	}
	f := body.StackFrames[0]
	return f.ID, f.Name, f.Line
}

// qemuFirmware writes a firmware project with main.go mainSrc to a
// temporary directory; it returns sigoc, the directory and the environment
// to run 'sigoc dap' in. It skips t when sigoc, QEMU, GDB or the chip repo
// is missing.
func qemuFirmware(t *testing.T, mainSrc string) (sigoc, dir string, env []string) {
	t.Helper()
	return qemuFirmwareFor(t, mainSrc, dapFirmwareTarget, "qemu-system-arm", "arm/cortexm/platform/qemu/mps2an500")
}

// qemuFirmwareFor writes firmware for target, which runs in qemu and
// needs the chip package at platform.
func qemuFirmwareFor(t *testing.T, mainSrc, target, qemu, platform string) (sigoc, dir string, env []string) {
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
	if _, err := exec.LookPath(qemu); err != nil {
		t.Skip(qemu + " not on PATH")
	}
	if _, err := exec.LookPath("gdb-multiarch"); err != nil {
		if _, err := exec.LookPath("arm-none-eabi-gdb"); err != nil || qemu != "qemu-system-arm" {
			t.Skip("no GDB for the target on PATH")
		}
	}
	chipDir := os.Getenv("SIGO_CHIP_DIR")
	if chipDir == "" {
		chipDir = filepath.Join(filepath.Dir(sigoRoot), "chip")
	}
	if _, err := os.Stat(filepath.Join(chipDir, filepath.FromSlash(platform))); err != nil {
		t.Skipf("chip repo not found at %s", chipDir)
	}

	dir = t.TempDir()
	files := map[string]string{
		"go.mod":      dapFirmwareGoMod + fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", filepath.ToSlash(chipDir)),
		"main.go":     mainSrc,
		"target.yaml": target,
	}
	for name, text := range files {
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

func TestQEMUDAPSession(t *testing.T) {
	sigoc, dir, env := qemuFirmware(t, dapFirmwareMain)

	c := startDAP(t, sigoc, dir, env)
	var caps struct {
		ExceptionBreakpointFilters []struct{ Filter string } `json:"exceptionBreakpointFilters"`
	}
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, &caps)
	if len(caps.ExceptionBreakpointFilters) == 0 {
		t.Fatal("no exception breakpoint filters offered")
	}

	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })

	// A string's bytes have no declaration: they are placed where they are
	// used ("workers done:", main.go:9).
	if locations, err := dap.SymbolLocations(filepath.Join(dir, "firmware.elf")); err != nil {
		t.Error(err)
	} else if !slices.ContainsFunc(slices.Collect(maps.Keys(locations)), func(name string) bool {
		return strings.HasPrefix(name, "cstr_") && locations[name] == filepath.Join(dir, "main.go")+":9"
	}) {
		t.Error("no string placed at main.go:9")
	}

	type bpBody struct {
		Breakpoints []struct {
			ID       int    `json:"id"`
			Verified bool   `json:"verified"`
			Line     int    `json:"line"`
			Message  string `json:"message"`
		} `json:"breakpoints"`
	}
	// main.workersDone is example.com/daptest.workersDone.
	// A hit condition that doesn't parse leaves its breakpoint unverified,
	// and it never stops.
	var fbp bpBody
	c.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{
		{"name": "main.workersDone"},
		{"name": "main.tally", "hitCondition": "often"},
	}}, &fbp)
	if len(fbp.Breakpoints) != 2 || !fbp.Breakpoints[0].Verified || fbp.Breakpoints[1].Verified {
		t.Fatalf("function breakpoints = %+v, want workersDone verified and tally not", fbp)
	}
	// A conditional line breakpoint in worker: only worker 2. One in tally
	// with a hit condition: only its third call.
	var lbp bpBody
	c.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": filepath.Join(dir, "main.go")},
		"breakpoints": []map[string]any{
			{"line": 14, "condition": "id == 2"},
			{"line": 21, "hitCondition": "== 3"},
		},
	}, &lbp)
	if len(lbp.Breakpoints) != 2 || !lbp.Breakpoints[0].Verified || !lbp.Breakpoints[1].Verified {
		t.Fatalf("line breakpoints not verified: %+v", lbp)
	}
	c.request("setExceptionBreakpoints", map[string]any{"filters": []string{"panic"}}, nil)
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}

	// The conditional breakpoint: worker 2, on its own goroutine.
	st := c.stopped(3 * time.Minute)
	if st.Reason != "breakpoint" {
		t.Fatalf("first stop = %+v, want the line breakpoint", st)
	}
	frame, name, _ := c.topFrame(st.ThreadID)
	if got := c.evaluate("id", frame); got != "2" {
		t.Errorf("id = %s at the conditional breakpoint in %s, want 2", got, name)
	}
	// The whole stack ends at startGoroutine, without GDB's frame at pc 0.
	var stack struct {
		StackFrames []struct {
			Name string `json:"name"`
			IP   string `json:"instructionPointerReference"`
		} `json:"stackFrames"`
	}
	c.request("stackTrace", map[string]any{"threadId": st.ThreadID, "levels": 40}, &stack)
	if n := len(stack.StackFrames); n == 0 || stack.StackFrames[n-1].Name != "startGoroutine" {
		t.Errorf("worker's stack = %+v, want it to end at startGoroutine", stack.StackFrames)
	}
	// Every frame is named after the function at its pc: the debug info of
	// functions the linker removed doesn't overlap live code at address 0.
	if f := stack.StackFrames; len(f) != 4 || !strings.HasPrefix(f[1].Name, "_call_wrapper") || f[2].Name != "runtime[exec]" {
		t.Errorf("worker's stack = %+v, want worker, the go statement's wrapper, runtime[exec], startGoroutine", f)
	}
	var threads struct {
		Threads []struct {
			ID   int    `json:"id"`
			Name string `json:"name"`
		} `json:"threads"`
	}
	c.request("threads", nil, &threads)
	if len(threads.Threads) < 4 {
		t.Errorf("threads = %+v, want main, gc and three workers", threads.Threads)
	}
	t.Logf("threads: %+v", threads.Threads)

	// A step stays on the worker's goroutine.
	worker := st.ThreadID
	c.request("next", map[string]any{"threadId": worker}, nil)
	st = c.stopped(3 * time.Minute)
	if _, name, line := c.topFrame(st.ThreadID); st.ThreadID != worker || line != 15 {
		t.Errorf("step stopped on thread %d in %s:%d, want thread %d at line 15", st.ThreadID, name, line, worker)
	}

	// tally's third call: its hit condition passes over the others.
	c.request("continue", map[string]any{"threadId": worker}, nil)
	st = c.stopped(3 * time.Minute)
	frame, name, line := c.topFrame(st.ThreadID)
	if line != 21 || !slices.Contains(st.HitBreakpointIDs, lbp.Breakpoints[1].ID) {
		t.Fatalf("stopped in %s:%d (%+v), want tally's breakpoint", name, line, st)
	}
	if got := c.evaluate("n", frame); got != "3" {
		t.Errorf("n = %s at the hit-conditioned breakpoint, want 3", got)
	}

	// main.workersDone, with main.<name> in an expression.
	c.request("continue", map[string]any{"threadId": st.ThreadID}, nil)
	st = c.stopped(3 * time.Minute)
	// Parameters are stored by then: prologue_end follows their spills.
	frame, name, _ = c.topFrame(st.ThreadID)
	if !strings.HasSuffix(name, "workersDone") || !slices.Contains(st.HitBreakpointIDs, fbp.Breakpoints[0].ID) {
		t.Fatalf("stopped in %s (%+v), want workersDone", name, st)
	}
	if got := c.evaluate("count", frame); got != "6" {
		t.Errorf("count = %s, want 6", got)
	}
	if got := c.evaluate("&main.workersDone", frame); !strings.Contains(got, "workersDone") {
		t.Errorf("&main.workersDone = %q", got)
	}

	// The panic, as an exception.
	c.request("continue", map[string]any{"threadId": st.ThreadID}, nil)
	st = c.stopped(3 * time.Minute)
	if st.Reason != "exception" {
		t.Errorf("stop at panic = %+v, want an exception", st)
	}

	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

const dapValuesMain = `package main

import (
	"errors"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

type node struct {
	name string
	kids []*node
	tags map[string]int
	next *node
}

type Bytes []byte

type point struct{ x, y int }

//go:noinline
func inspect(s string, b Bytes, nums []int, n *node, err error, m map[string]int, ch chan int,
	a any, pt any, i8 int8, u8 uint8, empty []int, nilErr error, pm map[point]string, arr *[4]uint8) {
	println(len(s), len(b), len(nums), n != nil, err != nil, len(m), cap(ch), a != nil, pt != nil, i8, u8, len(empty), nilErr == nil, len(pm), arr[3])
}

func main() {
	n := &node{name: "root", tags: map[string]int{"a": 1}}
	n.kids = append(n.kids, &node{name: "kid", next: n})
	ch := make(chan int, 4)
	ch <- 7
	inspect("hello, world", Bytes("bytes\x00\xff"), []int{1, 2, 3}, n, errors.New("boom"),
		map[string]int{"one": 1, "two": 2}, ch, 42, point{1, 2}, -3, 200, nil, nil,
		map[point]string{{1, 2}: "p12"}, &[4]uint8{1, 2, 3, 250})
	panic("done")
}
`

type dapVar struct {
	Name    string `json:"name"`
	Value   string `json:"value"`
	Type    string `json:"type"`
	Ref     int    `json:"variablesReference"`
	Indexed int    `json:"indexedVariables"`
	Eval    string `json:"evaluateName"`
}

func (c *dapClient) variables(ref int) map[string]dapVar {
	c.t.Helper()
	var body struct {
		Variables []dapVar `json:"variables"`
	}
	c.request("variables", map[string]any{"variablesReference": ref}, &body)
	out := map[string]dapVar{}
	for _, v := range body.Variables {
		out[v.Name] = v
	}
	return out
}

// TestQEMUDAPGoValues checks that variables read as Go values: strings as
// text, slices, maps and channels by length with their elements as
// children, interfaces by dynamic type and value.
func TestQEMUDAPGoValues(t *testing.T) {
	sigoc, dir, env := qemuFirmware(t, dapValuesMain)
	c := startDAP(t, sigoc, dir, env)
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true, "supportsVariableType": true}, nil)
	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	c.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "main.inspect"}}}, nil)
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}
	st := c.stopped(3 * time.Minute)
	frame, _, _ := c.topFrame(st.ThreadID)
	var scopes struct {
		Scopes []struct {
			Name string `json:"name"`
			Ref  int    `json:"variablesReference"`
		} `json:"scopes"`
	}
	c.request("scopes", map[string]any{"frameId": frame}, &scopes)
	if len(scopes.Scopes) == 0 {
		t.Fatal("no scopes")
	}
	vars := c.variables(scopes.Scopes[0].Ref)

	for name, want := range map[string][2]string{
		"s":      {"string", `"hello, world"`},
		"b":      {"main.Bytes", `len: 7, cap: 7, "bytes\x00\xff"`},
		"nums":   {"[]int", "len: 3, cap: 3"},
		"n":      {"*main.node", ""},
		"err":    {"error", ""},
		"m":      {"map[string]int", "len: 2"},
		"ch":     {"chan int", "len: 1, cap: 4"},
		"a":      {"interface {}", "int(42)"},
		"pt":     {"interface {}", "main.point"},
		"i8":     {"int8", "-3"},
		"u8":     {"uint8", "200"},
		"empty":  {"[]int", "nil"},
		"nilErr": {"error", "nil"},
		"pm":     {"map[main.point]string", "len: 1"},
		"arr":    {"*[4]uint8", ""},
	} {
		v, ok := vars[name]
		if !ok {
			t.Errorf("no variable %s", name)
			continue
		}
		if v.Type != want[0] || (want[1] != "" && v.Value != want[1]) {
			t.Errorf("%s = %q (%s), want %q (%s)", name, v.Value, v.Type, want[1], want[0])
		}
	}
	if v := vars["err"]; !strings.HasPrefix(v.Value, "*errors.errorString(0x") {
		t.Errorf("err = %q, want *errors.errorString(0x...)", v.Value)
	}

	// A local is named by its name.
	if v := vars["s"]; v.Eval != "s" {
		t.Errorf("s's evaluateName = %q, want s", v.Eval)
	}
	// A slice's children are its length, capacity and array, the array's
	// its elements; a string's its length and bytes.
	members := func(name string, want map[string]string) map[string]dapVar {
		t.Helper()
		got := c.variables(vars[name].Ref)
		for k, w := range want {
			if got[k].Value != w {
				t.Errorf("%s.%s = %q, want %q (%+v)", name, k, got[k].Value, w, got)
			}
		}
		if got["data"].Ref == 0 || got["data"].Eval == "" {
			t.Errorf("%s.data = %+v, want an array with an evaluateName", name, got["data"])
		}
		return got
	}
	nums := members("nums", map[string]string{"len": "3", "cap": "3"})
	if data := nums["data"]; data.Indexed != 3 {
		t.Errorf("nums.data has %d indexed children, want 3", data.Indexed)
	} else if elems := c.variables(data.Ref); elems["[0]"].Value != "1" || elems["[2]"].Value != "3" || elems["[0]"].Eval == "" {
		t.Errorf("nums' elements = %+v", elems)
	}
	b := members("b", map[string]string{"len": "7", "cap": "7"})
	if elems := c.variables(b["data"].Ref); elems["[5]"].Value != "0" || elems["[6]"].Value != "255" {
		t.Errorf("b's elements = %+v", elems)
	}
	str := members("s", map[string]string{"len": "12"})
	if elems := c.variables(str["data"].Ref); elems["[0]"].Value != "104" {
		t.Errorf("s's bytes = %+v", elems)
	}
	// GDB lists no elements of an array of bytes: the proxy reads them, at
	// the address of the array's name (here *(arr)).
	var array dapVar
	for _, p := range c.variables(vars["arr"].Ref) {
		array = p
	}
	if array.Value != `"\x01\x02\x03\xfa"` || array.Indexed != 4 || array.Eval != "*(arr)" {
		t.Errorf("*arr = %+v, want the 4 bytes as text with 4 elements, named *(arr)", array)
	} else if elems := c.variables(array.Ref); elems["[0]"].Value != "1" || elems["[3]"].Value != "250" {
		t.Errorf("*arr's elements = %+v", elems)
	}
	// A map's are its entries, named by key.
	if entries := c.variables(vars["m"].Ref); entries[`"one"`].Value != "1" || entries[`"two"`].Value != "2" {
		t.Errorf("m's entries = %+v", entries)
	}
	// An interface's child is its dynamic value: errors.New's
	// *errors.errorString, and through it the error's text.
	dyn := c.variables(vars["err"].Ref)["*errors.errorString"]
	if dyn.Ref == 0 {
		t.Fatalf("err has no dynamic value: %+v", c.variables(vars["err"].Ref))
	}
	pointee := c.variables(dyn.Ref)
	var text string
	for _, p := range pointee {
		text = c.variables(p.Ref)["s"].Value
	}
	if text != `"boom"` {
		t.Errorf("err's text = %q, want \"boom\"", text)
	}
	// Strings nested in structs, through a pointer.
	for _, p := range c.variables(vars["n"].Ref) {
		fields := c.variables(p.Ref)
		if fields["name"].Value != `"root"` || fields["kids"].Value != "len: 1, cap: 1" || fields["next"].Value != "nil" {
			t.Errorf("*n = %+v", fields)
		}
	}
	// A watch expression renders the same way.
	if got := c.evaluate("s", frame); got != `"hello, world"` {
		t.Errorf("evaluate s = %q", got)
	}
	// Go's builtins read lengths and capacities.
	for expr, want := range map[string]string{
		"len(s)": "12", "len(b)": "7", "cap(nums)": "3", "len(m)": "2", "len(ch)": "1",
		"cap(ch)": "4", "len(empty)": "0", "max(len(s), len(nums)) * 2": "24",
		"nums[len(nums)-1]": "3", "len(n.kids)": "1", "len(pm)": "1", "s[1]": "101",
		"n.kids[0].next == n": "true",
	} {
		if got := c.evaluate(expr, frame); got != want {
			t.Errorf("evaluate %s = %q, want %s", expr, got, want)
		}
	}
	var repl struct{ Result string }
	c.request("evaluate", map[string]any{"expression": "len(s)", "frameId": frame, "context": "repl"}, &repl)
	if !strings.HasSuffix(strings.TrimSpace(repl.Result), "= 12") {
		t.Errorf("console len(s) = %q, want $N = 12", repl.Result)
	}
	c.request("evaluate", map[string]any{"expression": "p/x len(nums)", "frameId": frame, "context": "repl"}, &repl)
	if !strings.HasSuffix(strings.TrimSpace(repl.Result), "= 0x3") {
		t.Errorf("console p/x len(nums) = %q, want $N = 0x3", repl.Result)
	}

	// An internal error in GDB fails its request, not the session (GDB 17
	// on; GDB 15 hangs on one, "Recursive internal problem").
	if gdbMajor(t) < 17 {
		c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
		return
	}
	if r := c.response(c.send("evaluate", map[string]any{"expression": "maint internal-error probe", "frameId": frame, "context": "repl"}), 90*time.Second); r.Success != nil && *r.Success {
		t.Errorf("maint internal-error succeeded")
	}
	if got := c.evaluate("len(s)", frame); got != "12" {
		t.Errorf("after an internal error, len(s) = %q, want 12", got)
	}

	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

// dapForeverMain runs until the debugger stops it.
const dapForeverMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

var n int

//go:noinline
func tick() { n++ }

func main() {
	for {
		tick()
	}
}
`

// TestQEMUDAPServerExit: the console says when the debugger is attached,
// and a GDB server that exits mid-session ends it, with its log shown.
func TestQEMUDAPServerExit(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("finds QEMU through /proc")
	}
	sigoc, dir, env := qemuFirmware(t, dapForeverMain)
	c := startDAP(t, sigoc, dir, env)
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, nil)
	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}
	// The message follows the image check at the attach stop, which may
	// come after the launch's answer.
	if !c.waitOutput("Debugger attached: the program is running.", 30*time.Second) {
		t.Errorf("no attached message in the console:\n%s", c.output.String())
	}

	// QEMU is the GDB server: kill it.
	server, err := os.FindProcess(childProcess(t, c.cmd.Process.Pid, "qemu-system"))
	if err != nil {
		t.Fatal(err)
	}
	if err := server.Kill(); err != nil {
		t.Fatal(err)
	}
	c.await("terminated", 90*time.Second, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "terminated" })
	if !strings.Contains(c.output.String(), "The GDB server exited") {
		t.Errorf("the console doesn't say the GDB server exited:\n%s", c.output.String())
	}
}

// dapReturnMain returns from main, which ends QEMU through semihosting.
const dapReturnMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

func main() {
	println("returning")
}
`

// TestQEMUDAPProgramExit checks that a program's end, which ends QEMU too,
// ends the session without blaming the GDB server.
func TestQEMUDAPProgramExit(t *testing.T) {
	sigoc, dir, env := qemuFirmware(t, dapReturnMain)
	c := startDAP(t, sigoc, dir, env)
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, nil)
	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}
	c.await("terminated", 90*time.Second, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "terminated" })
	if strings.Contains(c.output.String(), "The GDB server exited") {
		t.Errorf("the console blames the GDB server for the program's end:\n%s", c.output.String())
	}
}

// childProcess returns the pid of parent's child whose command starts with name.
func childProcess(t *testing.T, parent int, name string) int {
	t.Helper()
	tasks, _ := filepath.Glob(fmt.Sprintf("/proc/%d/task/*/children", parent))
	for _, f := range tasks {
		data, _ := os.ReadFile(f)
		for _, field := range strings.Fields(string(data)) {
			pid, err := strconv.Atoi(field)
			if err != nil {
				continue
			}
			if comm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid)); strings.HasPrefix(string(comm), name) {
				return pid
			}
		}
	}
	t.Fatalf("no %s child of %d", name, parent)
	return 0
}

// gdbMajor is the major version of the GDB the tests run, or 0.
func gdbMajor(t *testing.T) int {
	t.Helper()
	for _, name := range []string{"gdb-multiarch", "arm-none-eabi-gdb"} {
		out, err := exec.Command(name, "--version").Output()
		if err != nil {
			continue
		}
		first, _, _ := strings.Cut(string(out), "\n")
		// "GNU gdb (Ubuntu 15.1-1ubuntu1~24.04.1) 15.1": the last field.
		fields := strings.Fields(first)
		if len(fields) == 0 {
			continue
		}
		major, _, _ := strings.Cut(fields[len(fields)-1], ".")
		n, _ := strconv.Atoi(major)
		return n
	}
	return 0
}

const dapPanicMain = `package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

//go:noinline
func explode(n int) {
	if n > 2 {
		panic("too many widgets")
	}
}

func main() {
	explode(3)
}
`

// dapBusFaultMain writes to an address nothing answers at: QEMU raises a
// precise bus fault, escalated to a hard fault.
const dapBusFaultMain = `package main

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

// faultStop launches firmware with the exception breakpoints on and returns
// the client stopped at its exception.
func faultStop(t *testing.T, main string) (*dapClient, string) {
	t.Helper()
	sigoc, dir, env := qemuFirmware(t, main)
	return faultStopIn(t, sigoc, dir, env)
}

func faultStopIn(t *testing.T, sigoc, dir string, env []string) (*dapClient, string) {
	t.Helper()
	c := startDAP(t, sigoc, dir, env)
	var caps map[string]any
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, &caps)
	if caps["supportsExceptionInfoRequest"] != true {
		t.Error("exceptionInfo not offered")
	}
	launch := c.send("launch", map[string]any{"args": []string{"target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	c.request("setExceptionBreakpoints", map[string]any{"filters": []string{"panic", "hardfault"}}, nil)
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}
	st := c.stopped(3 * time.Minute)
	if st.Reason != "exception" {
		t.Fatalf("stop %+v, want an exception", st)
	}
	return c, dir
}

func TestQEMUDAPPanicFault(t *testing.T) {
	c, dir := faultStop(t, dapPanicMain)
	var f dap.Fault
	c.request("sigo/fault", nil, &f)
	if f.Kind != "panic" || f.Value != `string("too many widgets")` || f.Summary != "panic: too many widgets" {
		t.Errorf("fault %+v", f)
	}
	if l := f.Location; l == nil || !strings.HasSuffix(l.Function, "explode") || l.File != filepath.Join(dir, "main.go") || l.Line != 10 {
		t.Errorf("location %+v, want explode at main.go:10", f.Location)
	}
	var info struct {
		ExceptionID string `json:"exceptionId"`
		Description string `json:"description"`
		Details     struct {
			Message string `json:"message"`
		} `json:"details"`
	}
	c.request("exceptionInfo", map[string]any{"threadId": 1}, &info)
	if info.ExceptionID != "panic" || info.Description != f.Summary || !strings.Contains(info.Details.Message, "main.go:10") {
		t.Errorf("exceptionInfo %+v", info)
	}
	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

func TestQEMUDAPBusFault(t *testing.T) {
	c, dir := faultStop(t, dapBusFaultMain)
	var f dap.Fault
	c.request("sigo/fault", nil, &f)
	t.Logf("fault: %+v location %+v caller %+v", f, f.Location, f.Caller)
	if f.Arch != "cortex-m" || f.Kind != "busfault" || f.Address != "0xf0000000" || f.Summary != "precise data bus error at 0xf0000000" {
		t.Errorf("fault %+v", f)
	}
	if l := f.Location; l == nil || !strings.HasSuffix(l.Function, "poke") || l.File != filepath.Join(dir, "main.go") || l.Line != 11 {
		t.Errorf("location %+v, want poke at main.go:11", f.Location)
	}
	if l := f.Caller; l == nil || !strings.HasSuffix(l.Function, "main") || l.Line != 15 {
		t.Errorf("caller %+v, want main at main.go:15", f.Caller)
	}
	if f.Registers["pc"] == "" || f.Registers["CFSR"] == "" {
		t.Errorf("registers %v", f.Registers)
	}
	// Running on forgets the exception.
	c.request("continue", map[string]any{"threadId": 1}, nil)
	r := c.response(c.send("sigo/fault", nil), 30*time.Second)
	if r.Success != nil && *r.Success {
		t.Error("sigo/fault answered after the target ran on")
	}
	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

const rv32FaultTarget = `cpu: rv32virt
opt: "0"
output: firmware.elf
flash:
  programmer: qemu
`

// dapStoreFaultRV32 stores to an address nothing answers on QEMU's virt
// machine: a store access fault.
const dapStoreFaultRV32 = `package main

import (
	"unsafe"

	_ "pkg.si-go.dev/chip/riscv/platform/qemu/rv32virt"
)

//go:noinline
func poke(addr uintptr) {
	*(*uint32)(unsafe.Pointer(addr)) = 1
}

func main() {
	poke(0xf0000000)
}
`

func TestQEMUDAPRISCVFault(t *testing.T) {
	sigoc, dir, env := qemuFirmwareFor(t, dapStoreFaultRV32, rv32FaultTarget, "qemu-system-riscv32", "riscv/platform/qemu/rv32virt")
	c, _ := faultStopIn(t, sigoc, dir, env)
	var f dap.Fault
	c.request("sigo/fault", nil, &f)
	t.Logf("fault: %+v location %+v caller %+v", f, f.Location, f.Caller)
	if f.Arch != "riscv" || f.Address != "0xf0000000" || f.Summary != "store access fault at 0xf0000000" || f.Registers["mtval"] != "0xf0000000" {
		t.Errorf("fault %+v", f)
	}
	if l := f.Location; l == nil || !strings.HasSuffix(l.Function, "poke") || l.File != filepath.Join(dir, "main.go") || l.Line != 11 {
		t.Errorf("location %+v, want poke at main.go:11", f.Location)
	}
	if l := f.Caller; l == nil || !strings.HasSuffix(l.Function, "main") || l.Line != 15 {
		t.Errorf("caller %+v, want main at main.go:15", f.Caller)
	}
	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

const xtensaFaultTarget = `cpu: esp32s3sim
opt: "0"
output: firmware.elf
flash:
  programmer: qemu
`

// dapStoreFaultXtensa stores to an address nothing answers on the sim
// machine: a load/store PIF address error (EXCCAUSE 15).
const dapStoreFaultXtensa = `package main

import (
	"unsafe"

	_ "pkg.si-go.dev/chip/xtensa/platform/qemu/esp32s3sim"
)

//go:noinline
func poke(addr uintptr) {
	*(*uint32)(unsafe.Pointer(addr)) = 1
}

func main() {
	poke(0x10)
}
`

func TestQEMUDAPXtensaFault(t *testing.T) {
	qemu := os.Getenv("QEMU_SYSTEM_XTENSA")
	if qemu == "" {
		matches, _ := filepath.Glob("../../build/qemu-esp/*/bin/qemu-system-xtensa")
		if len(matches) == 0 {
			t.Skip("no Espressif QEMU: set QEMU_SYSTEM_XTENSA or run make qemu-esp")
		}
		qemu, _ = filepath.Abs(matches[len(matches)-1])
	}
	if _, err := exec.LookPath("xtensa-esp32s3-elf-gdb"); err != nil {
		t.Skip("no xtensa-esp32s3-elf-gdb on PATH")
	}
	sigoc, dir, env := qemuFirmwareFor(t, dapStoreFaultXtensa, xtensaFaultTarget, qemu, "xtensa/platform/qemu/esp32s3sim")
	env = append(env, "QEMU_SYSTEM_XTENSA="+qemu)
	c, _ := faultStopIn(t, sigoc, dir, env)
	var f dap.Fault
	c.request("sigo/fault", nil, &f)
	t.Logf("fault: %+v location %+v caller %+v", f, f.Location, f.Caller)
	if f.Arch != "xtensa" || f.Kind != "load_store_pif_address_error" || f.Address != "0x10" ||
		f.Summary != "load/store PIF address error at 0x10" || f.Registers["exccause"] != "0x0000000f" {
		t.Errorf("fault %+v", f)
	}
	if l := f.Location; l == nil || !strings.HasSuffix(l.Function, "poke") || l.File != filepath.Join(dir, "main.go") || l.Line != 11 {
		t.Errorf("location %+v, want poke at main.go:11", f.Location)
	}
	if l := f.Caller; l == nil || !strings.HasSuffix(l.Function, "main") || l.Line != 15 {
		t.Errorf("caller %+v, want main at main.go:15", f.Caller)
	}
	c.request("disconnect", map[string]any{"terminateDebuggee": true}, nil)
}

// TestQEMUDAPLoadThroughServer launches against a GDB server that's
// already running (--remote), as sigoc daemon's kept servers are: the
// launch programs the image through it, with GDB's load, then debugs. QEMU
// stands in for the server, named openocd so the session programs
// through it. Like J-Link's, QEMU's stub refuses GDB's flash packets for
// the memory map's flash: the load is retried as plain memory writes. Its
// monitor has no reset command, and load starts the image at its entry
// point anyway.
func TestQEMUDAPLoadThroughServer(t *testing.T) {
	sigoc, dir, env := qemuFirmware(t, dapForeverMain)
	server := exec.Command(sigoc, "gdb", "--server-only", "--no-goroutines", "-p", "qemu", "--listen", "127.0.0.1:0", "target.yaml")
	server.Dir = dir
	server.Env = env
	server.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	out, err := server.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	server.Stderr = os.Stderr
	if err := server.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(-server.Process.Pid, syscall.SIGKILL)
		_ = server.Wait()
	})
	addr := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(out)
		for sc.Scan() {
			if rest, ok := strings.CutPrefix(sc.Text(), "SiGo GDB RSP server listening on "); ok {
				addr <- strings.Fields(rest)[0]
			}
		}
	}()
	var remote string
	select {
	case remote = <-addr:
	case <-time.After(9 * time.Minute):
		t.Fatal("the GDB server didn't start")
	}

	c := startDAP(t, sigoc, dir, env)
	c.request("initialize", map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}, nil)
	launch := c.send("launch", map[string]any{"args": []string{"--remote", remote, "-p", "openocd", "target.yaml"}})
	c.await("initialized", 9*time.Minute, func(m *dap.Message) bool { return m.Type == "event" && m.Event == "initialized" })
	c.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "main.tick"}}}, nil)
	c.request("configurationDone", nil, nil)
	if r := c.response(launch, 3*time.Minute); r.Success == nil || !*r.Success {
		t.Fatalf("launch failed: %s\n%s", r.Message, c.output.String())
	}
	st := c.stopped(2 * time.Minute)
	if st.Reason != "function breakpoint" && st.Reason != "breakpoint" {
		t.Errorf("stop %+v, want the breakpoint in tick", st)
	}
	for _, want := range []string{"through the debugger's connection", "Programmed in"} {
		if !strings.Contains(c.output.String(), want) {
			t.Errorf("console lacks %q:\n%s", want, c.output.String())
		}
	}
	c.request("disconnect", map[string]any{"terminateDebuggee": false}, nil)
}
