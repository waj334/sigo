package dap

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// The test binary stands in for 'gdb -i=dap' when this variable names the
// file to record the requests it gets in.
const fakeGDBEnv = "SIGO_TEST_FAKE_GDB_LOG"

func TestMain(m *testing.M) {
	if log := os.Getenv(fakeGDBEnv); log != "" {
		fakeGDB(log)
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// fakeGDB answers every request, stops on attaching and when paused, and
// records the requests' commands, one a line.
func fakeGDB(logPath string) {
	logFile, err := os.Create(logPath)
	if err != nil {
		os.Exit(2)
	}
	defer logFile.Close()
	r, w := NewReader(os.Stdin), NewWriter(os.Stdout)
	seq := 0
	send := func(m *Message) {
		seq++
		m.Seq = seq
		_ = w.Write(m)
	}
	ok := true
	var attachSeq int
	bpNum := 0
	for {
		m, err := r.ReadMessage()
		if err != nil {
			return
		}
		entry := m.Command
		var mem struct {
			MemoryReference string
			Count           int
			Data            string
		}
		_ = json.Unmarshal(m.Arguments, &mem)
		switch m.Command {
		case "evaluate":
			var args struct{ Expression string }
			_ = json.Unmarshal(m.Arguments, &args)
			entry += ":" + strings.ReplaceAll(args.Expression, " ", "_")
		case "readMemory":
			entry += fmt.Sprintf(":%s:%d", mem.MemoryReference, mem.Count)
		case "writeMemory":
			data, _ := base64.StdEncoding.DecodeString(mem.Data)
			entry += fmt.Sprintf(":%s:%x", mem.MemoryReference, data)
		}
		_, _ = io.WriteString(logFile, entry+"\n")
		_ = logFile.Sync()
		switch m.Command {
		case "attach":
			// GDB answers attach after configurationDone.
			attachSeq = m.Seq
			continue
		case "configurationDone":
			send(&Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &ok})
			send(&Message{Type: "response", RequestSeq: attachSeq, Command: "attach", Success: &ok})
			send(&Message{Type: "event", Event: "stopped", Body: json.RawMessage(`{"reason":"attach","threadId":1}`)})
			continue
		case "evaluate":
			var args struct{ Expression string }
			_ = json.Unmarshal(m.Arguments, &args)
			if args.Expression == "__test_fatal_stderr__" {
				_, _ = io.WriteString(os.Stderr, "Cannot remove breakpoints because program is no longer writable.\nFurther execution is probably impossible.\n")
				continue
			}
			if strings.HasPrefix(args.Expression, "break ") {
				bpNum++
				body, _ := json.Marshal(map[string]any{"result": fmt.Sprintf("Breakpoint %d at 0x%x", bpNum, 0x1000*bpNum), "variablesReference": 0})
				send(&Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &ok, Body: body})
				continue
			}
		case "setBreakpoints", "setFunctionBreakpoints", "setInstructionBreakpoints":
			// Every breakpoint is placed, with a new number.
			var args struct{ Breakpoints []json.RawMessage }
			_ = json.Unmarshal(m.Arguments, &args)
			results := []map[string]any{}
			for range args.Breakpoints {
				bpNum++
				results = append(results, map[string]any{"id": bpNum, "verified": true})
			}
			body, _ := json.Marshal(map[string]any{"breakpoints": results})
			send(&Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &ok, Body: body})
			continue
		case "readMemory", "writeMemory":
			// Memory reads as its own address's low bytes, except at
			// 0xdead0000, which can't be read.
			addr, _ := strconv.ParseUint(strings.TrimPrefix(mem.MemoryReference, "0x"), 16, 64)
			if addr == 0xdead0000 {
				failed := false
				send(&Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &failed, Message: "Cannot access memory at address 0xdead0000"})
				continue
			}
			resp := &Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &ok}
			if m.Command == "readMemory" {
				data := make([]byte, mem.Count)
				for i := range data {
					data[i] = byte(addr + uint64(i))
				}
				resp.Body, _ = json.Marshal(map[string]any{"address": mem.MemoryReference, "data": base64.StdEncoding.EncodeToString(data)})
			}
			send(resp)
			continue
		}
		send(&Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: &ok})
		switch m.Command {
		case "initialize":
			send(&Message{Type: "event", Event: "initialized"})
		case "pause":
			send(&Message{Type: "event", Event: "stopped", Body: json.RawMessage(`{"reason":"stopped","threadId":1}`)})
		case "disconnect":
			return
		}
	}
}

// fakeSession is an IDE's session with the proxy, over a fake GDB.
type fakeSession struct {
	t       *testing.T
	logPath string
	msgs    chan *Message
	send    func(command string, args any) int
	await   func(what string, match func(*Message) bool) *Message
}

func response(s int) func(*Message) bool {
	return func(m *Message) bool { return m.Type == "response" && m.RequestSeq == s }
}

// commands returns the commands GDB got so far, evaluations as
// evaluate:<expression>.
func (s *fakeSession) commands() []string {
	b, _ := os.ReadFile(s.logPath)
	return strings.Fields(string(b))
}

// waitFor waits until GDB has got command.
func (s *fakeSession) waitFor(command string) {
	s.t.Helper()
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if slices.Contains(s.commands(), command) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	s.t.Fatalf("GDB never got %s", command)
}

// startFakeSession attaches through a fake GDB, with backend changing the
// Backend the launcher returns, and lets the target run.
func startFakeSession(t *testing.T, backend func(*Backend)) *fakeSession {
	t.Helper()
	logPath := filepath.Join(t.TempDir(), "gdb.log")
	t.Setenv(fakeGDBEnv, logPath)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	launcher := func(context.Context, string, LaunchArguments, func(string)) (*Backend, error) {
		b := &Backend{GDB: exe, ELF: "firmware.elf", Target: "127.0.0.1:1"}
		if backend != nil {
			backend(b)
		}
		return b, nil
	}

	ideIn, toProxy := io.Pipe()
	fromProxy, ideOut := io.Pipe()
	p := NewProxy(ideIn, ideOut, launcher)
	done := make(chan error, 1)
	go func() { done <- p.Run(context.Background()) }()
	t.Cleanup(func() { _ = toProxy.Close(); _ = fromProxy.Close() })

	msgs := make(chan *Message, 64)
	go func() {
		r := NewReader(fromProxy)
		for {
			m, err := r.ReadMessage()
			if err != nil {
				close(msgs)
				return
			}
			msgs <- m
		}
	}()
	w := NewWriter(toProxy)
	seq := 0
	send := func(command string, args any) int {
		seq++
		m := &Message{Seq: seq, Type: "request", Command: command}
		if args != nil {
			m.Arguments, _ = json.Marshal(args)
		}
		if err := w.Write(m); err != nil {
			t.Fatal(err)
		}
		return seq
	}
	await := func(what string, match func(*Message) bool) *Message {
		t.Helper()
		timeout := time.After(30 * time.Second)
		for {
			select {
			case m, ok := <-msgs:
				if !ok {
					t.Fatalf("adapter closed waiting for %s", what)
				}
				if match(m) {
					return m
				}
			case <-timeout:
				t.Fatalf("timed out waiting for %s", what)
			}
		}
	}

	await("initialize", response(send("initialize", map[string]any{"adapterID": "sigo"})))
	attach := send("attach", map[string]any{"args": []string{"target.yaml"}})
	await("initialized", func(m *Message) bool { return m.Type == "event" && m.Event == "initialized" })
	await("configurationDone", response(send("configurationDone", nil)))
	await("attach", response(attach))

	s := &fakeSession{t: t, logPath: logPath, msgs: msgs, send: send, await: await}
	// Not stopping on entry, the proxy continues from the attach stop.
	s.waitFor("continue")
	return s
}

// detachSession attaches through a fake GDB, lets the target run, pauses it
// first if pause is set, and disconnects, terminating the debuggee if
// terminate is set. It returns the commands GDB got and the events the IDE
// got after asking to disconnect.
func detachSession(t *testing.T, pause, terminate bool) (gdbCommands, lateEvents []string) {
	t.Helper()
	s := startFakeSession(t, nil)
	send, await, msgs := s.send, s.await, s.msgs
	if pause {
		send("pause", map[string]any{"threadId": 1})
		await("stopped", func(m *Message) bool { return m.Type == "event" && m.Event == "stopped" })
	}

	disconnect := send("disconnect", map[string]any{"terminateDebuggee": terminate})
	timeout := time.After(45 * time.Second)
	for responded := false; !responded; {
		select {
		case m, ok := <-msgs:
			if !ok {
				t.Fatal("adapter closed before answering disconnect")
			}
			if m.Type == "event" {
				lateEvents = append(lateEvents, m.Event)
			}
			responded = m.Type == "response" && m.RequestSeq == disconnect
		case <-timeout:
			t.Fatal("timed out waiting for the disconnect response")
		}
	}
	return s.commands(), lateEvents
}

// TestDisconnectStopsRunningTarget checks that disconnecting from a running
// target stops it and detaches: GDB's own disconnect only drops the
// connection, leaving the target's breakpoints armed.
func TestDisconnectStopsRunningTarget(t *testing.T) {
	commands, late := detachSession(t, false, false)
	pause := slices.Index(commands, "pause")
	detach := slices.Index(commands, "evaluate:detach")
	disconnect := slices.Index(commands, "disconnect")
	if pause < 0 || detach < pause || disconnect < detach {
		t.Fatalf("GDB got %v: want pause, detach, disconnect", commands)
	}
	if slices.Contains(late, "stopped") {
		t.Errorf("the IDE was told of the stop for disconnecting: %v", late)
	}
}

// TestDisconnectFromStoppedTarget checks a stopped target isn't paused again
// before detaching.
func TestDisconnectFromStoppedTarget(t *testing.T) {
	commands, _ := detachSession(t, true, false)
	if n := strings.Count(strings.Join(commands, " "), "pause"); n != 1 {
		t.Fatalf("GDB got %v: want only the IDE's pause", commands)
	}
	detach := slices.Index(commands, "evaluate:detach")
	if detach < 0 || slices.Index(commands, "disconnect") < detach {
		t.Fatalf("GDB got %v: want detach, then disconnect", commands)
	}
}

// TestDisconnectTerminating checks terminateDebuggee leaves ending the target
// to GDB.
func TestDisconnectTerminating(t *testing.T) {
	commands, _ := detachSession(t, false, true)
	if slices.Contains(commands, "pause") || slices.Contains(commands, "evaluate:detach") {
		t.Fatalf("GDB got %v: want no pause or detach", commands)
	}
}

// TestRegisterRequests checks the sigo/ peripheral register requests: the
// map comes from the backend, each register is read on its own at its
// width, and a register that can't be read fails alone.
func TestRegisterRequests(t *testing.T) {
	s := startFakeSession(t, func(b *Backend) {
		b.Peripherals = func() (any, error) {
			return map[string]any{"cpu": "chip1", "peripherals": []any{}}, nil
		}
	})

	m := s.await("sigo/peripherals", response(s.send("sigo/peripherals", nil)))
	if m.Success == nil || !*m.Success || !strings.Contains(string(m.Body), `"cpu":"chip1"`) {
		t.Fatalf("sigo/peripherals: %+v %s", m, m.Body)
	}

	m = s.await("sigo/readRegisters", response(s.send("sigo/readRegisters", map[string]any{
		"registers": []map[string]any{
			{"address": 0x40000010, "size": 32},
			{"address": 0x40000014, "size": 16},
			{"address": 0xdead0000, "size": 32},
			{"address": 0x40000018, "size": 12},
		},
	})))
	var body struct {
		Values []struct {
			Address uint64
			Value   *uint64
			Error   string
		}
	}
	if err := json.Unmarshal(m.Body, &body); err != nil || m.Success == nil || !*m.Success || len(body.Values) != 4 {
		t.Fatalf("sigo/readRegisters: %+v %s", m, m.Body)
	}
	if v := body.Values[0]; v.Address != 0x40000010 || v.Value == nil || *v.Value != 0x13121110 {
		t.Errorf("32-bit register: %+v", v)
	}
	if v := body.Values[1]; v.Value == nil || *v.Value != 0x1514 {
		t.Errorf("16-bit register: %+v", v)
	}
	if v := body.Values[2]; v.Value != nil || !strings.Contains(v.Error, "Cannot access memory") {
		t.Errorf("unreadable register: %+v", v)
	}
	if v := body.Values[3]; v.Value != nil || !strings.Contains(v.Error, "unsupported size") {
		t.Errorf("12-bit register: %+v", v)
	}

	m = s.await("sigo/writeRegister", response(s.send("sigo/writeRegister", map[string]any{
		"address": 0x40000020, "size": 16, "value": 0xbeef,
	})))
	if m.Success == nil || !*m.Success {
		t.Fatalf("sigo/writeRegister: %+v", m)
	}
	m = s.await("sigo/writeRegister", response(s.send("sigo/writeRegister", map[string]any{
		"address": 0xdead0000, "size": 32, "value": 1,
	})))
	if m.Success == nil || *m.Success || !strings.Contains(m.Message, "Cannot access memory") {
		t.Errorf("failed write: %+v", m)
	}

	want := []string{"readMemory:0x40000010:4", "readMemory:0x40000014:2", "readMemory:0xdead0000:4", "writeMemory:0x40000020:efbe"}
	commands := s.commands()
	for _, w := range want {
		if !slices.Contains(commands, w) {
			t.Errorf("GDB got %v: missing %s", commands, w)
		}
	}
}

// TestPeripheralsWithoutDefinitions checks sigo/peripherals fails cleanly
// when the backend has no register map.
func TestPeripheralsWithoutDefinitions(t *testing.T) {
	s := startFakeSession(t, nil)
	m := s.await("sigo/peripherals", response(s.send("sigo/peripherals", nil)))
	if m.Success == nil || *m.Success {
		t.Fatalf("sigo/peripherals succeeded without definitions: %+v", m)
	}
}

// TestResetRunning checks sigo/reset on a running target: the proxy stops it
// without telling the IDE, resets it with the backend's command, and lets it
// run again.
func TestResetRunning(t *testing.T) {
	s := startFakeSession(t, func(b *Backend) { b.ResetCommand = "monitor reset halt" })
	reset := s.send("sigo/reset", map[string]any{"halt": false})
	var events []string
	m := s.await("sigo/reset", func(m *Message) bool {
		if m.Type == "event" {
			events = append(events, m.Event)
		}
		return response(reset)(m)
	})
	if m.Success == nil || !*m.Success {
		t.Fatalf("sigo/reset: %+v", m)
	}
	if slices.Contains(events, "stopped") {
		t.Errorf("the IDE was told of the stop for resetting: %v", events)
	}
	commands := s.commands()
	at := func(c string) int { return slices.Index(commands, c) }
	pause, cmd, flush := at("pause"), at("evaluate:monitor_reset_halt"), at("evaluate:maintenance_flush_register-cache")
	if at("evaluate:info_threads") < flush {
		t.Errorf("GDB got %v: want the threads listed again after the reset", commands)
	}
	cont := slices.Index(commands[max(flush, 0):], "continue")
	if pause < 0 || cmd < pause || flush < cmd || cont < 0 {
		t.Fatalf("GDB got %v: want pause, the reset command, a register flush, then continue", commands)
	}
}

// TestResetHalt checks sigo/reset with halt leaves the target stopped and
// reports an entry stop.
func TestResetHalt(t *testing.T) {
	s := startFakeSession(t, func(b *Backend) { b.ResetCommand = "monitor reset" })
	reset := s.send("sigo/reset", map[string]any{"halt": true})
	s.await("sigo/reset", response(reset))
	stop := s.await("stopped", func(m *Message) bool { return m.Type == "event" && m.Event == "stopped" })
	if !strings.Contains(string(stop.Body), `"reason":"entry"`) {
		t.Errorf("stop: %s", stop.Body)
	}
	commands := s.commands()
	if n := strings.Count(strings.Join(commands, " "), "continue"); n != 1 {
		t.Errorf("GDB got %v: want only the continue after attaching", commands)
	}
}

// TestResetUnsupported checks a backend without a reset command refuses.
func TestResetUnsupported(t *testing.T) {
	s := startFakeSession(t, nil)
	m := s.await("sigo/reset", response(s.send("sigo/reset", nil)))
	if m.Success == nil || *m.Success {
		t.Fatalf("sigo/reset succeeded without a reset command: %+v", m)
	}
}
