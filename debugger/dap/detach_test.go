package dap

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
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
	for {
		m, err := r.ReadMessage()
		if err != nil {
			return
		}
		entry := m.Command
		if m.Command == "evaluate" {
			var args struct{ Expression string }
			_ = json.Unmarshal(m.Arguments, &args)
			entry += ":" + strings.ReplaceAll(args.Expression, " ", "_")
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

// detachSession attaches through a fake GDB, lets the target run, pauses it
// first if pause is set, and disconnects, terminating the debuggee if
// terminate is set. It returns the commands GDB got, evaluations as
// evaluate:<expression>, and the events the IDE got after asking to
// disconnect.
func detachSession(t *testing.T, pause, terminate bool) (gdbCommands, lateEvents []string) {
	t.Helper()
	logPath := filepath.Join(t.TempDir(), "gdb.log")
	t.Setenv(fakeGDBEnv, logPath)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	launcher := func(context.Context, string, LaunchArguments, func(string)) (*Backend, error) {
		return &Backend{GDB: exe, ELF: "firmware.elf", Target: "127.0.0.1:1"}, nil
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
	await := func(what string, match func(*Message) bool) {
		t.Helper()
		timeout := time.After(10 * time.Second)
		for {
			select {
			case m, ok := <-msgs:
				if !ok {
					t.Fatalf("adapter closed waiting for %s", what)
				}
				if match(m) {
					return
				}
			case <-timeout:
				t.Fatalf("timed out waiting for %s", what)
			}
		}
	}
	response := func(s int) func(*Message) bool {
		return func(m *Message) bool { return m.Type == "response" && m.RequestSeq == s }
	}

	await("initialize", response(send("initialize", map[string]any{"adapterID": "sigo"})))
	attach := send("attach", map[string]any{"args": []string{"target.yaml"}})
	await("initialized", func(m *Message) bool { return m.Type == "event" && m.Event == "initialized" })
	await("configurationDone", response(send("configurationDone", nil)))
	await("attach", response(attach))

	// Not stopping on entry, the proxy continues from the attach stop.
	waitFor := func(command string) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if b, _ := os.ReadFile(logPath); slices.Contains(strings.Fields(string(b)), command) {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Fatalf("GDB never got %s", command)
	}
	waitFor("continue")

	if pause {
		send("pause", map[string]any{"threadId": 1})
		await("stopped", func(m *Message) bool { return m.Type == "event" && m.Event == "stopped" })
	}

	disconnect := send("disconnect", map[string]any{"terminateDebuggee": terminate})
	timeout := time.After(15 * time.Second)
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
	b, _ := os.ReadFile(logPath)
	return strings.Fields(string(b)), lateEvents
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
