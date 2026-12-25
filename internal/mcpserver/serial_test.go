package mcpserver

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// syncBuffer is a bytes.Buffer safe to read while another goroutine
// writes.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// console attaches an IDE console to f's server over a pipe.
func console(t *testing.T, f *fakeEnv, opts SerialConsoleOptions) (stdin *bytes.Buffer, out, status *syncBuffer, write func(string), done chan error) {
	client, srv := net.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go func() { _ = f.server.ServeSerialConsole(ctx, srv); srv.Close() }()
	out, status = &syncBuffer{}, &syncBuffer{}
	in, inW := net.Pipe()
	done = make(chan error, 1)
	go func() { done <- SerialConsole(client, opts, in, out, status) }()
	write = func(s string) { _, _ = inW.Write([]byte(s)) }
	t.Cleanup(func() { inW.Close(); client.Close() })
	return nil, out, status, write, done
}

func TestSerialConsole(t *testing.T) {
	f := newFake(t, "", true)
	_, out, status, write, _ := console(t, f, SerialConsoleOptions{Port: "/dev/ttyFAKE"})
	waitFor(t, "the board's output", func() bool { return strings.Contains(out.String(), "partial line\n") })
	if got := out.String(); got != "boot ok\ntick 1\npartial line\n" {
		t.Errorf("console shows %q", got)
	}
	if !strings.Contains(status.String(), "[sigoc monitor: opened /dev/ttyFAKE at 115200 baud]") {
		t.Errorf("status %q", status.String())
	}
	// Typing reaches the board.
	write("help\n")
	waitFor(t, "the echo", func() bool { return strings.Contains(out.String(), "got help\n") })

	// A second console sees the history; the monitor runs once.
	_, out2, _, _, _ := console(t, f, SerialConsoleOptions{})
	waitFor(t, "the history", func() bool { return strings.Contains(out2.String(), "got help\n") })
	if c := f.monitorCalls(); len(c) != 1 || !slices.Equal(c[0], []string{"monitor", "--wait", "--port", "/dev/ttyFAKE"}) {
		t.Errorf("monitor ran as %q", c)
	}

	// An agent's flash closes the port and opens it again: the consoles
	// stay, and say so.
	var fl flashOut
	if e := call(t, f.session, "flash", nil, &fl); e != "" || !fl.OK {
		t.Fatalf("flash %+v %s", fl, e)
	}
	waitFor(t, "the reopened port", func() bool { return len(f.monitorCalls()) == 2 })
	waitFor(t, "the status", func() bool {
		return strings.Contains(status.String(), "[sigoc: closing the port while the board is programmed]")
	})
}

func TestSerialConsoleStopsWithLastConsole(t *testing.T) {
	f := newFake(t, "", true)
	client, srv := net.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan struct{})
	go func() { _ = f.server.ServeSerialConsole(ctx, srv); close(served) }()
	cfg, _ := json.Marshal(serialConfig{Port: "/dev/ttyFAKE"})
	go func() { _, _ = client.Write(append(cfg, '\n')) }()
	dec := json.NewDecoder(client)
	var m serialMessage
	if err := dec.Decode(&m); err != nil {
		t.Fatal(err)
	}
	if running, _, _ := f.server.serialState(); !running {
		t.Fatal("the console didn't start the monitor")
	}
	cancel()
	client.Close()
	<-served
	if running, _, _ := f.server.serialState(); running {
		t.Error("the monitor the console started outlived it")
	}
	// A console opened again without a port gets the same one.
	_, out0, _, _, _ := console(t, f, SerialConsoleOptions{})
	waitFor(t, "output", func() bool { return strings.Contains(out0.String(), "boot ok") })
	if _, cfg, _ := f.server.serialState(); cfg.Port != "/dev/ttyFAKE" {
		t.Errorf("reopened on %q", cfg.Port)
	}

	// One an agent started stays.
	if e := call(t, f.session, "serial_monitor", map[string]any{"port": "/dev/ttyFAKE"}, nil); e != "" {
		t.Fatal(e)
	}
	_, out, _, _, _ := console(t, f, SerialConsoleOptions{})
	waitFor(t, "output", func() bool { return strings.Contains(out.String(), "boot ok") })
	if running, _, _ := f.server.serialState(); !running {
		t.Error("not running")
	}
}

func TestHoldBoards(t *testing.T) {
	f := newFake(t, "", true)
	if e := call(t, f.session, "serial_monitor", map[string]any{"port": "/dev/ttyFAKE"}, nil); e != "" {
		t.Fatal(e)
	}
	release := f.server.holdBoards()
	release2 := f.server.holdBoards()
	if running, _, _ := f.server.serialState(); running {
		t.Error("the port is open during a hold")
	}
	// A start meanwhile waits for the holds.
	if err := f.server.startSerial(serialConfig{Port: "/dev/ttyFAKE", Baud: 9600}); err != nil {
		t.Fatal(err)
	}
	release()
	if running, _, _ := f.server.serialState(); running {
		t.Error("the port opened with a hold left")
	}
	release2()
	release2()
	running, cfg, _ := f.server.serialState()
	if !running || cfg.Baud != 9600 {
		t.Errorf("after the holds: running %t, %+v", running, cfg)
	}
}

func TestStreamSerialPartialLines(t *testing.T) {
	r := newRing()
	var b syncBuffer
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = streamSerial(ctx, r, json.NewEncoder(&b)) }()
	text := func() string {
		var sb strings.Builder
		dec := json.NewDecoder(strings.NewReader(b.String()))
		for {
			var m serialMessage
			if dec.Decode(&m) != nil {
				return sb.String()
			}
			if m.Type == "status" {
				sb.WriteString("<" + m.Text + ">")
			} else {
				sb.WriteString(m.Text)
			}
		}
	}
	r.write("> ")
	waitFor(t, "the prompt", func() bool { return text() == "> " })
	r.write("ls")
	waitFor(t, "the rest", func() bool { return text() == "> ls" })
	r.statusLine("[port closed]")
	waitFor(t, "the status", func() bool { return text() == "> ls\n<[port closed]>> ls" })
	r.write("\nok\n")
	waitFor(t, "the end", func() bool { return text() == "> ls\n<[port closed]>> ls\nok\n" })
}
