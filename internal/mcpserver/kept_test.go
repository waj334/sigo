package mcpserver

import (
	"context"
	"slices"
	"strings"
	"testing"
)

func TestKeptArgs(t *testing.T) {
	got := keptArgs([]string{"--flash=false", "--remote", "x:1", "--config", "t.yaml", "-p", "openocd", "--listen=1", "--port", "3", "--no-goroutines", "--probe", "ABC"})
	want := []string{"--config", "t.yaml", "-p", "openocd", "--probe", "ABC"}
	if !slices.Equal(got, want) {
		t.Errorf("keptArgs = %q, want %q", got, want)
	}
}

func TestKeptServers(t *testing.T) {
	f := newFake(t, "", true)
	s := f.server
	ctx := context.Background()
	dir := f.root + "/app"
	cfg := launchConfig{Command: "launch", Args: []string{"--config", "target.yaml"}}
	if got := s.keptConfig(ctx, 1, dir, cfg); !slices.Equal(got.Args, cfg.Args) {
		t.Errorf("keeping off: %q", got.Args)
	}
	s.SetKeepServers(true)
	got := s.keptConfig(ctx, 1, dir, cfg)
	want := []string{"--config", "target.yaml", "--remote", "127.0.0.1:4444", "-p", "openocd"}
	if !slices.Equal(got.Args, want) || got.Command != "launch" {
		t.Fatalf("kept launch %+v", got)
	}
	// The next launch of the board reuses it.
	if got := s.keptConfig(ctx, 2, dir, cfg); !slices.Equal(got.Args, want) {
		t.Errorf("second launch %q", got.Args)
	}
	starts := 0
	for _, c := range f.calls() {
		if len(c.Args) > 0 && c.Args[0] == "gdb" {
			starts++
			if !slices.Equal(c.Args, []string{"gdb", "--server-only", "--keep", "--no-goroutines", "--flash=false", "--listen", "127.0.0.1:0", "--config", "target.yaml"}) {
				t.Errorf("kept server ran as %q", c.Args)
			}
		}
	}
	if starts != 1 {
		t.Errorf("%d kept servers started", starts)
	}
	if k := s.keptFor(want); k == nil {
		t.Error("keptFor doesn't find it")
	}
	info := s.keptInfo()
	if len(info) != 1 || info[0].Backend != "openocd" || info[0].InUse {
		t.Errorf("keptInfo %+v", info)
	}

	// A programmer run frees it; none starts while the hold lasts.
	release := s.holdBoards()
	if len(s.keptInfo()) != 0 {
		t.Error("kept server outlived a hold")
	}
	if got := s.keptConfig(ctx, 3, dir, cfg); !slices.Equal(got.Args, cfg.Args) {
		t.Errorf("during a hold: %q", got.Args)
	}
	release()
	s.SetKeepServers(false)
}

func TestKeptServerRefused(t *testing.T) {
	f := newFake(t, "cold", true)
	s := f.server
	s.SetKeepServers(true)
	cfg := launchConfig{Command: "launch", Args: []string{"--config", "esp.yaml"}}
	for range 2 {
		if got := s.keptConfig(context.Background(), 1, f.root, cfg); !slices.Equal(got.Args, cfg.Args) {
			t.Errorf("refused board: %q", got.Args)
		}
	}
	starts := 0
	for _, c := range f.calls() {
		if c.Args[0] == "gdb" {
			starts++
		}
	}
	if starts != 1 {
		t.Errorf("asked %d times", starts)
	}
	var out logsReadOut
	if e := call(t, f.session, "logs_read", map[string]any{"source": "sigoc"}, &out); e != "" {
		t.Fatal(e)
	}
	if !slices.ContainsFunc(out.Lines, func(l string) bool { return strings.Contains(l, "not keeping a GDB server") }) {
		t.Errorf("log %q", out.Lines)
	}
}
