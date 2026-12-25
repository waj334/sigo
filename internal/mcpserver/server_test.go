package mcpserver

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// The test binary stands in for sigoc when FAKE_SIGOC is set: it records
// its arguments and directory in FAKE_SIGOC_LOG and prints what the real
// command would, so the tools' argument building, output handling,
// timeouts and cancellation are tested without a toolchain.
func TestMain(m *testing.M) {
	if os.Getenv("FAKE_SIGOC") == "1" {
		fakeSigoc(os.Args[1:])
		return
	}
	os.Exit(m.Run())
}

func fakeSigoc(args []string) {
	if log := os.Getenv("FAKE_SIGOC_LOG"); log != "" {
		wd, _ := os.Getwd()
		f, _ := os.OpenFile(log, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		b, _ := json.Marshal(map[string]any{"args": args, "dir": wd})
		fmt.Fprintf(f, "%s\n", b)
		f.Close()
	}
	mode := os.Getenv("FAKE_SIGOC_MODE")
	if args[0] == "dap" {
		log := os.Getenv("FAKE_SIGOC_LOG")
		serveFakeDAP(os.Stdin, os.Stdout, mode, func(command string, raw json.RawMessage) {
			f, _ := os.OpenFile(log, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
			b, _ := json.Marshal(map[string]any{"dap": command, "dapArgs": raw})
			fmt.Fprintf(f, "%s\n", b)
			f.Close()
		})
		return
	}
	switch {
	case args[0] == "gdb" && slices.Contains(args, "--keep") && mode == "cold":
		fmt.Println("Building...")
		fmt.Fprintln(os.Stderr, "Error: not kept between sessions: an ESP32's app image is written by its own programmer")
		os.Exit(1)
	case args[0] == "gdb" && slices.Contains(args, "--keep"):
		fmt.Println("Building...")
		fmt.Println(`SIGO-KEPT {"addr":"127.0.0.1:4444","backend":"openocd"}`)
		_, _ = io.Copy(io.Discard, os.Stdin)
		time.Sleep(time.Hour)
	case args[0] == "monitor" && mode == "nomonitor":
		fmt.Fprintln(os.Stderr, "sigoc monitor: no USB serial port found")
		os.Exit(1)
	case args[0] == "monitor":
		// Copies "the port" until stdin ends, as the real monitor does.
		fmt.Fprintln(os.Stderr, "sigoc monitor: opened /dev/ttyFAKE at 115200 baud")
		fmt.Print("boot ok\r\ntick 1\r\npartial")
		time.Sleep(50 * time.Millisecond)
		fmt.Print(" line\n")
		// What's typed comes back, as a shell on the board would echo it.
		sc := bufio.NewScanner(os.Stdin)
		for sc.Scan() {
			fmt.Printf("got %s\n", sc.Text())
		}
	case args[0] == "ide":
		fmt.Println(`{"ideInterface":1,"activeTags":["mps2an500"],"cores":[{"cpu":"mps2an500"}]}`)
	case args[0] == "targets":
		fmt.Println(`[{"cpu":"a","arch":"thumb","metadata":{"big":true}},{"cpu":"b"},{"cpu":"c"}]`)
	case args[0] == "boards":
		fmt.Println(`[{"name":"x"}]`)
	case args[0] == "devices":
		fmt.Println(`{"error":"no USB access"}`)
		os.Exit(1)
	case args[0] == "size":
		fmt.Println(`{"path":"/p/firmware.elf","text":10,"data":2,"bss":4,"total":16}`)
	case mode == "hang":
		// A child that would outlive sigoc if only sigoc were killed.
		child := exec.Command("sleep", "60")
		_ = child.Start()
		fmt.Fprintf(os.Stderr, "grandchild %d\n", child.Process.Pid)
		if log := os.Getenv("FAKE_SIGOC_LOG"); log != "" {
			_ = os.WriteFile(log+".grandchild", []byte(strconv.Itoa(child.Process.Pid)), 0o644)
		}
		fmt.Println(`{"event":"start","command":"` + args[0] + `"}`)
		time.Sleep(60 * time.Second)
	case mode == "fail":
		fmt.Println(`{"event":"start","command":"build"}`)
		fmt.Println(`{"event":"diagnostic","file":"/p/main.go","line":7,"column":3,"severity":"error","message":"undefined: x"}`)
		fmt.Println(`{"event":"done","ok":false,"error":"build failed"}`)
		os.Exit(1)
	case mode == "crash":
		fmt.Println(`{"event":"start","command":"build"}`)
		fmt.Fprintln(os.Stderr, "SIGSEGV: segmentation violation")
		os.Exit(2)
	default:
		fmt.Println(`{"event":"start","command":"` + args[0] + `"}`)
		image := "/p/firmware.elf"
		if i := slices.Index(args, "--output"); i >= 0 && i+1 < len(args) {
			image = args[i+1]
			_ = os.WriteFile(image, []byte("\x7fELF"), 0o644)
		}
		fmt.Println(`{"event":"artifact","path":"` + image + `","format":"elf"}`)
		fmt.Println(`{"event":"done","ok":true}`)
	}
}

type fakeEnv struct {
	server  *Server
	t       *testing.T
	root    string
	log     string
	session *mcp.ClientSession
}

func newFake(t *testing.T, mode string, allowFlash bool) *fakeEnv {
	t.Helper()
	return newFakeWith(t, mode, func(o *Options) { o.AllowFlash = allowFlash })
}

// newFakeWith starts a server over the fake sigoc with options set by
// opts.
func newFakeWith(t *testing.T, mode string, opts func(*Options)) *fakeEnv {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "app"), 0o755); err != nil {
		t.Fatal(err)
	}
	log := filepath.Join(t.TempDir(), "calls")
	env := append(os.Environ(), "FAKE_SIGOC=1", "FAKE_SIGOC_LOG="+log, "FAKE_SIGOC_MODE="+mode)
	o := Options{Sigoc: exe, Project: root, Env: env, Version: "test"}
	opts(&o)
	server, err := New(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(server.Close)
	return &fakeEnv{t: t, root: root, log: log, session: connect(t, server.MCP()), server: server}
}

func connect(t *testing.T, server *mcp.Server) *mcp.ClientSession {
	t.Helper()
	ctx := context.Background()
	ct, st := mcp.NewInMemoryTransports()
	ss, err := server.Connect(ctx, st, nil)
	if err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	cs, err := client.Connect(ctx, ct, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cs.Close(); _ = ss.Wait() })
	return cs
}

// call calls a tool; it returns the structured result decoded into out,
// or the error text of a failed call.
func call(t *testing.T, cs *mcp.ClientSession, name string, args map[string]any, out any) (errText string) {
	t.Helper()
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	if res.IsError {
		var texts []string
		for _, c := range res.Content {
			if tc, ok := c.(*mcp.TextContent); ok {
				texts = append(texts, tc.Text)
			}
		}
		return strings.Join(texts, "\n")
	}
	if os.Getenv("SIGO_MCP_SIZES") != "" {
		// Result sizes, for the token budget (plan Phase 3).
		b, _ := json.Marshal(res.StructuredContent)
		t.Logf("size %s %s: %d bytes", name, args, len(b))
	}
	if out != nil {
		b, _ := json.Marshal(res.StructuredContent)
		if err := json.Unmarshal(b, out); err != nil {
			t.Fatalf("%s: decoding %s: %v", name, b, err)
		}
	}
	return ""
}

type fakeCall struct {
	Args []string `json:"args"`
	Dir  string   `json:"dir"`
	// A request the fake adapter got.
	DAP     string          `json:"dap"`
	DAPArgs json.RawMessage `json:"dapArgs"`
}

func (f *fakeEnv) calls() []fakeCall {
	f.t.Helper()
	data, err := os.ReadFile(f.log)
	if err != nil {
		return nil
	}
	var calls []fakeCall
	s := bufio.NewScanner(strings.NewReader(string(data)))
	for s.Scan() {
		var c fakeCall
		_ = json.Unmarshal(s.Bytes(), &c)
		calls = append(calls, c)
	}
	return calls
}

func (f *fakeEnv) lastCall() fakeCall {
	f.t.Helper()
	c := slices.DeleteFunc(f.calls(), func(c fakeCall) bool { return c.DAP != "" })
	if len(c) == 0 {
		f.t.Fatal("sigoc was not run")
	}
	return c[len(c)-1]
}

func TestToolsList(t *testing.T) {
	f := newFake(t, "", true)
	res, err := f.session.ListTools(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, tool := range res.Tools {
		names = append(names, tool.Name)
		if tool.Description == "" || tool.InputSchema == nil || tool.OutputSchema == nil {
			t.Errorf("%s: missing description or schema", tool.Name)
		}
	}
	slices.Sort(names)
	want := []string{"build", "debug_breakpoints", "debug_continue", "debug_evaluate", "debug_fault", "debug_goroutines",
		"debug_memory", "debug_memory_write", "debug_pause", "debug_sessions", "debug_set_variable", "debug_start", "debug_state", "debug_step",
		"debug_stop", "debug_variables", "devices_list", "flash", "heap_stats", "logs_read", "peripherals_read",
		"peripherals_write", "project_info", "serial_monitor", "size", "target_reset", "targets_list", "test"}
	if !slices.Equal(names, want) {
		t.Errorf("tools %v, want %v", names, want)
	}
}

func TestBuildArgumentsAndResult(t *testing.T) {
	f := newFake(t, "", true)
	var r OpResult
	if e := call(t, f.session, "build", map[string]any{
		"dir": "app", "target": "target.yaml", "core": "cm7", "opt": "2", "debug": true, "packages": []string{"./cmd/..."},
	}, &r); e != "" {
		t.Fatal(e)
	}
	if !r.OK || len(r.Artifacts) != 1 {
		t.Errorf("result %+v", r)
	}
	c := f.lastCall()
	want := []string{"build", "--json", "--config", "target.yaml", "--core", "cm7", "--opt", "2", "--debug=true", "./cmd/..."}
	if !slices.Equal(c.Args, want) {
		t.Errorf("args %q, want %q", c.Args, want)
	}
	if real, _ := filepath.EvalSymlinks(filepath.Join(f.root, "app")); c.Dir != real {
		t.Errorf("ran in %s, want %s", c.Dir, real)
	}
}

func TestBuildFailureIsAResult(t *testing.T) {
	f := newFake(t, "fail", true)
	var r OpResult
	if e := call(t, f.session, "build", nil, &r); e != "" {
		t.Fatalf("a failed build failed the call: %s", e)
	}
	if r.OK || r.Error != "build failed" || len(r.Diagnostics) != 1 || r.Diagnostics[0].Line != 7 {
		t.Errorf("result %+v", r)
	}
}

func TestCrashIsAResult(t *testing.T) {
	f := newFake(t, "crash", true)
	var r OpResult
	if e := call(t, f.session, "build", nil, &r); e != "" {
		t.Fatal(e)
	}
	if r.OK || !strings.Contains(r.Error, "exit status 2") || !slices.Contains(r.Log, "SIGSEGV: segmentation violation") {
		t.Errorf("result %+v: want the exit status and stderr", r)
	}
}

func TestPathsOutsideProjectRefused(t *testing.T) {
	f := newFake(t, "", true)
	for _, args := range []map[string]any{
		{"dir": ".."},
		{"target": "../target.yaml"},
		{"packages": []string{"../../x"}},
	} {
		if e := call(t, f.session, "build", args, nil); !strings.Contains(e, "outside the project") {
			t.Errorf("build %v: %q, want refused", args, e)
		}
	}
	if len(f.calls()) != 0 {
		t.Error("sigoc ran for a refused call")
	}
}

func TestFlashDisabled(t *testing.T) {
	f := newFake(t, "", false)
	if e := call(t, f.session, "flash", nil, nil); !strings.Contains(e, "disabled") {
		t.Errorf("flash: %q, want disabled", e)
	}
	if e := call(t, f.session, "test", map[string]any{"on_hardware": true}, nil); !strings.Contains(e, "disabled") {
		t.Errorf("test on hardware: %q, want disabled", e)
	}
	// QEMU tests program nothing.
	if e := call(t, f.session, "test", nil, &OpResult{}); e != "" {
		t.Errorf("test in QEMU: %s", e)
	}
}

func TestTestArguments(t *testing.T) {
	f := newFake(t, "", true)
	call(t, f.session, "test", map[string]any{"run": "TestX", "short": true, "packages": []string{"./..."}, "package_timeout_seconds": 30}, &OpResult{})
	want := []string{"test", "--json", "--programmer", "qemu", "--run", "TestX", "--short", "--timeout", "30s", "./..."}
	if got := f.lastCall().Args; !slices.Equal(got, want) {
		t.Errorf("args %q, want %q", got, want)
	}
	call(t, f.session, "test", map[string]any{"on_hardware": true, "probe": "ABC"}, &OpResult{})
	want = []string{"test", "--json", "--probe", "ABC"}
	if got := f.lastCall().Args; !slices.Equal(got, want) {
		t.Errorf("args %q, want %q", got, want)
	}
}

func TestFlashArguments(t *testing.T) {
	f := newFake(t, "", true)
	call(t, f.session, "flash", map[string]any{"image": "fw.uf2", "probe": "1234", "verify": false}, &OpResult{})
	want := []string{"flash", "--json", "--image", "fw.uf2", "--probe", "1234", "--verify=false"}
	if got := f.lastCall().Args; !slices.Equal(got, want) {
		t.Errorf("args %q, want %q", got, want)
	}
}

func TestInfoTools(t *testing.T) {
	f := newFake(t, "", true)
	var info map[string]any
	if e := call(t, f.session, "project_info", map[string]any{"core": "cm4"}, &info); e != "" {
		t.Fatal(e)
	}
	if info["ideInterface"] != float64(1) {
		t.Errorf("project_info %v", info)
	}
	if got := f.lastCall().Args; !slices.Equal(got, []string{"ide", "info", "--core", "cm4"}) {
		t.Errorf("args %q", got)
	}

	var targets targetsListOut
	if e := call(t, f.session, "targets_list", map[string]any{"max": 2}, &targets); e != "" {
		t.Fatal(e)
	}
	if len(targets.CPUs) != 2 || targets.CPUsOmitted != 1 || targets.CPUs[0]["metadata"] != nil || len(targets.Boards) != 1 {
		t.Errorf("targets %+v", targets)
	}

	if e := call(t, f.session, "devices_list", nil, nil); e != "no USB access" {
		t.Errorf("devices_list error %q: want sigoc's own message", e)
	}

	var size sizeOut
	if e := call(t, f.session, "size", map[string]any{"elf": "firmware.elf"}, &size); e != "" {
		t.Fatal(e)
	}
	if len(size.Reports) != 1 || size.Reports[0].Text != 10 {
		t.Errorf("size %+v", size)
	}
}
