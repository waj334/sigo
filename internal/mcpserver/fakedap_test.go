package mcpserver

import (
	"encoding/json"
	"io"
	"sort"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// fakeDAP is a 'sigoc dap' stand-in: a program at a line in /p/main.go
// that runs until it reaches a breakpoint line after the current one.
// Modes: "" normal, "exit" (continue ends the program), "stephang" (steps
// never finish), "launchfail" (the build fails).
type fakeDAP struct {
	mode   string
	record func(command string, args json.RawMessage)

	mu        sync.Mutex
	w         *dap.Writer
	seq       int
	line      int
	running   bool
	nextID    int
	sources   map[string][]int
	launch    *dap.Message
	stopEntry bool
}

func serveFakeDAP(r io.Reader, w io.Writer, mode string, record func(string, json.RawMessage)) {
	f := &fakeDAP{mode: mode, record: record, w: dap.NewWriter(w), line: 1, nextID: 1, sources: map[string][]int{}}
	rd := dap.NewReader(r)
	for {
		m, err := rd.ReadMessage()
		if err != nil {
			return
		}
		if f.record != nil {
			f.record(m.Command, m.Arguments)
		}
		if !f.handle(m) {
			return
		}
	}
}

func (f *fakeDAP) send(m *dap.Message) {
	f.mu.Lock()
	f.seq++
	m.Seq = f.seq
	f.mu.Unlock()
	_ = f.w.Write(m)
}

func (f *fakeDAP) respond(req *dap.Message, ok bool, msg string, body any) {
	r := &dap.Message{Type: "response", RequestSeq: req.Seq, Command: req.Command, Success: dap.Bool(ok), Message: msg}
	if body != nil {
		r.Body, _ = json.Marshal(body)
	}
	f.send(r)
}

func (f *fakeDAP) event(name string, body any) {
	m := &dap.Message{Type: "event", Event: name}
	if body != nil {
		m.Body, _ = json.Marshal(body)
	}
	f.send(m)
}

func (f *fakeDAP) stopped(reason string, hit []int) {
	f.mu.Lock()
	f.running = false
	f.mu.Unlock()
	f.event("stopped", map[string]any{"reason": reason, "threadId": 1, "allThreadsStopped": true, "hitBreakpointIds": hit})
}

// runOn continues the program: it stops at the next breakpoint line, or
// runs on.
func (f *fakeDAP) runOn() {
	time.Sleep(20 * time.Millisecond)
	if f.mode == "exit" {
		f.event("exited", map[string]any{"exitCode": 0})
		f.event("terminated", nil)
		return
	}
	f.mu.Lock()
	var lines []int
	for _, ls := range f.sources {
		lines = append(lines, ls...)
	}
	sort.Ints(lines)
	next := 0
	for _, l := range lines {
		if l > f.line {
			next = l
			break
		}
	}
	if next != 0 {
		f.line = next
	}
	f.mu.Unlock()
	if next != 0 {
		f.stopped("breakpoint", []int{next})
	}
}

func (f *fakeDAP) handle(m *dap.Message) bool {
	switch m.Command {
	case "initialize":
		f.respond(m, true, "", map[string]any{"supportsConfigurationDoneRequest": true,
			"exceptionBreakpointFilters": []map[string]any{{"filter": "panic"}, {"filter": "hardfault"}}})
	case "launch", "attach":
		if f.mode == "launchfail" {
			f.event("output", map[string]any{"category": "console", "output": "main.go:3:2: undefined: x\n"})
			f.respond(m, false, "build failed", nil)
			return true
		}
		var args struct {
			StopOnEntry bool `json:"stopOnEntry"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		f.launch, f.stopEntry = m, args.StopOnEntry
		f.event("output", map[string]any{"category": "console", "output": "Building firmware...\nDebugger attached"})
		f.event("output", map[string]any{"category": "console", "output": ": the program is running.\n"})
		f.event("initialized", nil)
	case "configurationDone":
		f.respond(m, true, "", nil)
		if f.launch != nil {
			f.respond(f.launch, true, "", nil)
			f.launch = nil
		}
		if f.stopEntry {
			f.stopped("entry", nil)
		} else {
			f.mu.Lock()
			f.running = true
			f.mu.Unlock()
			go f.runOn()
		}
	case "setBreakpoints":
		var args struct {
			Source struct {
				Path string `json:"path"`
			} `json:"source"`
			Breakpoints []struct {
				Line int `json:"line"`
			} `json:"breakpoints"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		var lines []int
		var out []map[string]any
		for _, b := range args.Breakpoints {
			if b.Line == 99 {
				out = append(out, map[string]any{"verified": false, "message": "no code at line 99"})
				continue
			}
			lines = append(lines, b.Line)
			// Breakpoint ids are their lines, to check hitBreakpointIds.
			out = append(out, map[string]any{"id": b.Line, "verified": true, "line": b.Line})
		}
		f.mu.Lock()
		f.sources[args.Source.Path] = lines
		f.mu.Unlock()
		f.respond(m, true, "", map[string]any{"breakpoints": out})
	case "setFunctionBreakpoints", "setInstructionBreakpoints":
		var args struct {
			Breakpoints []json.RawMessage `json:"breakpoints"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		out := []map[string]any{}
		for range args.Breakpoints {
			f.mu.Lock()
			f.nextID++
			id := 1000 + f.nextID
			f.mu.Unlock()
			out = append(out, map[string]any{"id": id, "verified": true})
		}
		f.respond(m, true, "", map[string]any{"breakpoints": out})
	case "setExceptionBreakpoints":
		f.respond(m, true, "", nil)
	case "threads":
		f.respond(m, true, "", map[string]any{"threads": []map[string]any{{"id": 1, "name": "goroutine 1 (main)"}, {"id": 2, "name": "goroutine 2 (worker)"}}})
	case "stackTrace":
		var args struct {
			Levels int `json:"levels"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		f.mu.Lock()
		line := f.line
		f.mu.Unlock()
		frames := []map[string]any{
			{"id": 1, "name": "main.loop", "line": line, "source": map[string]any{"path": "/p/main.go"}, "instructionPointerReference": "0x100"},
			{"id": 2, "name": "main.main", "line": 30, "source": map[string]any{"path": "/p/main.go"}, "instructionPointerReference": "0x200"},
			{"id": 3, "name": "runtime.main", "line": 5, "source": map[string]any{"path": "/r/proc.go"}, "instructionPointerReference": "0x300"},
		}
		if args.Levels > 0 && args.Levels < len(frames) {
			frames = frames[:args.Levels]
		}
		f.respond(m, true, "", map[string]any{"stackFrames": frames, "totalFrames": 3})
	case "continue":
		f.mu.Lock()
		f.running = true
		f.mu.Unlock()
		f.respond(m, true, "", map[string]any{"allThreadsContinued": true})
		go f.runOn()
	case "pause":
		f.respond(m, true, "", nil)
		f.mu.Lock()
		running := f.running
		f.mu.Unlock()
		if running {
			f.stopped("pause", nil)
		}
	case "next", "stepIn", "stepOut":
		f.mu.Lock()
		f.running = true
		f.mu.Unlock()
		f.respond(m, true, "", nil)
		if f.mode != "stephang" {
			f.mu.Lock()
			f.line++
			f.mu.Unlock()
			f.stopped("step", nil)
		}
	case "sigo/reset":
		var args struct {
			Halt bool `json:"halt"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		f.mu.Lock()
		f.line = 1
		f.mu.Unlock()
		f.respond(m, true, "", nil)
		if args.Halt {
			f.stopped("entry", nil)
		} else {
			f.mu.Lock()
			f.running = true
			f.mu.Unlock()
		}
	case "exceptionInfo":
		f.respond(m, true, "", map[string]any{"exceptionId": "panic", "description": "panic: boom", "breakMode": "always"})
	case "disconnect":
		f.respond(m, true, "", nil)
		f.event("terminated", nil)
		return false
	default:
		f.respond(m, false, "unsupported", nil)
	}
	return true
}
