package mcpserver

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// fakeFunctionFile is where the fake places function breakpoints, on line
// 12.
const fakeFunctionFile = "/src/app/worker.go"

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
		backend := "jlink"
		if f.mode == "qemu" {
			backend = "qemu"
		}
		f.event("output", map[string]any{"category": "console", "output": "Debugging firmware.elf with " + backend + " on 127.0.0.1:2331\n"})
		if f.mode == "mismatch" {
			f.event("output", map[string]any{"category": "stderr", "output": dap.ImageMismatchWarning + "firmware.elf: its code at 0x8000000 differs from the image's.\n"})
		}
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
			bp := map[string]any{"id": id, "verified": true}
			if m.Command == "setFunctionBreakpoints" {
				// GDB says where it placed a function breakpoint.
				bp["source"] = map[string]any{"path": fakeFunctionFile}
				bp["line"] = 12
			}
			out = append(out, bp)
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
	case "evaluate":
		var args struct {
			Expression string `json:"expression"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		switch args.Expression {
		case "p":
			f.respond(m, true, "", map[string]any{"result": "main.point{...}", "type": "main.point", "variablesReference": 100})
		case "nums":
			f.respond(m, true, "", map[string]any{"result": "[]int len 30", "type": "[]int", "variablesReference": 200, "indexedVariables": 30})
		case "n":
			f.respond(m, true, "", map[string]any{"result": "5", "type": "int"})
		default:
			f.respond(m, false, fmt.Sprintf("No symbol \"%s\" in current context.", args.Expression), nil)
		}
	case "scopes":
		f.respond(m, true, "", map[string]any{"scopes": []map[string]any{
			{"name": "Locals", "presentationHint": "locals", "variablesReference": 300},
			{"name": "Registers", "presentationHint": "registers", "variablesReference": 301},
		}})
	case "variables":
		var args struct {
			Ref   int `json:"variablesReference"`
			Start int `json:"start"`
			Count int `json:"count"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		var vars []map[string]any
		switch args.Ref {
		case 100:
			vars = []map[string]any{{"name": "x", "value": "1", "type": "int"}, {"name": "y", "value": "2", "type": "int"},
				{"name": "next", "value": "*main.point", "type": "*main.point", "variablesReference": 101}}
		case 101:
			vars = []map[string]any{{"name": "x", "value": "3", "type": "int"}, {"name": "next", "value": "nil", "type": "*main.point", "variablesReference": 102}}
		case 102:
			vars = []map[string]any{}
		case 200:
			n := 30
			if args.Count > 0 {
				n = args.Count
			}
			for i := args.Start; i < args.Start+n && i < 30; i++ {
				vars = append(vars, map[string]any{"name": fmt.Sprintf("[%d]", i), "value": fmt.Sprint(i * i), "type": "int"})
			}
		case 300:
			vars = []map[string]any{{"name": "n", "value": "5", "type": "int"}, {"name": "p", "value": "main.point{...}", "type": "main.point", "variablesReference": 100}}
		case 301:
			vars = []map[string]any{{"name": "pc", "value": "0x100"}}
		default:
			f.respond(m, false, "no such variables reference", nil)
			return true
		}
		f.respond(m, true, "", map[string]any{"variables": vars})
	case "sigo/goroutines":
		f.respond(m, true, "", map[string]any{"goroutines": []map[string]any{
			{"id": 1, "threadId": 1, "function": "main.main", "state": "running", "current": true, "stackSize": 2048, "stackUsed": 300, "stackPeak": 512, "address": 536870912},
			{"id": 2, "threadId": 2, "function": "main.worker", "state": "blocked", "stackSize": 1024, "stackPeak": 128},
		}, "peaks": true})
	case "sigo/heap":
		f.respond(m, true, "", map[string]any{"regionStart": 0x20001000, "regionEnd": 0x20002000, "total": 4096, "used": 100, "free": 3996, "freeBlocks": 2})
	case "sigo/peripherals":
		f.respond(m, true, "", fakePeripherals)
	case "sigo/readRegisters":
		var args struct {
			Registers []struct {
				Address uint64 `json:"address"`
			} `json:"registers"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		var vals []map[string]any
		for _, r := range args.Registers {
			vals = append(vals, map[string]any{"address": r.Address, "value": r.Address&0xff + 1})
		}
		f.respond(m, true, "", map[string]any{"values": vals})
	case "sigo/symbols":
		f.respond(m, true, "", map[string]any{"symbols": []map[string]any{
			{"name": "example.com/app.counter", "address": 0x20000010, "size": 8, "kind": "object"},
			{"name": "example.com/app.table", "address": 0x20000100, "size": 40, "kind": "object"},
			{"name": "example.com/other.table", "address": 0x20000200, "size": 4, "kind": "object"},
		}})
	case "readMemory":
		var args struct {
			Ref   string `json:"memoryReference"`
			Count int    `json:"count"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		data := make([]byte, args.Count)
		for i := range data {
			data[i] = byte('A' + i%26)
		}
		data[0] = 0x01
		f.respond(m, true, "", map[string]any{"address": args.Ref, "data": base64.StdEncoding.EncodeToString(data)})
	case "sigo/fault":
		f.respond(m, true, "", map[string]any{"kind": "busfault", "arch": "cortex-m", "summary": "precise data bus error at 0xf0000000",
			"address": "0xf0000000", "pc": "0x71e", "location": map[string]any{"function": "main.poke", "file": "/p/main.go", "line": 11},
			"registers": map[string]any{"CFSR": "0x00008200"}})
	case "setExpression":
		var args struct {
			Expression string `json:"expression"`
			Value      string `json:"value"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		if args.Expression == "c" {
			f.respond(m, false, "cannot assign to a constant", nil)
			return true
		}
		f.respond(m, true, "", map[string]any{"value": args.Value, "type": "int"})
	case "sigo/writeRegister", "writeMemory":
		f.respond(m, true, "", nil)
	case "sigo/sizes":
		f.respond(m, true, "", map[string]any{"images": []map[string]any{{"path": "/p/firmware.elf", "primary": true, "report": map[string]any{
			"regions": []map[string]any{
				{"name": "FLASH", "origin": 0x08000000, "size": 0x10000, "nonVolatile": true},
				{"name": "RAM", "origin": 0x20000000, "size": 0x2000},
			}}}}})
	case "disconnect":
		f.respond(m, true, "", nil)
		// As GDB's DAP does.
		f.event("exited", map[string]any{"exitCode": 0})
		f.event("terminated", nil)
		return false
	default:
		f.respond(m, false, "unsupported", nil)
	}
	return true
}

var fakePeripherals = map[string]any{"cpu": "fake", "peripherals": []map[string]any{
	{"name": "GPIOA", "type": "GPIO", "base": 0x40000000, "description": "General-purpose I/O. Port A of the chip.", "registers": []map[string]any{
		{"name": "MODER", "address": 0x40000000, "size": 32, "access": "RW", "fields": []map[string]any{
			{"name": "MODE0", "offset": 0, "width": 2, "access": "RW", "enums": []map[string]any{{"name": "Input", "value": 0}, {"name": "Output", "value": 1}}},
			{"name": "MODE1", "offset": 2, "width": 2, "access": "RW"},
		}},
		{"name": "IDR", "address": 0x40000004, "size": 32, "access": "R", "fields": []map[string]any{{"name": "ID0", "offset": 0, "width": 1, "access": "R"}}},
		{"name": "ISR", "address": 0x40000008, "size": 32, "access": "R", "fields": []map[string]any{{"name": "FLAG", "offset": 0, "width": 1, "access": "RC"}}},
		{"name": "BSRR", "address": 0x4000000c, "size": 32, "access": "W", "fields": []map[string]any{}},
		{"name": "SR", "address": 0x40000010, "size": 32, "access": "RW", "fields": []map[string]any{
			{"name": "EN", "offset": 0, "width": 1, "access": "RW"},
			{"name": "PRESC", "offset": 1, "width": 3, "access": "RW"},
			{"name": "OVR", "offset": 4, "width": 1, "access": "RW1C"},
			{"name": "CLR", "offset": 8, "width": 1, "access": "RW0C"},
		}},
	}},
	{"name": "SCB", "type": "SCB", "base": 0xe000ed00, "core": true, "registers": []map[string]any{}},
}}
