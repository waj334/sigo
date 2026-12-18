package dap

import (
	"encoding/json"
	"errors"
	"strconv"
	"strings"
)

// The proxy's own requests for an IDE's goroutine and heap view, served by
// the goroutine middleware of 'sigoc gdb' through GDB's monitor command:
//
//   - sigo/goroutines: {goroutines: [{id, threadId, address, function,
//     state, idle, current, core, pinned, stackBase, stackSize, stackUsed,
//     stackPeak, pc, location}], peaks, message}. id is the middleware's
//     (GDB's "Thread N"), threadId the goroutine's DAP thread id. stackUsed
//     is absent where a goroutine's stack pointer isn't known (its core runs
//     an interrupt handler). stackPeak is its stack's high-water mark (the
//     deepest it has been written), or its use now if more; peaks is false
//     when no goroutine's stack could be read.
//   - sigo/heap: {regionStart, regionEnd, total, used, arena, free,
//     freeBlocks, message}.
//   - sigo/resetStackPeaks: zeroes each stack below its stack pointer, so
//     peaks count from now on.
//
// The target must be stopped.

// handleRuntimeRequest serves the requests above; it reports whether m was
// one of them.
func (p *Proxy) handleRuntimeRequest(m *Message) bool {
	var command string
	switch m.Command {
	case "sigo/goroutines":
		command = "monitor sigo goroutines json"
	case "sigo/heap":
		command = "monitor sigo heap json"
	case "sigo/resetStackPeaks":
		command = "monitor sigo stacks reset"
	default:
		return false
	}
	go func() {
		out, ok := p.repl(command)
		if !ok {
			p.respond(m, false, strings.TrimSpace(out), nil)
			return
		}
		if m.Command == "sigo/resetStackPeaks" {
			p.respond(m, true, "", nil)
			return
		}
		body, err := lastJSONLine(out)
		if err != nil {
			p.respond(m, false, "the goroutine middleware didn't answer: "+strings.TrimSpace(out), nil)
			return
		}
		if m.Command == "sigo/goroutines" {
			body = p.addThreadIDs(body)
		}
		p.respond(m, true, "", body)
	}()
	return true
}

// threadNumbers asks GDB, after it updates its thread list, for each
// thread's DAP id (its global number) by its target id.
const threadNumbers = `python import json; gdb.execute("info threads", to_string=True); ` +
	`print(json.dumps({str(t.ptid[1]): t.global_num for t in gdb.selected_inferior().threads()}))`

// addThreadIDs adds each goroutine's DAP thread id to a sigo/goroutines
// report, where GDB knows the thread.
func (p *Proxy) addThreadIDs(report json.RawMessage) json.RawMessage {
	out, ok := p.repl(threadNumbers)
	if !ok {
		return report
	}
	var numbers map[string]int
	if line, err := lastJSONLine(out); err != nil || json.Unmarshal(line, &numbers) != nil {
		return report
	}
	var r map[string]any
	if json.Unmarshal(report, &r) != nil {
		return report
	}
	goroutines, _ := r["goroutines"].([]any)
	for _, g := range goroutines {
		g, _ := g.(map[string]any)
		if id, ok := g["id"].(float64); ok {
			if n, ok := numbers[strconv.Itoa(int(id))]; ok {
				g["threadId"] = n
			}
		}
	}
	b, err := json.Marshal(r)
	if err != nil {
		return report
	}
	return b
}

// lastJSONLine finds the JSON object a monitor command printed, after any
// other output of GDB's.
func lastJSONLine(out string) (json.RawMessage, error) {
	lines := strings.Split(strings.TrimSpace(out), "\n")
	var err error
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var v map[string]any
		if err = json.Unmarshal([]byte(line), &v); err == nil {
			return json.RawMessage(line), nil
		}
	}
	if err == nil {
		err = errNoJSON
	}
	return nil, err
}

var errNoJSON = errors.New("no JSON in the output")
