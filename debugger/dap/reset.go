package dap

import (
	"encoding/json"
	"time"
)

// reset serves sigo/reset {halt}: reset the target through its GDB server,
// without building or programming it. With halt the target stays at its
// reset vector, reported to the IDE as a stop with reason "entry";
// otherwise it runs from reset (an IDE that was suspended resumes its
// session before asking). A running target is interrupted first, without
// telling the IDE.
func (p *Proxy) reset(m *Message) {
	var args struct {
		Halt bool `json:"halt"`
	}
	_ = json.Unmarshal(m.Arguments, &args)
	command := ""
	if p.backend != nil {
		command = p.backend.ResetCommand
	}
	if command == "" {
		p.respond(m, false, "this debug backend can't reset the target", nil)
		return
	}
	if !p.stopQuietly() {
		p.respond(m, false, "the target didn't stop for the reset", nil)
		return
	}
	p.releaseStep()
	p.mu.Lock()
	p.pausing = false
	p.exception = nil
	p.mu.Unlock()

	if out, ok := p.repl(command); !ok {
		p.respond(m, false, "resetting: "+out, nil)
		return
	}
	// GDB doesn't know the reset changed the registers and the threads:
	// flush its registers, and have it list the threads again, so the old
	// run's goroutines are gone.
	p.repl("maintenance flush register-cache")
	p.repl("info threads")
	// GDB's DAP layer keeps the frames and variables it handed out until
	// the target continues, which a reset doesn't: they'd be invalid.
	p.repl(forgetFrames)

	thread := p.firstThread()
	if args.Halt {
		p.respond(m, true, "", nil)
		p.sendEvent("stopped", map[string]any{
			"reason": "entry", "description": "Reset", "threadId": thread, "allThreadsStopped": true,
		})
		return
	}
	cont, _ := json.Marshal(map[string]any{"threadId": thread})
	p.setRunning(true)
	if r := p.call("continue", cont, 30*time.Second); r == nil || r.Success == nil || !*r.Success {
		p.setRunning(false)
		p.respond(m, false, "resuming after the reset: "+messageOf(r), nil)
		return
	}
	p.respond(m, true, "", nil)
}

// firstThread returns the id of GDB's first thread, or 1.
func (p *Proxy) firstThread() int {
	r := p.call("threads", nil, 10*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		return 1
	}
	var body struct {
		Threads []struct {
			ID int `json:"id"`
		} `json:"threads"`
	}
	if json.Unmarshal(r.Body, &body) != nil || len(body.Threads) == 0 {
		return 1
	}
	return body.Threads[0].ID
}

// forgetFrames clears what GDB's DAP layer cached of the stopped target
// (frame ids, scopes, variables) the way resuming it would. Each clearing
// function is called only if this GDB has it.
const forgetFrames = `python exec("import importlib\n` +
	`for m, f in (('gdb.dap.frames', '_clear_frame_ids'), ('gdb.dap.scopes', 'clear_scopes'), ('gdb.dap.varref', 'clear_vars'), ('gdb.dap.globalvars', 'clear')):\n` +
	` try:\n  getattr(importlib.import_module(m), f)(None)\n except Exception:\n  pass\n")`
