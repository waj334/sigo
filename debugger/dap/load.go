package dap

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// trailingNumber is the number GDB's show commands end with ("... is 2.").
var trailingNumber = regexp.MustCompile(`(\d+)\.?\s*$`)

// loadTimeout bounds programming the image through the GDB server.
const loadTimeout = 5 * time.Minute

// loadImage programs the image through the GDB server, once GDB has
// attached (Backend.Load): reset and halt, load, and reset again so the
// target starts from the new image's reset vector. It reports progress
// and failure in the debug console; false means the target isn't running
// the image.
func (p *Proxy) loadImage(b *Backend) bool {
	p.Output("console", fmt.Sprintf("Programming device (%s) through the debugger's connection...\n", filepath.Base(b.ELF)))
	if b.ResetCommand != "" {
		p.repl(b.ResetCommand)
	}
	// A server may program flash after the writes, answering the next
	// packet once it's done (J-Link): GDB's 2-second default would give up
	// on it, retry, and take the late answer for the next request's.
	restore := "2"
	if cur, ok := p.repl("show remotetimeout"); ok {
		if m := trailingNumber.FindStringSubmatch(cur); m != nil {
			restore = m[1]
		}
	}
	p.repl(fmt.Sprintf("set remotetimeout %d", int(loadTimeout.Seconds())))
	defer p.repl("set remotetimeout " + restore)
	start := time.Now()
	out, ok := p.replTimeout("load", loadTimeout)
	if !ok && strings.Contains(out, "does not support flash") {
		// The memory map marks flash, but the server programs it from plain
		// memory writes (J-Link), not GDB's vFlash packets: load with the
		// map set aside (one read-write region over everything), then
		// restore it.
		// "delete mem" first: defining a region starts from a copy of the
		// target's map, which would overlap it.
		p.repl("delete mem")
		if _, mok := p.repl("mem 0 0 rw"); mok {
			out, ok = p.replTimeout("load", loadTimeout)
			p.repl("mem auto")
		}
	}
	if out = strings.TrimSpace(out); out != "" {
		p.Output("console", out+"\n")
	}
	if !ok {
		p.Output("stderr", "Programming failed: the target isn't running "+filepath.Base(b.ELF)+".\n")
		return false
	}
	if b.ResetCommand != "" {
		p.repl(b.ResetCommand)
	}
	if b.Loaded != nil {
		b.Loaded()
	}
	// GDB doesn't know the reset changed the registers.
	p.repl("maintenance flush register-cache")
	p.Output("console", fmt.Sprintf("Programmed in %.1fs.\n", time.Since(start).Seconds()))
	return true
}
