package middleware

import (
	"context"
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// Goroutine focus.
//
// GDB steps a thread on the assumption that threads it doesn't resume don't
// move. Goroutines do: when one GDB is stepping parks, and another hits a
// breakpoint meanwhile (the step's own step-resume breakpoint is in code
// every goroutine runs), GDB switches back to the stepped thread, finds its
// PC "advanced" to where it parked, and ends the step with a stray SIGTRAP
// somewhere in the scheduler.
//
// With a focus set ('monitor sigo focus <tid>'), GDB only sees the focused
// goroutine stop: when another goroutine stops at one of GDB's breakpoints,
// the middleware steps it over the breakpoint and resumes the target as GDB
// last did. Debuggers set the focus for the length of a step.

// breakpointSpec is a breakpoint GDB inserted: Z type and kind.
type breakpointSpec struct {
	typ  byte
	kind string
}

// trackBreakpoint records a Z0/Z1 insertion or z0/z1 removal upstream
// accepted.
func (h *Handler) trackBreakpoint(pkt, reply string) {
	if reply != "OK" || len(pkt) < 4 || (pkt[0] != 'Z' && pkt[0] != 'z') || (pkt[1] != '0' && pkt[1] != '1') || pkt[2] != ',' {
		return
	}
	addrHex, kind, _ := strings.Cut(pkt[3:], ",")
	if i := strings.IndexByte(kind, ';'); i >= 0 {
		kind = kind[:i] // drop conditions and commands
	}
	addr, err := strconv.ParseUint(addrHex, 16, 64)
	if err != nil {
		return
	}
	if h.breakpoints == nil {
		h.breakpoints = map[uint64]breakpointSpec{}
	}
	if pkt[0] == 'Z' {
		h.breakpoints[addr] = breakpointSpec{typ: pkt[1], kind: kind}
	} else {
		delete(h.breakpoints, addr)
	}
}

// noteResume records how the target was last resumed, to resume it the
// same way after stepping another goroutine over a breakpoint.
func (h *Handler) noteResume(upstreamPkt string) {
	h.lastResume = upstreamPkt
	h.resumeIsStep = upstreamPkt == "s" || strings.HasPrefix(upstreamPkt, "s") && isHexAddrSuffix(upstreamPkt[1:]) ||
		strings.HasPrefix(upstreamPkt, "vCont;s") || strings.HasPrefix(upstreamPkt, "vCont;S")
	h.interruptRequested = false
	h.afterReset = false
}

// monitorFocus handles 'monitor sigo focus <tid>|off'.
func (h *Handler) monitorFocus(ctx context.Context, args []string) (string, error) {
	if len(args) == 0 {
		if h.focusGAddr == 0 {
			return "No goroutine focus.\n", nil
		}
		return fmt.Sprintf("Focused on goroutine 0x%x.\n", h.focusGAddr), nil
	}
	if strings.EqualFold(args[0], "off") || args[0] == "0" {
		h.focusGAddr = 0
		return "", nil
	}
	tid, err := strconv.Atoi(args[0])
	if err != nil {
		return "", fmt.Errorf("focus: bad thread id %q", args[0])
	}
	if err := h.ensureSnapshot(ctx); err != nil {
		return "", err
	}
	g := h.byTID[tid]
	if g == nil || g.Addr == 0 {
		return "", fmt.Errorf("focus: no goroutine with thread id %d", tid)
	}
	h.focusGAddr = g.Addr
	return "", nil
}

// skipUnfocusedStop handles a stop reply while a focus is set. When another
// goroutine stopped at one of GDB's breakpoints, it steps that goroutine
// over the breakpoint and resumes the target; skipped is then true, unless
// the step itself ended the session, whose reply is returned to report.
func (h *Handler) skipUnfocusedStop(ctx context.Context, pkt string) (skipped bool, report string, err error) {
	if h.focusGAddr == 0 || h.interruptRequested || h.resumeIsStep || h.lastResume == "" ||
		len(pkt) < 3 || (pkt[0] != 'T' && pkt[0] != 'S') || pkt[1:3] != "05" {
		return false, "", nil
	}
	stoppedCore := h.stoppedCoreOf(pkt)
	if err := h.refreshSnapshot(ctx, stoppedCore); err != nil {
		return false, "", err
	}
	active := h.byTID[h.activeTID]
	if active == nil || active.Addr == 0 || active.Addr == h.focusGAddr {
		return false, "", nil
	}
	if !h.goroutineExists(h.focusGAddr) {
		// The focused goroutine is gone: nothing left to wait for.
		h.focusGAddr = 0
		return false, "", nil
	}
	pc, ok := h.readLiveCoreReg(ctx, stoppedCore, "pc")
	if !ok {
		return false, "", nil
	}
	bp, ok := h.breakpoints[pc]
	if !ok {
		// Not GDB's breakpoint (a fault, a bkpt instruction): report it.
		return false, "", nil
	}

	addr := strconv.FormatUint(pc, 16)
	if rep, err := h.callUpstreamString(ctx, fmt.Sprintf("z%c,%s,%s", bp.typ, addr, bp.kind)); err != nil || rep != "OK" {
		return false, "", err
	}
	step := "s"
	if len(h.hwTIDs) > 1 && stoppedCore < len(h.hwTIDs) {
		step = "vCont;s:" + h.hwTIDs[stoppedCore]
	}
	reply, err := h.callUpstreamStop(ctx, step)
	if err != nil {
		return false, "", err
	}
	if _, err := h.callUpstreamString(ctx, fmt.Sprintf("Z%c,%s,%s", bp.typ, addr, bp.kind)); err != nil {
		return false, "", err
	}
	if len(reply) == 0 || (reply[0] != 'T' && reply[0] != 'S') {
		// Exited (W/X) or an error: report it.
		return false, reply, nil
	}
	h.invalidateSnapshot()
	h.currentUpHgCore = -1
	if err := h.upstream.SendPacketString(h.lastResume); err != nil {
		return false, "", err
	}
	return true, "", nil
}

// callUpstreamStop sends a resume packet upstream and waits for its stop
// reply, passing console output on to GDB.
func (h *Handler) callUpstreamStop(ctx context.Context, pkt string) (string, error) {
	if err := h.upstream.SendPacketString(pkt); err != nil {
		return "", err
	}
	for {
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case uev := <-h.upCh:
			if uev.err != nil {
				return "", uev.err
			}
			if uev.ev.Kind != rsp.EventPacket {
				continue
			}
			if isConsoleOutputPacket(string(uev.ev.Payload)) {
				if err := h.client.SendPacket(uev.ev.Payload); err != nil {
					return "", err
				}
				continue
			}
			return string(uev.ev.Payload), nil
		}
	}
}

func (h *Handler) stoppedCoreOf(pkt string) int {
	if pkt[0] != 'T' {
		return 0
	}
	if hwTid := extractStopThreadField(pkt); hwTid != "" {
		for i, id := range h.hwTIDs {
			if strings.EqualFold(id, hwTid) {
				return i
			}
		}
	}
	return 0
}

func (h *Handler) goroutineExists(addr uint64) bool {
	for _, g := range h.goroutines {
		if g.Addr == addr {
			return true
		}
	}
	return false
}

// readLiveCoreReg reads a register of a core as it is now.
func (h *Handler) readLiveCoreReg(ctx context.Context, core int, name string) (uint64, bool) {
	_ = h.selectUpstreamCore(ctx, core)
	gBytes, err := h.fetchLiveGBytes(ctx)
	if err != nil {
		return 0, false
	}
	for _, r := range h.effectiveRegMap().ordered {
		if !strings.EqualFold(r.Name, name) || r.GOffset < 0 || r.GOffset+r.ByteSize > len(gBytes) {
			continue
		}
		switch r.ByteSize {
		case 8:
			return binary.LittleEndian.Uint64(gBytes[r.GOffset:]), true
		case 4:
			return uint64(binary.LittleEndian.Uint32(gBytes[r.GOffset:])), true
		}
	}
	return 0, false
}
