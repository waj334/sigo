package middleware

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// ErrTargetLost is returned by ServeSession when the upstream probe has lost
// communication with the target (e.g. J-Link returning 0xFFFFFFFF for every
// core register while failing memory reads) and leaves the TCP connection open.
var ErrTargetLost = errors.New("target connection lost")

// haltRetryDelay is the pause between 'monitor halt' retries when J-Link
// answers a stop reply while the CPU is still running (all regs 0xDEADBEEF).
var haltRetryDelay = 50 * time.Millisecond

const (
	maxGoroutinesWalk = 256
	maxHeapFreeWalk   = 4096
	maxCoresSupported = 16
	defaultStackSize  = 2048
)

// GoroutineStateName converts runtime.goroutineState to a human-readable label.
func GoroutineStateName(state uint8) string {
	switch state {
	case 0:
		return "Not started"
	case 1:
		return "Ready"
	case 2:
		return "Running"
	case 3:
		return "Panicking"
	case 4:
		return "Recovered"
	case 5:
		return "Parked"
	case 6:
		return "Exiting"
	default:
		return fmt.Sprintf("State(%d)", state)
	}
}

// GoroutineInfo holds one goroutine (or pre-scheduler boot thread) exposed as a
// GDB thread.
type GoroutineInfo struct {
	TID       int
	Addr      uint64 // 0 for pre-scheduler fallback thread
	StackTop  uint64
	FuncAddr  uint64
	FuncName  string
	StackBase uint64
	StackSize uint64
	StackUsed uint64
	// SPValid is set when StackUsed comes from a stack pointer known to be
	// the goroutine's own: its saved one when it isn't running, or its
	// core's live one when that lies inside its stack. Not set for a
	// running goroutine whose core is on another stack (an interrupt, a
	// context switch), where the saved one may be stale.
	SPValid    bool
	State      uint8
	ActiveCore int8
	PinnedCore int8
	IsLive     bool
	LiveCore   int
	IsIdle     bool
	Frame      *SavedFrame
}

type rxEvent struct {
	ev  rsp.Event
	err error
}

// Handler implements forward.SessionHandler with SiGo goroutine awareness,
// saved context frame decoding, target memory-map synthesis, and `monitor sigo`
// commands.
type Handler struct {
	syms *Symbols

	// ResumeOnDetach resumes the target with the upstream's 'monitor
	// resume' before passing GDB's detach on: upstream OpenOCD answers a
	// detach without resuming, leaving a target stopped at a breakpoint
	// halted after the session ends.
	ResumeOnDetach bool

	// OnTargetLost, if set, is called before ServeSession exits with
	// ErrTargetLost when the probe has lost communication with the target.
	OnTargetLost func(reason string)

	client   *rsp.Conn
	upstream *rsp.Conn
	clientCh chan rxEvent
	upCh     chan rxEvent

	// Upstream capabilities discovered during qSupported.
	upSupportsNoAck     bool
	upSupportsFeatures  bool
	upSupportsMemoryMap bool
	// The upstream's memory map with the regions it lacks added, fetched
	// once (see mergedUpstreamMemoryMap).
	memMapXML string

	// Reassembled qXfer:features:read XML documents keyed by annex name.
	annexPartial   map[string][]byte
	annexXML       map[string]string
	parsedRegMap   *RegMap
	lastLiveG      []byte
	lastLiveGFresh bool
	memReadFailed  bool

	// Hardware thread IDs reported by upstream (for SMP cores).
	hwTIDs          []string
	hwTIDsQueried   bool
	currentUpHgCore int

	// Session-persistent goroutine pointer -> stable positive GDB thread ID.
	tidByGAddr map[uint64]int
	nextTID    int

	// Current stop snapshot (invalidated on every resume/stop/reset).
	snapshotValid bool
	// afterReset is set from a monitor reset until the target resumes: RAM
	// still holds the old run's scheduler, so the only thread is the CPU.
	afterReset       bool
	goroutines       []*GoroutineInfo
	byTID            map[int]*GoroutineInfo
	activeTID        int
	selectedTID      int
	threadListCursor int

	// Goroutine focus (see focus.go).
	focusGAddr         uint64
	breakpoints        map[uint64]breakpointSpec
	lastResume         string
	resumeIsStep       bool
	interruptRequested bool
}

// NewHandler creates a per-session RSP middleware handler backed by syms.
func NewHandler(syms *Symbols) *Handler {
	return &Handler{
		syms:            syms,
		annexPartial:    make(map[string][]byte),
		annexXML:        make(map[string]string),
		tidByGAddr:      make(map[uint64]int),
		nextTID:         1,
		activeTID:       1,
		selectedTID:     1,
		currentUpHgCore: -1,
	}
}

// ServeSession runs the RSP middleware state machine between client and upstream.
func (h *Handler) ServeSession(ctx context.Context, client, upstream *rsp.Conn) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	h.client = client
	h.upstream = upstream
	h.clientCh = make(chan rxEvent, 8)
	h.upCh = make(chan rxEvent, 8)

	go pumpConn(ctx, client, h.clientCh)
	go pumpConn(ctx, upstream, h.upCh)

	running := false

	for {
		if running {
			select {
			case <-ctx.Done():
				return ctx.Err()

			case cev := <-h.clientCh:
				if cev.err != nil {
					if isCleanClose(cev.err) {
						return nil
					}
					return cev.err
				}
				switch cev.ev.Kind {
				case rsp.EventInterrupt:
					h.interruptRequested = true
					if err := h.upstream.SendInterrupt(); err != nil {
						return err
					}
				case rsp.EventPacket:
					// Semihosting File-I/O responses ($F...), detach ($D), or kill ($k).
					if err := h.upstream.SendPacket(cev.ev.Payload); err != nil {
						return err
					}
				}

			case uev := <-h.upCh:
				if uev.err != nil {
					if isCleanClose(uev.err) {
						return nil
					}
					return uev.err
				}
				if uev.ev.Kind == rsp.EventInterrupt {
					continue
				}
				pkt := string(uev.ev.Payload)
				if isConsoleOutputPacket(pkt) || strings.HasPrefix(pkt, "F") {
					// Console output or File-I/O request: target is still running.
					if err := h.client.SendPacket(uev.ev.Payload); err != nil {
						return err
					}
					continue
				}

				// Target stopped or exited.
				skipped, report, err := h.skipUnfocusedStop(ctx, pkt)
				if err != nil {
					return err
				}
				if skipped {
					continue
				}
				if report != "" {
					pkt = report
				}
				running = false
				rewritten, err := h.onTargetStopReply(ctx, pkt)
				if err != nil {
					return err
				}
				if err := h.client.SendPacketString(rewritten); err != nil {
					return err
				}
			}
			continue
		}

		// Halted state: process synchronous GDB client commands.
		select {
		case <-ctx.Done():
			return ctx.Err()

		case uev := <-h.upCh:
			if uev.err != nil {
				if isCleanClose(uev.err) {
					return nil
				}
				return uev.err
			}
			// Forward any late asynchronous console output packet.
			if uev.ev.Kind == rsp.EventPacket && isConsoleOutputPacket(string(uev.ev.Payload)) {
				if err := h.client.SendPacket(uev.ev.Payload); err != nil {
					return err
				}
			}

		case cev := <-h.clientCh:
			if cev.err != nil {
				if isCleanClose(cev.err) {
					return nil
				}
				return cev.err
			}
			if cev.ev.Kind == rsp.EventInterrupt {
				// Target is already halted; ignore stray Ctrl-C so it isn't
				// queued into upstream's input buffer for the next resume.
				continue
			}
			resumed, err := h.handleHaltedPacket(ctx, cev.ev.Payload)
			if err != nil {
				return err
			}
			if resumed {
				running = true
			}
		}
	}
}

func pumpConn(ctx context.Context, c *rsp.Conn, dst chan<- rxEvent) {
	for {
		ev, err := c.ReadEvent()
		select {
		case dst <- rxEvent{ev: ev, err: err}:
		case <-ctx.Done():
			return
		}
		if err != nil {
			return
		}
	}
}

func isCleanClose(err error) bool {
	return errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed)
}

func isConsoleOutputPacket(pkt string) bool {
	// A bare "O" is output with no text; OpenOCD sends one while running.
	// Taking it for a stop reply would drop the real stop that follows.
	if len(pkt) < 1 || pkt[0] != 'O' || (len(pkt)-1)%2 != 0 {
		return false
	}
	for i := 1; i < len(pkt); i++ {
		c := pkt[i]
		isHex := (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
		if !isHex {
			return false
		}
	}
	return true
}

func (h *Handler) invalidateSnapshot() {
	h.snapshotValid = false
	h.goroutines = nil
	h.byTID = nil
	h.threadListCursor = 0
	h.lastLiveGFresh = false
	h.memReadFailed = false
}

func (h *Handler) callUpstream(ctx context.Context, payload []byte, streamConsoleToClient bool) ([]byte, error) {
	if err := h.upstream.SendPacket(payload); err != nil {
		return nil, err
	}
	for {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case uev := <-h.upCh:
			if uev.err != nil {
				return nil, uev.err
			}
			if uev.ev.Kind != rsp.EventPacket {
				continue
			}
			if streamConsoleToClient && isConsoleOutputPacket(string(uev.ev.Payload)) {
				if err := h.client.SendPacket(uev.ev.Payload); err != nil {
					return nil, err
				}
				continue
			}
			return uev.ev.Payload, nil
		}
	}
}

func (h *Handler) callUpstreamString(ctx context.Context, cmd string) (string, error) {
	rep, err := h.callUpstream(ctx, []byte(cmd), false)
	if err != nil {
		return "", err
	}
	return string(rep), nil
}

func (h *Handler) handleHaltedPacket(ctx context.Context, raw []byte) (resumed bool, err error) {
	pkt := string(raw)

	switch {
	case pkt == "qSupported" || strings.HasPrefix(pkt, "qSupported:"):
		return false, h.handleQSupported(ctx, pkt)

	case pkt == "QStartNoAckMode":
		return false, h.handleStartNoAck(ctx)

	case strings.HasPrefix(pkt, "qXfer:features:read:"):
		return false, h.handleQXferFeatures(ctx, pkt)

	case strings.HasPrefix(pkt, "qXfer:memory-map:read:"):
		return false, h.handleQXferMemoryMap(ctx, pkt)

	case pkt == "?":
		rep, err := h.callUpstreamString(ctx, "?")
		if err != nil {
			return false, err
		}
		rewritten, err := h.onTargetStopReply(ctx, rep)
		if err != nil {
			return false, err
		}
		return false, h.client.SendPacketString(rewritten)

	case pkt == "qfThreadInfo":
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		h.threadListCursor = 0
		return false, h.sendNextThreadInfoChunk()

	case pkt == "qsThreadInfo":
		return false, h.sendNextThreadInfoChunk()

	case pkt == "qC":
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		return false, h.client.SendPacketString(fmt.Sprintf("QC%x", h.activeTID))

	case strings.HasPrefix(pkt, "qThreadExtraInfo,"):
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		tidStr := strings.TrimPrefix(pkt, "qThreadExtraInfo,")
		tid, parseErr := parseTID(tidStr)
		info := "unknown"
		if parseErr == nil {
			if g := h.byTID[tid]; g != nil {
				info = formatGoroutineExtraInfo(g)
			}
		}
		return false, h.client.SendPacketString(rsp.EncodeHex([]byte(info)))

	case len(pkt) >= 2 && pkt[0] == 'T':
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		tid, parseErr := parseTID(pkt[1:])
		if parseErr == nil && h.byTID[tid] != nil {
			return false, h.client.SendPacketString("OK")
		}
		return false, h.client.SendPacketString("E01")

	case strings.HasPrefix(pkt, "Hg"):
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		tid, parseErr := parseTID(pkt[2:])
		if parseErr != nil || tid <= 0 {
			h.selectedTID = h.activeTID
		} else if h.byTID[tid] != nil {
			h.selectedTID = tid
		} else {
			return false, h.client.SendPacketString("E01")
		}
		if g := h.byTID[h.selectedTID]; g != nil && g.IsLive {
			_ = h.selectUpstreamCore(ctx, g.LiveCore)
		}
		return false, h.client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "Hc"):
		return false, h.client.SendPacketString("OK")

	case pkt == "g":
		return false, h.handleReadAllRegs(ctx)

	case len(pkt) >= 2 && pkt[0] == 'p':
		return false, h.handleReadSingleReg(ctx, pkt[1:])

	case len(pkt) >= 3 && pkt[0] == 'P' && strings.Contains(pkt, "="):
		return false, h.handleWriteSingleReg(ctx, pkt[1:])

	case len(pkt) >= 2 && pkt[0] == 'G':
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		if g := h.byTID[h.selectedTID]; g != nil && !g.IsLive {
			return false, h.client.SendPacketString("E01")
		}
		rep, err := h.callUpstream(ctx, raw, false)
		if err != nil {
			return false, err
		}
		return false, h.client.SendPacket(rep)

	case strings.HasPrefix(pkt, "qRcmd,"):
		return false, h.handleQRcmd(ctx, pkt)

	case pkt == "vCont?":
		rep, err := h.callUpstream(ctx, raw, false)
		if err != nil {
			return false, err
		}
		return false, h.client.SendPacket(rep)

	case strings.HasPrefix(pkt, "vCont;"):
		if err := h.ensureSnapshot(ctx); err != nil {
			return false, err
		}
		translated := h.translateVCont(pkt)
		h.noteResume(translated)
		h.invalidateSnapshot()
		if err := h.upstream.SendPacketString(translated); err != nil {
			return false, err
		}
		return true, nil

	case pkt == "c" || strings.HasPrefix(pkt, "c") && isHexAddrSuffix(pkt[1:]) ||
		strings.HasPrefix(pkt, "C") ||
		pkt == "s" || strings.HasPrefix(pkt, "s") && isHexAddrSuffix(pkt[1:]) ||
		strings.HasPrefix(pkt, "S") ||
		strings.HasPrefix(pkt, "vRun"):
		h.noteResume(pkt)
		h.invalidateSnapshot()
		if err := h.upstream.SendPacket(raw); err != nil {
			return false, err
		}
		return true, nil

	case pkt == "k":
		h.invalidateSnapshot()
		_ = h.upstream.SendPacket(raw)
		return false, nil

	case pkt == "D" || strings.HasPrefix(pkt, "D;"):
		h.focusGAddr = 0
		h.invalidateSnapshot()
		if h.ResumeOnDetach {
			// The reply (OK, or an error when it's already running) and
			// any console output don't matter.
			_, _ = h.callUpstream(ctx, []byte("qRcmd,"+hex.EncodeToString([]byte("resume"))), false)
		}
		rep, err := h.callUpstream(ctx, raw, false)
		if err != nil {
			return false, err
		}
		return false, h.client.SendPacket(rep)

	default:
		// Invalidate cached snapshot if GDB writes memory or finishes flashing.
		if strings.HasPrefix(pkt, "M") || strings.HasPrefix(pkt, "X") ||
			strings.HasPrefix(pkt, "vFlashDone") || strings.HasPrefix(pkt, "R") {
			h.invalidateSnapshot()
		}
		if strings.HasPrefix(pkt, "R") {
			h.afterReset = true
		}
		streamConsole := strings.HasPrefix(pkt, "vFlash")
		rep, err := h.callUpstream(ctx, raw, streamConsole)
		if err != nil {
			return false, err
		}
		h.trackBreakpoint(pkt, string(rep))
		return false, h.client.SendPacket(rep)
	}
}

func isHexAddrSuffix(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func (h *Handler) handleQSupported(ctx context.Context, pkt string) error {
	// Strip multiprocess+ and QNonStop+ from client's qSupported so upstream
	// and client both operate in flat-hex-TID all-stop mode.
	upCmd := stripQSupportedFeatures(pkt, "multiprocess", "QNonStop")
	rep, err := h.callUpstreamString(ctx, upCmd)
	if err != nil {
		return err
	}

	parts := splitSemicolonNonEmpty(rep)
	filtered := make([]string, 0, len(parts)+3)
	hasNoAck := false
	for _, p := range parts {
		switch {
		case strings.HasPrefix(p, "multiprocess"), strings.HasPrefix(p, "QNonStop"):
			continue
		case strings.HasPrefix(p, "binary-upload"):
			// GDB 16+ reads memory with binary x packets when offered. J-Link
			// (V9.58) has answered a read in just-programmed flash with more
			// bytes than asked, which fails GDB's command ("Received too much
			// data from the target"): hex m packets it answers right.
			continue
		case strings.HasPrefix(p, "qXfer:threads:read"):
			// The thread list is the goroutines, served from qfThreadInfo.
			// GDB prefers qXfer:threads:read, which would list the upstream's
			// cores (OpenOCD's hwthread or FreeRTOS view) instead.
			continue
		case p == "QStartNoAckMode+":
			h.upSupportsNoAck = true
			hasNoAck = true
		case p == "qXfer:features:read+":
			h.upSupportsFeatures = true
		case p == "qXfer:memory-map:read+":
			h.upSupportsMemoryMap = true
		}
		filtered = append(filtered, p)
	}

	if !hasNoAck {
		filtered = append(filtered, "QStartNoAckMode+")
	}
	if !h.upSupportsFeatures && h.syms != nil && SynthesizeTargetXML(h.syms.TargetMeta) != "" {
		filtered = append(filtered, "qXfer:features:read+")
	}
	if !h.upSupportsMemoryMap && h.syms != nil && SynthesizeMemoryMapXML(h.syms.TargetMeta) != "" {
		filtered = append(filtered, "qXfer:memory-map:read+")
	}

	return h.client.SendPacketString(strings.Join(filtered, ";"))
}

func stripQSupportedFeatures(pkt string, prefixes ...string) string {
	head, rest, hasColon := strings.Cut(pkt, ":")
	if !hasColon {
		return pkt
	}
	items := splitSemicolonNonEmpty(rest)
	kept := items[:0]
	for _, it := range items {
		drop := false
		for _, pre := range prefixes {
			if strings.HasPrefix(it, pre) {
				drop = true
				break
			}
		}
		if !drop {
			kept = append(kept, it)
		}
	}
	if len(kept) == 0 {
		return head
	}
	return head + ":" + strings.Join(kept, ";")
}

func splitSemicolonNonEmpty(s string) []string {
	if s == "" {
		return nil
	}
	raw := strings.Split(s, ";")
	out := make([]string, 0, len(raw))
	for _, r := range raw {
		if r != "" {
			out = append(out, r)
		}
	}
	return out
}

func (h *Handler) handleStartNoAck(ctx context.Context) error {
	if h.upSupportsNoAck && !h.upstream.NoAck() {
		rep, err := h.callUpstreamString(ctx, "QStartNoAckMode")
		if err != nil {
			return err
		}
		if rep == "OK" {
			h.upstream.SetNoAck(true)
		}
	}
	if err := h.client.SendPacketString("OK"); err != nil {
		return err
	}
	h.client.SetNoAck(true)
	return nil
}

func (h *Handler) handleQXferFeatures(ctx context.Context, pkt string) error {
	// Format: qXfer:features:read:<annex>:<offset>,<length>
	rest := strings.TrimPrefix(pkt, "qXfer:features:read:")
	annex, rangeSpec, ok := strings.Cut(rest, ":")
	if !ok {
		return h.client.SendPacketString("E01")
	}
	off, length, err := parseQXferRange(rangeSpec)
	if err != nil {
		return h.client.SendPacketString("E01")
	}

	if !h.upSupportsFeatures {
		if annex != "target.xml" || h.syms == nil {
			return h.client.SendPacketString("")
		}
		xmlStr := SynthesizeTargetXML(h.syms.TargetMeta)
		if xmlStr == "" {
			return h.client.SendPacketString("")
		}
		h.annexXML["target.xml"] = xmlStr
		h.parsedRegMap = ParseTargetXMLAnnexes(h.annexXML)
		return h.client.SendPacket(formatQXferSlice([]byte(xmlStr), off, length))
	}

	rep, err := h.callUpstream(ctx, []byte(pkt), false)
	if err != nil {
		return err
	}
	if len(rep) >= 1 && (rep[0] == 'm' || rep[0] == 'l') {
		chunk := rsp.UnescapeBinary(rep[1:])
		cur := h.annexPartial[annex]
		need := off + len(chunk)
		if need > len(cur) {
			grown := make([]byte, need)
			copy(grown, cur)
			cur = grown
		}
		copy(cur[off:], chunk)
		h.annexPartial[annex] = cur
		if rep[0] == 'l' {
			h.annexXML[annex] = string(cur)
			if rm := ParseTargetXMLAnnexes(h.annexXML); rm != nil {
				h.parsedRegMap = rm
			}
		}
	}
	return h.client.SendPacket(rep)
}

func (h *Handler) handleQXferMemoryMap(ctx context.Context, pkt string) error {
	rest := strings.TrimPrefix(pkt, "qXfer:memory-map:read::")
	off, length, err := parseQXferRange(rest)
	if h.upSupportsMemoryMap {
		if err != nil {
			rep, err := h.callUpstream(ctx, []byte(pkt), false)
			if err != nil {
				return err
			}
			return h.client.SendPacket(rep)
		}
		xmlStr, err := h.mergedUpstreamMemoryMap(ctx)
		if err != nil {
			return err
		}
		if xmlStr == "" {
			return h.client.SendPacketString("E01")
		}
		return h.client.SendPacket(formatQXferSlice([]byte(xmlStr), off, length))
	}
	if err != nil || h.syms == nil {
		return h.client.SendPacketString("")
	}
	xmlStr := SynthesizeMemoryMapXML(h.syms.TargetMeta)
	if xmlStr == "" {
		return h.client.SendPacketString("")
	}
	return h.client.SendPacket(formatQXferSlice([]byte(xmlStr), off, length))
}

func parseQXferRange(spec string) (int, int, error) {
	offStr, lenStr, ok := strings.Cut(spec, ",")
	if !ok {
		return 0, 0, errors.New("invalid qXfer range")
	}
	off, err1 := strconv.ParseUint(offStr, 16, 32)
	length, err2 := strconv.ParseUint(lenStr, 16, 32)
	if err1 != nil || err2 != nil {
		return 0, 0, errors.New("invalid qXfer hex range")
	}
	return int(off), int(length), nil
}

func formatQXferSlice(data []byte, off, length int) []byte {
	if off >= len(data) {
		return []byte{'l'}
	}
	end := off + length
	prefix := byte('m')
	if end >= len(data) {
		end = len(data)
		prefix = 'l'
	}
	escaped := rsp.EscapeBinary(data[off:end])
	out := make([]byte, 1+len(escaped))
	out[0] = prefix
	copy(out[1:], escaped)
	return out
}

// ensureHardwareThreads learns the upstream's thread ids, the cores of a
// multi-core server, and learns them again when stopReply names a thread
// they lack: OpenOCD lists only the cores it has examined, and an ESP32-S3's
// second core can join after attach. Call it only while the target is halted.
func (h *Handler) ensureHardwareThreads(ctx context.Context, stopReply string) {
	if !h.hwTIDsQueried {
		h.hwTIDsQueried = true
		h.discoverUpstreamHardwareThreads(ctx)
		return
	}
	if len(stopReply) > 0 && stopReply[0] == 'T' {
		if tid := extractStopThreadField(stopReply); tid != "" && h.hwCoreOf(tid) < 0 {
			h.discoverUpstreamHardwareThreads(ctx)
		}
	}
}

func (h *Handler) discoverUpstreamHardwareThreads(ctx context.Context) {
	var tids []string
	rep, err := h.callUpstreamString(ctx, "qfThreadInfo")
	for err == nil && strings.HasPrefix(rep, "m") {
		for _, item := range strings.Split(rep[1:], ",") {
			item = strings.TrimSpace(item)
			if item != "" {
				tids = append(tids, item)
			}
		}
		rep, err = h.callUpstreamString(ctx, "qsThreadInfo")
	}
	h.hwTIDs = tids
}

// hwCoreOf is the core whose upstream thread id is tid, or -1. Ids compare
// as numbers: OpenOCD lists its hwthread cores zero-padded
// (0000000000000002) and names them in stop replies without (thread:2).
func (h *Handler) hwCoreOf(tid string) int {
	want, err := strconv.ParseUint(tid, 16, 64)
	for i, id := range h.hwTIDs {
		if strings.EqualFold(id, tid) {
			return i
		}
		if n, err2 := strconv.ParseUint(id, 16, 64); err == nil && err2 == nil && n == want {
			return i
		}
	}
	return -1
}

func (h *Handler) selectUpstreamCore(ctx context.Context, core int) error {
	if core < 0 || core >= len(h.hwTIDs) || len(h.hwTIDs) <= 1 {
		return nil
	}
	if h.currentUpHgCore == core {
		return nil
	}
	_, err := h.callUpstreamString(ctx, "Hg"+h.hwTIDs[core])
	if err == nil {
		h.currentUpHgCore = core
	}
	return err
}

func (h *Handler) onTargetStopReply(ctx context.Context, pkt string) (string, error) {
	h.invalidateSnapshot()
	h.currentUpHgCore = -1

	if len(pkt) < 3 || (pkt[0] != 'T' && pkt[0] != 'S') {
		return pkt, nil
	}

	// Detect which hardware core stopped if upstream reported `thread:<hwTid>;`.
	h.ensureHardwareThreads(ctx, pkt)
	stoppedCore := 0
	if pkt[0] == 'T' {
		if hwTid := extractStopThreadField(pkt); hwTid != "" {
			if i := h.hwCoreOf(hwTid); i >= 0 {
				stoppedCore = i
			}
		}
	}

	if err := h.refreshSnapshot(ctx, stoppedCore); err != nil {
		return pkt, err
	}
	if err := h.verifyStoppedTarget(ctx, stoppedCore); err != nil {
		return "", err
	}
	h.selectedTID = h.activeTID

	sig := pkt[1:3]
	if pkt[0] == 'S' {
		return fmt.Sprintf("T%sthread:%x;", sig, h.activeTID), nil
	}
	return rewriteStopThreadField(pkt, fmt.Sprintf("%x", h.activeTID)), nil
}

func extractStopThreadField(tPkt string) string {
	rest := tPkt[3:]
	for _, pair := range strings.Split(rest, ";") {
		k, v, ok := strings.Cut(pair, ":")
		if ok && k == "thread" {
			return v
		}
	}
	return ""
}

func rewriteStopThreadField(tPkt, newHexTID string) string {
	sig := tPkt[1:3]
	rest := tPkt[3:]
	var out strings.Builder
	fmt.Fprintf(&out, "T%sthread:%s;", sig, newHexTID)
	for _, pair := range strings.Split(rest, ";") {
		if pair == "" {
			continue
		}
		k, _, ok := strings.Cut(pair, ":")
		if ok && k == "thread" {
			continue
		}
		out.WriteString(pair)
		out.WriteByte(';')
	}
	return out.String()
}

func (h *Handler) sendNextThreadInfoChunk() error {
	if h.threadListCursor >= len(h.goroutines) {
		return h.client.SendPacketString("l")
	}
	const chunkCap = 32
	end := min(h.threadListCursor+chunkCap, len(h.goroutines))
	var b strings.Builder
	b.WriteByte('m')
	for i := h.threadListCursor; i < end; i++ {
		if i > h.threadListCursor {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, "%x", h.goroutines[i].TID)
	}
	h.threadListCursor = end
	return h.client.SendPacketString(b.String())
}

func (h *Handler) ensureSnapshot(ctx context.Context) error {
	if h.snapshotValid {
		return nil
	}
	return h.refreshSnapshot(ctx, 0)
}

func (h *Handler) assignTID(gAddr uint64) int {
	if tid, ok := h.tidByGAddr[gAddr]; ok {
		return tid
	}
	tid := h.nextTID
	h.nextTID++
	h.tidByGAddr[gAddr] = tid
	return tid
}

// coreCount is how many cores the firmware runs goroutines on: the
// runtime's _numCores, or the target record's count when the optimizer
// folded _numCores into its uses and dropped the symbol (an ESP32-S3 build),
// at most the runtime.cpus slots.
func (h *Handler) coreCount(ctx context.Context) int {
	numCores := 1
	if h.syms.NumCores != 0 {
		if v, err := h.readUintPtr(ctx, h.syms.NumCores); err == nil && v >= 1 && v <= maxCoresSupported {
			numCores = int(v)
		}
	} else if m := h.syms.TargetMeta; m != nil && m.NumCores >= 1 && m.NumCores <= maxCoresSupported {
		numCores = m.NumCores
	}
	if h.syms.CPUsByteSize > 0 && h.syms.CPUSlot.SlotSize > 0 {
		maxSlots := int(h.syms.CPUsByteSize) / h.syms.CPUSlot.SlotSize
		if maxSlots >= 1 && numCores > maxSlots {
			numCores = maxSlots
		}
	}
	return numCores
}

func (h *Handler) refreshSnapshot(ctx context.Context, stoppedCore int) error {
	h.goroutines = nil
	h.byTID = make(map[int]*GoroutineInfo)

	if h.syms == nil || !h.syms.HasGoroutineSymbols() || h.afterReset {
		h.setFallbackBootSnapshot()
		return nil
	}

	ptrSize := h.syms.PtrSize

	// A multi-core upstream (OpenOCD's hwthread view) reads memory and
	// registers through its current core. That is the core its stop reply
	// named, which need not be one that runs Go code: an ESP32-S3 built
	// without SMP parks its second core in ROM with the flash cache off, so
	// reads through it return zeros. Read through a core that runs goroutines.
	h.ensureHardwareThreads(ctx, "")
	_ = h.selectUpstreamCore(ctx, stoppedCore)
	numCores := h.coreCount(ctx)
	if stoppedCore >= numCores {
		stoppedCore = 0
		_ = h.selectUpstreamCore(ctx, stoppedCore)
	}

	var defaultStack uint64 = defaultStackSize
	if h.syms.GoroutineStackSize != 0 {
		if v, err := h.readUintPtr(ctx, h.syms.GoroutineStackSize); err == nil && v >= 256 && v <= 16*1024*1024 {
			defaultStack = v
		}
	}

	coreCurrent := make([]uint64, numCores)
	coreIdle := make([]uint64, numCores)
	anyCoreActive := false
	readErrors := 0
	if h.syms.CPUs != 0 {
		for c := 0; c < numCores; c++ {
			slotBase := h.syms.CPUs + uint64(c*h.syms.CPUSlot.SlotSize)
			if cur, err := h.readUintPtr(ctx, slotBase+uint64(h.syms.CPUSlot.CurrentGoroutine)); err == nil {
				if cur != 0 {
					coreCurrent[c] = cur
					anyCoreActive = true
				}
			} else {
				readErrors++
			}
			if idle, err := h.readUintPtr(ctx, slotBase+uint64(h.syms.CPUSlot.IdleGoroutine)); err == nil {
				coreIdle[c] = idle
			} else {
				readErrors++
			}
		}
	} else if h.syms.CurrentGoroutine != 0 {
		if cur, err := h.readUintPtr(ctx, h.syms.CurrentGoroutine); err == nil {
			if cur != 0 {
				coreCurrent[0] = cur
				anyCoreActive = true
			}
		} else {
			readErrors++
		}
	}

	// Before PendSV/StartScheduler switches into the first goroutine, the CPU is
	// still executing early startup code on MSP. Keep TID 1 bound to the live
	// boot context so registers match MSP and main still claims TID 1 once scheduled.
	if !anyCoreActive {
		h.memReadFailed = readErrors > 0
		h.setFallbackBootSnapshot()
		return nil
	}

	headAddr, err := h.readUintPtr(ctx, h.syms.HeadGoroutine)
	if err != nil {
		h.memReadFailed = true
		h.setFallbackBootSnapshot()
		return nil
	}

	// Walk headGoroutine circular ring. Note: runtime.addGoroutine prepends new
	// goroutines at headGoroutine, so reversing the forward walk yields exact
	// goroutine creation order (main = Thread 1, first `go` = Thread 2, ...).
	var ring []*GoroutineInfo
	seen := make(map[uint64]bool)
	curr := headAddr
	validRing := true

	for curr != 0 && len(ring) < maxGoroutinesWalk {
		if seen[curr] {
			break
		}
		if curr%uint64(ptrSize) != 0 || !h.syms.ValidRAMAddr(curr, uint64(h.syms.Goroutine.HeaderSize)) {
			validRing = false
			break
		}
		seen[curr] = true

		gInfo, nextAddr, ok := h.readGoroutineStruct(ctx, curr, defaultStack)
		if !ok {
			validRing = false
			break
		}
		ring = append(ring, gInfo)
		if nextAddr == headAddr {
			break
		}
		curr = nextAddr
	}

	if !validRing {
		ring = nil
		seen = map[uint64]bool{}
	}

	// Reverse ring so oldest goroutine (main) comes first.
	for i, j := 0, len(ring)-1; i < j; i, j = i+1, j-1 {
		ring[i], ring[j] = ring[j], ring[i]
	}
	// chip/*/entry.go spawns the initial boot/main goroutine via an anonymous
	// closure (`go func() { init(); main() }()` -> `anon_func_*`). Present the
	// root goroutine cleanly as `main.main`.
	if len(ring) > 0 && strings.HasPrefix(ring[0].FuncName, "anon_func_") {
		ring[0].FuncName = "main.main"
	}

	// Also include any core's active currentGoroutine that is not in the user
	// headGoroutine ring (specifically cpus[c].idleGoroutine when all user
	// goroutines are parked, e.g. during time.Sleep / WFI).
	for c := 0; c < numCores; c++ {
		curAddr := coreCurrent[c]
		if curAddr == 0 || seen[curAddr] {
			continue
		}
		if curAddr%uint64(ptrSize) != 0 || !h.syms.ValidRAMAddr(curAddr, uint64(h.syms.Goroutine.HeaderSize)) {
			continue
		}
		if gInfo, _, ok := h.readGoroutineStruct(ctx, curAddr, defaultStack); ok {
			seen[curAddr] = true
			ring = append(ring, gInfo)
		}
	}

	if len(ring) == 0 {
		h.setFallbackBootSnapshot()
		return nil
	}

	// Annotate live CPU assignment, live stack usage, and stable TIDs.
	if stoppedCore < 0 || stoppedCore >= numCores {
		stoppedCore = 0
	}
	activeTID := 0

	for _, g := range ring {
		g.TID = h.assignTID(g.Addr)
		g.LiveCore = -1
		for c := 0; c < numCores; c++ {
			if coreIdle[c] != 0 && g.Addr == coreIdle[c] {
				g.IsIdle = true
			}
			if coreCurrent[c] != 0 && g.Addr == coreCurrent[c] {
				g.IsLive = true
				g.LiveCore = c
				g.SPValid = false
				// sp, or on a core stopped in an interrupt handler (a
				// Cortex-M server that reports it) psp, is the goroutine's.
				for _, liveSP := range h.readLiveCoreSPs(ctx, c) {
					if liveSP >= g.StackBase && liveSP <= g.StackBase+g.StackSize {
						g.StackUsed = (g.StackBase + g.StackSize) - liveSP
						g.SPValid = true
						break
					}
				}
				break
			}
		}
		h.goroutines = append(h.goroutines, g)
		h.byTID[g.TID] = g
		if g.IsLive && g.LiveCore == stoppedCore {
			activeTID = g.TID
		}
	}

	if activeTID == 0 {
		for _, g := range h.goroutines {
			if g.IsLive {
				activeTID = g.TID
				break
			}
		}
	}
	if activeTID == 0 {
		activeTID = h.goroutines[0].TID
	}

	// Sort exposed thread list by TID so `info threads` order stays stable.
	sort.Slice(h.goroutines, func(i, j int) bool {
		return h.goroutines[i].TID < h.goroutines[j].TID
	})

	h.activeTID = activeTID
	h.snapshotValid = true
	return nil
}

func (h *Handler) setFallbackBootSnapshot() {
	boot := &GoroutineInfo{
		TID:        1,
		FuncName:   "boot",
		State:      2, // Running
		ActiveCore: 0,
		PinnedCore: -1,
		IsLive:     true,
		LiveCore:   0,
	}
	h.goroutines = []*GoroutineInfo{boot}
	h.byTID = map[int]*GoroutineInfo{1: boot}
	h.activeTID = 1
	h.snapshotValid = true
}

func (h *Handler) readGoroutineStruct(ctx context.Context, addr uint64, defaultStack uint64) (*GoroutineInfo, uint64, bool) {
	lay := h.syms.Goroutine
	buf, err := h.readMemoryContext(ctx, addr, lay.HeaderSize)
	if err != nil || len(buf) < lay.HeaderSize {
		return nil, 0, false
	}

	readPtr := func(off int) uint64 {
		if h.syms.PtrSize == 8 {
			return h.syms.ByteOrder.Uint64(buf[off : off+8])
		}
		return uint64(h.syms.ByteOrder.Uint32(buf[off : off+4]))
	}

	stackTop := readPtr(lay.StackTop)
	funcPtr := readPtr(lay.FuncPtr)
	funcArgs := readPtr(lay.FuncArgs)
	stackSize := readPtr(lay.StackSize)
	stackBase := readPtr(lay.Stack)
	nextAddr := readPtr(lay.Next)
	state := buf[lay.State]
	activeCore := int8(buf[lay.ActiveCore])
	pinnedCore := int8(buf[lay.PinnedCore])

	if stackSize == 0 {
		stackSize = defaultStack
	}

	// Validate struct invariants to reject uninitialized SRAM before _start
	// zeroes .bss on cold hardware attach.
	if state > 6 || stackBase == 0 || stackSize < 256 || stackSize > 16*1024*1024 {
		return nil, 0, false
	}
	if stackTop < stackBase || stackTop > stackBase+stackSize {
		return nil, 0, false
	}
	if !h.syms.ValidRAMAddr(stackBase, stackSize) {
		return nil, 0, false
	}

	fnName, _ := h.syms.LookupFunc(funcPtr)
	// Unwrap GoIR `_call_wrapper_<hash>$<callee>` direct wrappers and
	// `_call_wrapper_<hash>` indirect thunks (where `g.__func.args` points to
	// the heap closure pack whose first pointer slot holds the real callee).
	if strings.HasPrefix(fnName, "_call_wrapper_") {
		if idx := strings.IndexByte(fnName, '$'); idx > 0 && idx+1 < len(fnName) {
			fnName = fnName[idx+1:]
		} else if funcArgs != 0 && h.syms.ValidRAMAddr(funcArgs, uint64(h.syms.PtrSize)) {
			if calleePtr, cErr := h.readUintPtr(ctx, funcArgs); cErr == nil && calleePtr != 0 {
				if unwrapped, _ := h.syms.LookupFunc(calleePtr); unwrapped != "" {
					fnName = unwrapped
					funcPtr = calleePtr
				}
			}
		}
	}
	if fnName == "" {
		if funcPtr != 0 {
			fnName = fmt.Sprintf("0x%x", h.syms.NormalizeCodeAddr(funcPtr))
		} else {
			fnName = "<unknown>"
		}
	}

	used := (stackBase + stackSize) - stackTop
	return &GoroutineInfo{
		Addr:       addr,
		StackTop:   stackTop,
		FuncAddr:   funcPtr,
		FuncName:   displayFuncName(fnName),
		StackBase:  stackBase,
		StackSize:  stackSize,
		StackUsed:  used,
		SPValid:    true,
		State:      state,
		ActiveCore: activeCore,
		PinnedCore: pinnedCore,
	}, nextAddr, true
}

// readLiveCoreSPs returns core's stack pointer, then its psp where the
// register map has one.
func (h *Handler) readLiveCoreSPs(ctx context.Context, core int) []uint64 {
	var out []uint64
	sp, ok := h.readLiveCoreSP(ctx, core)
	if !ok {
		return nil
	}
	out = append(out, sp)
	// readLiveCoreSP fetched the core's registers into lastLiveG.
	gBytes := h.lastLiveG
	for _, r := range h.effectiveRegMap().ordered {
		if strings.EqualFold(r.Name, "psp") && r.ByteSize == 4 && r.GOffset >= 0 && r.GOffset+4 <= len(gBytes) {
			out = append(out, uint64(binary.LittleEndian.Uint32(gBytes[r.GOffset:])))
		}
	}
	return out
}

func (h *Handler) readLiveCoreSP(ctx context.Context, core int) (uint64, bool) {
	_ = h.selectUpstreamCore(ctx, core)
	gBytes, err := h.fetchLiveGBytes(ctx)
	if err != nil {
		return 0, false
	}
	rm := h.effectiveRegMap()
	if sp, ok := xtensaLiveSP(rm, gBytes); ok {
		return sp, true
	}
	for _, r := range rm.ordered {
		if strings.EqualFold(r.Name, "sp") || strings.EqualFold(r.Name, "x2") {
			if r.GOffset >= 0 && r.GOffset+r.ByteSize <= len(gBytes) {
				if r.ByteSize == 8 {
					return binary.LittleEndian.Uint64(gBytes[r.GOffset : r.GOffset+8]), true
				}
				if r.ByteSize == 4 {
					return uint64(binary.LittleEndian.Uint32(gBytes[r.GOffset : r.GOffset+4])), true
				}
			}
		}
	}
	return 0, false
}

// xtensaLiveSP reads an Xtensa core's stack pointer, a1, from its g reply:
// the windowed register file holds it in ar[(windowbase*4 + 1) % 64]. ok is
// false for a register map without windowbase (not Xtensa).
func xtensaLiveSP(rm *RegMap, g []byte) (uint64, bool) {
	word := func(name string) (uint32, bool) {
		for _, r := range rm.ordered {
			if r.Name == name && r.ByteSize == 4 && r.GOffset >= 0 && r.GOffset+4 <= len(g) {
				return binary.LittleEndian.Uint32(g[r.GOffset:]), true
			}
		}
		return 0, false
	}
	wb, ok := word("windowbase")
	if !ok {
		return 0, false
	}
	sp, ok := word(fmt.Sprintf("ar%d", (wb*4+1)%64))
	return uint64(sp), ok
}

func (h *Handler) fetchLiveGBytes(ctx context.Context) ([]byte, error) {
	rep, err := h.callUpstreamString(ctx, "g")
	if err != nil {
		return nil, err
	}
	if strings.HasPrefix(rep, "E") || rep == "" {
		return nil, fmt.Errorf("upstream g error: %s", rep)
	}
	// Replace any 'xx' uninitialized register placeholders before hex decode.
	clean := replaceUnknownRegHex(rep)
	decoded, err := rsp.DecodeHex(clean)
	if err != nil {
		return nil, err
	}
	h.lastLiveG = decoded
	h.lastLiveGFresh = true
	return decoded, nil
}

// isAllWord32 reports whether the first up to 68 bytes of b (at least 16 bytes
// and a multiple of 4, covering the core integer/status registers on Cortex-M,
// RISC-V and Xtensa) consist solely of the 32-bit little-endian word want.
func isAllWord32(b []byte, want uint32) bool {
	n := min(len(b), 68)
	if n < 16 || n%4 != 0 {
		return false
	}
	for i := 0; i < n; i += 4 {
		if binary.LittleEndian.Uint32(b[i:i+4]) != want {
			return false
		}
	}
	return true
}

func (h *Handler) reportTargetLost(reason string) {
	if h.OnTargetLost != nil {
		h.OnTargetLost(reason)
	}
}

// verifyStoppedTarget checks for two J-Link GDB server failure modes after a
// stop reply:
//  1. Target connection lost: memory reads failed and/or every core register
//     reads as 0xFFFFFFFF. J-Link leaves the TCP socket open and bounces every
//     subsequent continue straight back as stopped, wedging GDB and the IDE.
//     Returning ErrTargetLost tears down the broken RSP link so the session
//     ends cleanly and any kept server can respawn.
//  2. CPU could not be halted: J-Link sent a stop reply while the CPU stayed
//     running (e.g. during WFI/WFE) and returns 0xDEADBEEF for every register.
//     Retrying 'monitor halt' a few times usually halts the core cleanly.
func (h *Handler) verifyStoppedTarget(ctx context.Context, stoppedCore int) error {
	if !h.lastLiveGFresh && (h.memReadFailed || h.interruptRequested) {
		gBytes, err := h.fetchLiveGBytes(ctx)
		if err != nil && h.memReadFailed {
			h.reportTargetLost("the probe can no longer read target registers or memory")
			return ErrTargetLost
		}
		if err == nil && isAllWord32(gBytes, 0xFFFFFFFF) {
			h.reportTargetLost("the probe returned 0xFFFFFFFF for all core registers")
			return ErrTargetLost
		}
	}
	if !h.lastLiveGFresh {
		return nil
	}
	if isAllWord32(h.lastLiveG, 0xFFFFFFFF) {
		h.reportTargetLost("the probe returned 0xFFFFFFFF for all core registers")
		return ErrTargetLost
	}
	if !isAllWord32(h.lastLiveG, 0xDEADBEEF) {
		return nil
	}
	haltCmd := []byte("qRcmd," + hex.EncodeToString([]byte("halt")))
	for range 5 {
		if _, err := h.callUpstream(ctx, haltCmd, false); err != nil {
			return err
		}
		if haltRetryDelay > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(haltRetryDelay):
			}
		}
		gBytes, err := h.fetchLiveGBytes(ctx)
		if err != nil {
			continue
		}
		if isAllWord32(gBytes, 0xFFFFFFFF) {
			h.reportTargetLost("the probe returned 0xFFFFFFFF for all core registers")
			return ErrTargetLost
		}
		if !isAllWord32(gBytes, 0xDEADBEEF) {
			h.invalidateSnapshot()
			h.lastLiveG = gBytes
			h.lastLiveGFresh = true
			return h.refreshSnapshot(ctx, stoppedCore)
		}
	}
	_ = h.sendConsoleText("Warning: debug probe could not halt the CPU (target is still running).\n")
	return nil
}

func replaceUnknownRegHex(s string) string {
	if !strings.ContainsAny(s, "xX") {
		return s
	}
	b := []byte(s)
	for i := range b {
		if b[i] == 'x' || b[i] == 'X' {
			b[i] = '0'
		}
	}
	return string(b)
}

func (h *Handler) effectiveRegMap() *RegMap {
	if h.parsedRegMap != nil {
		return h.parsedRegMap
	}
	var mach = h.syms.Machine
	if mach == elf.EM_XTENSA && h.syms.TargetMeta != nil {
		chip := h.syms.TargetMeta.Flash.ESPChip
		if chip == "" {
			chip = h.syms.TargetMeta.CPU
		}
		if m := XtensaRegMap(chip); m != nil {
			return m
		}
	}
	return DefaultRegMap(mach, len(h.lastLiveG))
}

func (h *Handler) ensureGoroutineFrame(ctx context.Context, g *GoroutineInfo) (*SavedFrame, error) {
	if g.Frame != nil {
		return g.Frame, nil
	}
	frame, err := DecodeSavedFrame(h.syms.Machine, g.StackTop, func(addr uint64, size int) ([]byte, error) {
		return h.readMemoryContext(ctx, addr, size)
	})
	if err != nil {
		return nil, err
	}
	g.Frame = frame
	return frame, nil
}

func (h *Handler) handleReadAllRegs(ctx context.Context) error {
	if err := h.ensureSnapshot(ctx); err != nil {
		return err
	}
	g := h.byTID[h.selectedTID]
	if g == nil || g.IsLive {
		if g != nil {
			_ = h.selectUpstreamCore(ctx, g.LiveCore)
		}
		rep, err := h.callUpstreamString(ctx, "g")
		if err != nil {
			return err
		}
		if !strings.HasPrefix(rep, "E") && rep != "" {
			if decoded, dErr := rsp.DecodeHex(replaceUnknownRegHex(rep)); dErr == nil {
				h.lastLiveG = decoded
				h.lastLiveGFresh = true
				if isAllWord32(decoded, 0xFFFFFFFF) {
					h.reportTargetLost("the probe returned 0xFFFFFFFF for all core registers")
					return ErrTargetLost
				}
			}
		}
		return h.client.SendPacketString(rep)
	}

	if len(h.lastLiveG) == 0 {
		_, _ = h.fetchLiveGBytes(ctx)
	}
	frame, err := h.ensureGoroutineFrame(ctx, g)
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	pkt := h.effectiveRegMap().FormatGPacket(frame, h.lastLiveG)
	return h.client.SendPacketString(pkt)
}

func (h *Handler) handleReadSingleReg(ctx context.Context, regHex string) error {
	if err := h.ensureSnapshot(ctx); err != nil {
		return err
	}
	g := h.byTID[h.selectedTID]
	if g == nil || g.IsLive {
		if g != nil {
			_ = h.selectUpstreamCore(ctx, g.LiveCore)
		}
		rep, err := h.callUpstreamString(ctx, "p"+regHex)
		if err != nil {
			return err
		}
		return h.client.SendPacketString(rep)
	}

	regNum, err := strconv.ParseUint(regHex, 16, 32)
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	frame, err := h.ensureGoroutineFrame(ctx, g)
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	if valHex, ok := h.effectiveRegMap().FormatPPacket(int(regNum), frame); ok {
		return h.client.SendPacketString(valHex)
	}
	// System/unmapped register: pass through to upstream.
	rep, err := h.callUpstreamString(ctx, "p"+regHex)
	if err != nil {
		return err
	}
	return h.client.SendPacketString(rep)
}

func (h *Handler) handleWriteSingleReg(ctx context.Context, spec string) error {
	if err := h.ensureSnapshot(ctx); err != nil {
		return err
	}
	g := h.byTID[h.selectedTID]
	if g == nil || g.IsLive {
		if g != nil {
			_ = h.selectUpstreamCore(ctx, g.LiveCore)
		}
		rep, err := h.callUpstreamString(ctx, "P"+spec)
		if err != nil {
			return err
		}
		return h.client.SendPacketString(rep)
	}

	regStr, valHex, ok := strings.Cut(spec, "=")
	if !ok {
		return h.client.SendPacketString("E01")
	}
	regNum, err1 := strconv.ParseUint(regStr, 16, 32)
	valBytes, err2 := rsp.DecodeHex(valHex)
	if err1 != nil || err2 != nil {
		return h.client.SendPacketString("E01")
	}
	frame, err := h.ensureGoroutineFrame(ctx, g)
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	err = h.effectiveRegMap().WriteSavedReg(int(regNum), valBytes, frame, func(addr uint64, data []byte) error {
		return h.writeMemoryContext(ctx, addr, data)
	})
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	g.Frame = nil
	return h.client.SendPacketString("OK")
}

func (h *Handler) translateVCont(pkt string) string {
	// Strip synthetic goroutine TIDs so upstream hardware GDB server never
	// rejects unknown thread IDs.
	actions := strings.Split(strings.TrimPrefix(pkt, "vCont;"), ";")
	var stepAction string
	var contAction string
	var stopAction bool

	for _, act := range actions {
		if act == "" {
			continue
		}
		verb, tidPart, hasTID := strings.Cut(act, ":")
		if verb == "" {
			continue
		}
		switch verb[0] {
		case 't':
			stopAction = true
		case 's', 'S':
			if !hasTID {
				stepAction = verb
			} else if tid, err := parseTID(tidPart); err == nil {
				if g := h.byTID[tid]; g != nil && g.IsLive {
					// Name the core even when the upstream lists just one:
					// OpenOCD steps a bare s on its current thread, which
					// after attach can be none (thread 0), and the PC
					// then never moves.
					if g.LiveCore >= 0 && g.LiveCore < len(h.hwTIDs) {
						stepAction = verb + ":" + h.hwTIDs[g.LiveCore]
					} else {
						stepAction = verb
					}
				} else if contAction == "" {
					// Stepping a parked goroutine requires running the scheduler
					// until GDB's breakpoint on that goroutine hits.
					contAction = "c"
				}
			}
		case 'c', 'C':
			if contAction == "" {
				contAction = verb
			}
		}
	}

	switch {
	case stopAction:
		return "vCont;t"
	case stepAction != "" && strings.Contains(stepAction, ":"):
		if contAction != "" {
			return "vCont;" + stepAction + ";" + contAction
		}
		return "vCont;" + stepAction
	case stepAction != "":
		return "vCont;" + stepAction
	case contAction != "":
		return "vCont;" + contAction
	default:
		return "vCont;c"
	}
}

func (h *Handler) handleQRcmd(ctx context.Context, pkt string) error {
	hexCmd := strings.TrimPrefix(pkt, "qRcmd,")
	cmdBytes, err := hex.DecodeString(hexCmd)
	if err != nil {
		return h.client.SendPacketString("E01")
	}
	cmdline := strings.TrimSpace(string(cmdBytes))
	fields := strings.Fields(cmdline)

	if len(fields) == 0 || !strings.EqualFold(fields[0], "sigo") {
		// Upstream monitor command (e.g. `monitor halt`, `monitor reset`).
		h.invalidateSnapshot()
		if isResetCommand(fields) {
			h.afterReset = true
		}
		rep, err := h.callUpstream(ctx, []byte(pkt), true)
		if err != nil {
			return err
		}
		return h.client.SendPacket(rep)
	}

	sub := "help"
	if len(fields) >= 2 {
		sub = strings.ToLower(fields[1])
	}

	var out string
	switch sub {
	case "goroutines", "goroutine", "g":
		if len(fields) >= 3 && strings.EqualFold(fields[2], "json") {
			out, err = h.goroutinesJSON(ctx)
		} else {
			out, err = h.formatMonitorGoroutines(ctx)
		}
	case "heap", "mem", "memory":
		if len(fields) >= 3 && strings.EqualFold(fields[2], "json") {
			out, err = h.heapJSON(ctx)
		} else {
			out, err = h.formatMonitorHeap(ctx)
		}
	case "stacks":
		out, err = h.monitorStacks(ctx, fields[2:])
	case "focus":
		out, err = h.monitorFocus(ctx, fields[2:])
	case "help", "?":
		out = "SiGo monitor commands:\n" +
			"  monitor sigo goroutines   List active and suspended SiGo goroutines\n" +
			"  monitor sigo heap         Display heap arena and free-list usage\n" +
			"  monitor sigo goroutines json, monitor sigo heap json\n" +
			"                            The same as JSON, for IDEs\n" +
			"  monitor sigo stacks reset Restart the goroutines' stack peaks from now\n" +
			"  monitor sigo focus <tid>  Report only this goroutine's stops (off to clear)\n"
	default:
		out = fmt.Sprintf("Unknown 'monitor sigo' subcommand %q (try: goroutines, heap)\n", sub)
	}
	if err != nil {
		out = fmt.Sprintf("sigo %s error: %v\n", sub, err)
	}

	if err := h.sendConsoleText(out); err != nil {
		return err
	}
	return h.client.SendPacketString("OK")
}

func (h *Handler) sendConsoleText(text string) error {
	data := []byte(text)
	const chunkSize = 256
	for len(data) > 0 {
		n := min(len(data), chunkSize)
		if err := h.client.SendPacketString("O" + rsp.EncodeHex(data[:n])); err != nil {
			return err
		}
		data = data[n:]
	}
	return nil
}

func (h *Handler) formatMonitorGoroutines(ctx context.Context) (string, error) {
	if h.syms == nil || !h.syms.HasGoroutineSymbols() {
		return "SiGo goroutine symbols not found in ELF image.\n", nil
	}
	h.invalidateSnapshot()
	if err := h.refreshSnapshot(ctx, 0); err != nil {
		return "", err
	}
	if len(h.goroutines) == 1 && h.goroutines[0].Addr == 0 {
		return "Scheduler not yet initialized (no active goroutines).\n", nil
	}

	var b strings.Builder
	fmt.Fprintf(&b, "SiGo Goroutines (%d):\n", len(h.goroutines))
	for _, g := range h.goroutines {
		marker := " "
		if g.TID == h.activeTID {
			marker = "*"
		}
		state := GoroutineStateName(g.State)
		if g.IsIdle {
			state += ", idle"
		}
		pcStr := ""
		if !g.IsLive {
			if frame, fErr := h.ensureGoroutineFrame(ctx, g); fErr == nil {
				atFn, off := h.syms.LookupFunc(frame.PC)
				if atFn != "" {
					pcStr = fmt.Sprintf(" pc=0x%08x (%s+0x%x)", frame.PC, atFn, off)
				} else {
					pcStr = fmt.Sprintf(" pc=0x%08x", frame.PC)
				}
			}
		} else {
			pcStr = fmt.Sprintf(" core=%d (live)", g.LiveCore)
		}
		if peak, ok := h.readStackPeak(ctx, g); ok {
			pcStr = fmt.Sprintf(" peak=%.1fKB", float64(peak)/1024.0) + pcStr
		}
		pinStr := ""
		if g.PinnedCore >= 0 {
			pinStr = fmt.Sprintf(" [pinned=%d]", g.PinnedCore)
		}
		fmt.Fprintf(&b, "%s [tid %d] g=0x%08x %-28s state=%-12s stack=%.1fKB/%.1fKB%s%s\n",
			marker,
			g.TID,
			g.Addr,
			g.FuncName,
			state,
			float64(g.StackUsed)/1024.0,
			float64(g.StackSize)/1024.0,
			pinStr,
			pcStr,
		)
	}
	return b.String(), nil
}

func (h *Handler) formatMonitorHeap(ctx context.Context) (string, error) {
	if h.syms == nil || !h.syms.HasHeapSymbols() {
		return "Heap symbols (__malloc_sbrk_start / __malloc_sbrk_top) not found in ELF image.\n", nil
	}
	st, err := h.readHeapStats(ctx)
	if err != nil {
		return "", err
	}

	var b strings.Builder
	b.WriteString("SiGo Heap Usage:\n")
	if st.Total > 0 {
		pct := (float64(st.Used) / float64(st.Total)) * 100.0
		fmt.Fprintf(&b, "  Region:     0x%08x - 0x%08x (%.1f KB total)\n", st.RegionStart, st.RegionEnd, float64(st.Total)/1024.0)
		fmt.Fprintf(&b, "  In use:     %d B (%.1f KB / %.1f KB, %.1f%%)\n", st.Used, float64(st.Used)/1024.0, float64(st.Total)/1024.0, pct)
	} else {
		fmt.Fprintf(&b, "  In use:     %d B (%.1f KB)\n", st.Used, float64(st.Used)/1024.0)
	}
	fmt.Fprintf(&b, "  Sbrk arena: %d B (%.1f KB)\n", st.Arena, float64(st.Arena)/1024.0)
	fmt.Fprintf(&b, "  Free list:  %d B (%.1f KB across %d block(s))\n", st.Free, float64(st.Free)/1024.0, st.FreeBlocks)
	return b.String(), nil
}

// readHeapStats reads the heap's usage: the sbrk arena newlib's malloc has
// taken, less what is on its free list.
func (h *Handler) readHeapStats(ctx context.Context) (heapStats, error) {
	var st heapStats
	sbrkStart, err := h.readUintPtr(ctx, h.syms.MallocSbrkStart)
	if err != nil {
		return st, fmt.Errorf("reading __malloc_sbrk_start: %w", err)
	}
	sbrkTop, err := h.readUintPtr(ctx, h.syms.MallocSbrkTop)
	if err != nil {
		return st, fmt.Errorf("reading __malloc_sbrk_top: %w", err)
	}
	if sbrkStart != 0 && sbrkTop >= sbrkStart {
		st.Arena = sbrkTop - sbrkStart
	}

	if h.syms.MallocFreeList != 0 && st.Arena > 0 {
		freePtr, fErr := h.readUintPtr(ctx, h.syms.MallocFreeList)
		if fErr == nil {
			seen := make(map[uint64]bool)
			lay := h.syms.MallocChunk
			for freePtr != 0 && st.FreeBlocks < maxHeapFreeWalk && !seen[freePtr] {
				seen[freePtr] = true
				sizeAddr := uint64(int64(freePtr) + int64(lay.SizeOffset))
				nextAddr := uint64(int64(freePtr) + int64(lay.NextOffset))
				chunkSz, err1 := h.readUintPtr(ctx, sizeAddr)
				nextPtr, err2 := h.readUintPtr(ctx, nextAddr)
				if err1 != nil || err2 != nil {
					break
				}
				st.FreeBlocks++
				st.Free += chunkSz
				freePtr = nextPtr
			}
		}
	}
	if st.Arena >= st.Free {
		st.Used = st.Arena - st.Free
	}
	if h.syms.HasHeapStart && h.syms.HasHeapEnd && h.syms.HeapEnd >= h.syms.HeapStart {
		st.RegionStart, st.RegionEnd = h.syms.HeapStart, h.syms.HeapEnd
		st.Total = h.syms.HeapEnd - h.syms.HeapStart
	}
	return st, nil
}

// instanceSuffix is the compiler's suffix on a generic function's instance.
var instanceSuffix = regexp.MustCompile(`\$instance_[0-9a-f]+(?:_[0-9]+)?`)

// displayFuncName shows a generic instance as Go's tracebacks do,
// pkg.F[...], in place of its symbol's hash of the type arguments.
func displayFuncName(name string) string {
	return instanceSuffix.ReplaceAllString(name, "[...]")
}

func formatGoroutineExtraInfo(g *GoroutineInfo) string {
	if g.Addr == 0 {
		return "boot [Running]"
	}
	name := g.FuncName
	if g.IsIdle && !strings.Contains(name, "idle") {
		name += " (idle)"
	}
	return fmt.Sprintf("%s [%s, %.1fKB/%.1fKB]",
		name,
		GoroutineStateName(g.State),
		float64(g.StackUsed)/1024.0,
		float64(g.StackSize)/1024.0,
	)
}

func parseTID(s string) (int, error) {
	s = strings.TrimSpace(s)
	if s == "-1" {
		return -1, nil
	}
	// Strip multiprocess prefix p<pid>.<tid> if any client ever sends one.
	if strings.HasPrefix(s, "p") {
		if _, tidPart, ok := strings.Cut(s[1:], "."); ok {
			s = tidPart
		}
	}
	if s == "-1" {
		return -1, nil
	}
	v, err := strconv.ParseUint(s, 16, 32)
	if err != nil {
		return 0, err
	}
	return int(v), nil
}

func (h *Handler) readUintPtr(ctx context.Context, addr uint64) (uint64, error) {
	b, err := h.readMemoryContext(ctx, addr, h.syms.PtrSize)
	if err != nil {
		return 0, err
	}
	if h.syms.PtrSize == 8 {
		return h.syms.ByteOrder.Uint64(b), nil
	}
	return uint64(h.syms.ByteOrder.Uint32(b)), nil
}

// readMemoryContext reads size bytes at addr. A server may answer an m
// packet with fewer bytes than asked (the GDB stub returns at most 256), so
// it reads on from where each reply ends.
func (h *Handler) readMemoryContext(ctx context.Context, addr uint64, size int) ([]byte, error) {
	if size <= 0 {
		return nil, nil
	}
	out := make([]byte, 0, size)
	for len(out) < size {
		at := addr + uint64(len(out))
		rep, err := h.callUpstreamString(ctx, fmt.Sprintf("m%x,%x", at, size-len(out)))
		if err != nil {
			return nil, err
		}
		if rep == "" || strings.HasPrefix(rep, "E") {
			return nil, fmt.Errorf("memory read at 0x%x failed (%s)", at, rep)
		}
		data, err := rsp.DecodeHex(rep)
		if err != nil {
			return nil, err
		}
		if len(data) == 0 {
			return nil, fmt.Errorf("short memory read at 0x%x (%d/%d bytes)", addr, len(out), size)
		}
		out = append(out, data[:min(len(data), size-len(out))]...)
	}
	return out, nil
}

// memWriteChunk is the most one M packet writes: the GDB stub refuses more
// than 256 bytes, and its packets hold 528.
const memWriteChunk = 256

func (h *Handler) writeMemoryContext(ctx context.Context, addr uint64, data []byte) error {
	for off := 0; off < len(data) || off == 0; off += memWriteChunk {
		part := data[off:min(off+memWriteChunk, len(data))]
		at := addr + uint64(off)
		cmd := fmt.Sprintf("M%x,%x:%s", at, len(part), rsp.EncodeHex(part))
		rep, err := h.callUpstreamString(ctx, cmd)
		if err != nil {
			return err
		}
		if rep != "OK" {
			return fmt.Errorf("memory write at 0x%x failed (%s)", at, rep)
		}
		if len(data) == 0 {
			break
		}
	}
	return nil
}

// Unused import guard check: bytes is used if needed.
var _ = bytes.IndexByte

// isResetCommand reports whether a monitor command resets the target:
// "reset", "reset halt" (J-Link, OpenOCD, probe-rs, SiGo's servers) or
// QEMU's "system_reset".
func isResetCommand(fields []string) bool {
	if len(fields) == 0 {
		return false
	}
	switch strings.ToLower(fields[0]) {
	case "reset", "system_reset":
		return true
	}
	return false
}
