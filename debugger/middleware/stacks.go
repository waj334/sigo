package middleware

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// Stack peaks: malloc (picolibc) zeroes every block it returns, so a
// goroutine's stack starts all zero and grows down from its top, above
// the canary words the chip runtime's initGoroutine writes at its base to
// catch overflows. The lowest non-zero word above the canaries, scanned up
// from the stack's base, is the deepest the stack has been written: its
// high-water mark. Data in or right after the canaries means the stack
// overflowed, and counts as the whole stack. A word that was written with
// zero looks unused, so a peak can be a few words short. The reports show
// the larger of the mark and the stack in use at the stop.

// stackScanChunk is how much of a stack one memory read takes.
const stackScanChunk = 1024

// stackCanary is the overflow guard word the chip runtime writes at the
// low end of every goroutine stack (stackCanary in pkg.si-go.dev/chip's
// cortexm, rv32 and lx packages).
const stackCanary = 0xA55AA55A

// stackResetMargin is how much below a goroutine's stack pointer a reset
// leaves alone: Xtensa's windowed ABI spills registers into the 16 bytes
// under it.
const stackResetMargin = 64

// readStackPeak returns the deepest g's stack has been; ok is false when
// its stack couldn't be read.
func (h *Handler) readStackPeak(ctx context.Context, g *GoroutineInfo) (uint64, bool) {
	peak, ok := h.scanStackWatermark(ctx, g)
	if ok && g.SPValid {
		peak = max(peak, g.StackUsed)
	}
	return peak, ok
}

// scanStackWatermark returns how much of g's stack has been written: from
// its top down to the lowest non-zero word.
func (h *Handler) scanStackWatermark(ctx context.Context, g *GoroutineInfo) (uint64, bool) {
	if g.Addr == 0 || g.StackBase == 0 || g.StackSize == 0 || g.StackSize > 16*1024*1024 {
		return 0, false
	}
	word := uint64(h.syms.PtrSize)
	guard := true // still in the canary words
	for off := uint64(0); off < g.StackSize; off += stackScanChunk {
		n := min(stackScanChunk, g.StackSize-off)
		b, err := h.readMemoryContext(ctx, g.StackBase+off, int(n))
		if err != nil {
			return 0, false
		}
		for i := 0; i+int(word) <= len(b); i += int(word) {
			w := b[i : i+int(word)]
			if guard && h.isCanary(w) {
				continue
			}
			for _, c := range w {
				if c != 0 {
					if guard {
						// Data in the canary words, or right after
						// them: the stack overflowed.
						return g.StackSize, true
					}
					return g.StackSize - (off + uint64(i)), true
				}
			}
			guard = false
		}
	}
	return 0, true
}

// isCanary reports whether w, one word of memory, is a stack canary.
func (h *Handler) isCanary(w []byte) bool {
	switch len(w) {
	case 4:
		return h.syms.ByteOrder.Uint32(w) == stackCanary
	case 8:
		return h.syms.ByteOrder.Uint64(w) == stackCanary
	}
	return false
}

// guardEnd returns the address just above the canary words at the base of
// g's stack.
func (h *Handler) guardEnd(ctx context.Context, g *GoroutineInfo) (uint64, error) {
	word := uint64(h.syms.PtrSize)
	b, err := h.readMemoryContext(ctx, g.StackBase, int(min(stackScanChunk, g.StackSize)))
	if err != nil {
		return 0, err
	}
	n := uint64(0)
	for n+word <= uint64(len(b)) && h.isCanary(b[n:n+word]) {
		n += word
	}
	return g.StackBase + n, nil
}

// resetStackPeaks makes peaks count from now on: it zeroes each
// goroutine's stack between its canary words and its stack pointer (less
// stackResetMargin), which nothing uses until the stack grows again.
func (h *Handler) resetStackPeaks(ctx context.Context) error {
	h.invalidateSnapshot()
	if err := h.refreshSnapshot(ctx, 0); err != nil {
		return err
	}
	zeros := make([]byte, stackScanChunk)
	for _, g := range h.goroutines {
		if g.Addr == 0 || !g.SPValid || g.StackBase == 0 {
			continue
		}
		sp := g.StackBase + g.StackSize - g.StackUsed
		start, err := h.guardEnd(ctx, g)
		if err != nil {
			return err
		}
		if sp < start+stackResetMargin {
			continue
		}
		end := sp - stackResetMargin
		for a := start; a < end; a += stackScanChunk {
			if err := h.writeMemoryContext(ctx, a, zeros[:min(stackScanChunk, end-a)]); err != nil {
				return err
			}
		}
	}
	return nil
}

// goroutineJSON is one goroutine of `monitor sigo goroutines json`.
type goroutineJSON struct {
	ID        int     `json:"id"`
	Address   uint64  `json:"address"`
	Function  string  `json:"function"`
	State     string  `json:"state"`
	Idle      bool    `json:"idle,omitempty"`
	Current   bool    `json:"current,omitempty"`
	Core      *int    `json:"core,omitempty"`
	Pinned    *int    `json:"pinned,omitempty"`
	StackBase uint64  `json:"stackBase"`
	StackSize uint64  `json:"stackSize"`
	StackUsed *uint64 `json:"stackUsed,omitempty"`
	StackPeak *uint64 `json:"stackPeak,omitempty"`
	PC        uint64  `json:"pc,omitempty"`
	Location  string  `json:"location,omitempty"`
}

type goroutinesJSON struct {
	Goroutines []goroutineJSON `json:"goroutines"`
	// Peaks is false when no goroutine's stack peak could be read.
	Peaks   bool   `json:"peaks"`
	Message string `json:"message,omitempty"`
}

func (h *Handler) goroutinesJSON(ctx context.Context) (string, error) {
	var out goroutinesJSON
	if h.syms == nil || !h.syms.HasGoroutineSymbols() {
		out.Message = "SiGo goroutine symbols not found in the ELF image"
		return marshalLine(out)
	}
	h.invalidateSnapshot()
	if err := h.refreshSnapshot(ctx, 0); err != nil {
		return "", err
	}
	out.Goroutines = []goroutineJSON{}
	if len(h.goroutines) == 1 && h.goroutines[0].Addr == 0 {
		out.Message = "The scheduler hasn't started"
		return marshalLine(out)
	}
	for _, g := range h.goroutines {
		j := goroutineJSON{
			ID: g.TID, Address: g.Addr, Function: g.FuncName,
			State: GoroutineStateName(g.State), Idle: g.IsIdle,
			Current:   g.TID == h.activeTID,
			StackBase: g.StackBase, StackSize: g.StackSize,
		}
		if g.SPValid {
			used := g.StackUsed
			j.StackUsed = &used
		}
		if p, ok := h.readStackPeak(ctx, g); ok {
			j.StackPeak = &p
			out.Peaks = true
		}
		if g.IsLive {
			c := g.LiveCore
			j.Core = &c
		} else if frame, err := h.ensureGoroutineFrame(ctx, g); err == nil {
			j.PC = frame.PC
			if fn, off := h.syms.LookupFunc(frame.PC); fn != "" {
				j.Location = fmt.Sprintf("%s+0x%x", displayFuncName(fn), off)
			}
		}
		if g.PinnedCore >= 0 {
			p := int(g.PinnedCore)
			j.Pinned = &p
		}
		out.Goroutines = append(out.Goroutines, j)
	}
	return marshalLine(out)
}

// heapStats is the heap's usage, from newlib's malloc state.
type heapStats struct {
	RegionStart uint64 `json:"regionStart,omitempty"`
	RegionEnd   uint64 `json:"regionEnd,omitempty"`
	Total       uint64 `json:"total,omitempty"`
	Used        uint64 `json:"used"`
	Arena       uint64 `json:"arena"`
	Free        uint64 `json:"free"`
	FreeBlocks  int    `json:"freeBlocks"`
	Message     string `json:"message,omitempty"`
}

func (h *Handler) heapJSON(ctx context.Context) (string, error) {
	if h.syms == nil || !h.syms.HasHeapSymbols() {
		return marshalLine(heapStats{Message: "Heap symbols (__malloc_sbrk_start / __malloc_sbrk_top) not found in the ELF image"})
	}
	st, err := h.readHeapStats(ctx)
	if err != nil {
		return "", err
	}
	return marshalLine(st)
}

func marshalLine(v any) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", err
	}
	return string(b) + "\n", nil
}

// monitorStacks handles `monitor sigo stacks reset`.
func (h *Handler) monitorStacks(ctx context.Context, args []string) (string, error) {
	if len(args) == 1 && strings.EqualFold(args[0], "reset") {
		if err := h.resetStackPeaks(ctx); err != nil {
			return "", err
		}
		return "Stack peaks reset.\n", nil
	}
	return "usage: monitor sigo stacks reset\n", nil
}
