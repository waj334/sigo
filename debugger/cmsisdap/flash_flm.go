package cmsisdap

import (
	"encoding/base64"
	"errors"
	"fmt"
	"sort"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

const (
	flmFuncErase   uint32 = 1
	flmFuncProgram uint32 = 2
)

type flashEraseRange struct {
	addr   uint32
	length uint32
}

type flashWriteChunk struct {
	addr uint32
	data []byte
}

// FlashSession stages GDB `vFlashErase` and `vFlashWrite` packets and executes
// CMSIS `.FLM` flash algorithms in target RAM on `vFlashDone`.
type FlashSession struct {
	meta    *elfimg.TargetMetadata
	loaders []flm.Loader

	erases []flashEraseRange
	writes []flashWriteChunk
}

// NewFlashSession creates a GDB `vFlash*` session manager backed by CMSIS .FLM loaders.
func NewFlashSession(meta *elfimg.TargetMetadata, loaders []flm.Loader) *FlashSession {
	return &FlashSession{
		meta:    meta,
		loaders: loaders,
	}
}

func (f *FlashSession) Reset() {
	f.erases = nil
	f.writes = nil
}

func (f *FlashSession) findLoader(addr uint32, length uint32) (*flm.Loader, error) {
	if len(f.loaders) == 0 {
		return nil, fmt.Errorf("no CMSIS .FLM flash loader configured for flash address 0x%08x (pass --flash-loader <chip.FLM>)", addr)
	}
	end := uint64(addr) + uint64(length)
	for i := range f.loaders {
		ldr := &f.loaders[i]
		lStart := ldr.BaseAddr
		lEnd := ldr.BaseAddr + ldr.Size
		if uint64(addr) >= lStart && end <= lEnd {
			if ldr.InstructionsB64 == "" {
				return nil, fmt.Errorf("CMSIS .FLM loader %q has no executable algorithm code", ldr.Name)
			}
			return ldr, nil
		}
	}
	return nil, fmt.Errorf("no configured CMSIS .FLM flash loader covers [0x%08x..0x%08x)", addr, end)
}

func (f *FlashSession) QueueErase(addr, length uint32) error {
	if length == 0 {
		return nil
	}
	if _, err := f.findLoader(addr, length); err != nil {
		return err
	}
	f.erases = append(f.erases, flashEraseRange{addr: addr, length: length})
	return nil
}

func (f *FlashSession) QueueWrite(addr uint32, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if _, err := f.findLoader(addr, uint32(len(data))); err != nil {
		return err
	}
	cp := make([]byte, len(data))
	copy(cp, data)
	f.writes = append(f.writes, flashWriteChunk{addr: addr, data: cp})
	return nil
}

func (f *FlashSession) selectWorkRAM(minSize uint64) (uint32, uint32, error) {
	if f.meta != nil {
		// First prefer DefaultRAMRegion when it is writable, executable-capable, and large enough.
		if f.meta.DefaultRAMRegion != "" {
			for _, m := range f.meta.Memories {
				if m.Name == f.meta.DefaultRAMRegion && !m.NonVolatile && m.Size >= minSize && m.Origin <= 0xFFFFFFFF && !isDataOnlyTCMName(m.Name) {
					return uint32(m.Origin), uint32(min(m.Size, 0x40000)), nil
				}
			}
		}
		var bestOrigin, bestSize uint64
		bestDataOnly := true
		for _, m := range f.meta.Memories {
			if m.NonVolatile || m.Size < minSize || m.Origin > 0xFFFFFFFF {
				continue
			}
			dataOnly := isDataOnlyTCMName(m.Name)
			inSRAM := m.Origin >= 0x20000000 && m.Origin < 0x40000000
			bestInSRAM := bestOrigin >= 0x20000000 && bestOrigin < 0x40000000
			if bestSize == 0 ||
				(!dataOnly && bestDataOnly) ||
				(dataOnly == bestDataOnly && inSRAM && !bestInSRAM) ||
				(dataOnly == bestDataOnly && inSRAM == bestInSRAM && m.Size > bestSize) {
				bestOrigin = m.Origin
				bestSize = m.Size
				bestDataOnly = dataOnly
			}
		}
		if bestSize >= minSize {
			return uint32(bestOrigin), uint32(min(bestSize, 0x40000)), nil
		}
	}
	// Default Cortex-M SRAM base fallback.
	if 0x10000 >= minSize {
		return 0x20000000, 0x10000, nil
	}
	return 0, 0, fmt.Errorf("insufficient target RAM for CMSIS .FLM execution (need %d bytes)", minSize)
}

func isDataOnlyTCMName(name string) bool {
	switch name {
	case "DTCM", "DTCMRAM", "CCM", "CCMRAM":
		return true
	default:
		return false
	}
}

// Commit executes all queued `vFlashErase` and `vFlashWrite` operations via the
// target's CoreSight interface and resets staged buffers.
func (f *FlashSession) Commit(t *Target) error {
	defer f.Reset()
	if len(f.erases) == 0 && len(f.writes) == 0 {
		return nil
	}

	if err := t.Halt(); err != nil {
		return err
	}
	t.ClearAllBreakpoints()

	// Save core registers (r0..r15, xPSR, special registers, and SCB->CCR cache bits)
	// so .FLM staging over AHB-AP cannot collide with dirty L1 D-Cache/I-Cache lines on Cortex-M7.
	var savedRegs [17]uint32
	for i := uint16(0); i <= 16; i++ {
		savedRegs[i], _ = t.ReadCoreReg(i)
	}
	savedSpecial, _ := t.ReadCoreReg(dcrsrRegSpecial)
	var savedCCR uint32
	var hadCCR bool
	if t.hasCaches {
		if ccr, err := t.ReadWord32(regCCR); err == nil {
			savedCCR = ccr
			hadCCR = true
			_ = t.WriteWord32(regCCR, ccr&^(ccrDC|ccrIC))
			_ = t.WriteWord32(regICIALLU, 0)
		}
	}
	defer func() {
		if hadCCR {
			_ = t.WriteWord32(regICIALLU, 0)
			_ = t.WriteWord32(regCCR, savedCCR)
		}
		for i := uint16(0); i <= 16; i++ {
			_ = t.WriteCoreReg(i, savedRegs[i])
		}
		_ = t.WriteCoreReg(dcrsrRegSpecial, savedSpecial)
	}()

	// Group erases and writes by loader index.
	type loaderBatch struct {
		ldr    *flm.Loader
		erases []flashEraseRange
		writes []flashWriteChunk
	}
	batches := make([]loaderBatch, len(f.loaders))
	for i := range f.loaders {
		batches[i].ldr = &f.loaders[i]
	}
	for _, er := range f.erases {
		ldr, err := f.findLoader(er.addr, er.length)
		if err != nil {
			return err
		}
		for i := range batches {
			if batches[i].ldr == ldr {
				batches[i].erases = append(batches[i].erases, er)
				break
			}
		}
	}
	for _, wr := range f.writes {
		ldr, err := f.findLoader(wr.addr, uint32(len(wr.data)))
		if err != nil {
			return err
		}
		for i := range batches {
			if batches[i].ldr == ldr {
				batches[i].writes = append(batches[i].writes, wr)
				break
			}
		}
	}

	for i := range batches {
		b := &batches[i]
		if len(b.erases) == 0 && len(b.writes) == 0 {
			continue
		}
		if err := f.executeLoaderBatch(t, b.ldr, b.erases, b.writes); err != nil {
			return err
		}
	}
	return nil
}

func (f *FlashSession) executeLoaderBatch(
	t *Target,
	ldr *flm.Loader,
	erases []flashEraseRange,
	writes []flashWriteChunk,
) error {
	codeBlob, err := base64.StdEncoding.DecodeString(ldr.InstructionsB64)
	if err != nil || len(codeBlob) == 0 {
		return fmt.Errorf("decoding .FLM instructions for %s: %w", ldr.Name, err)
	}

	pageSize := ldr.PageSize
	if pageSize == 0 {
		pageSize = 256
	}
	if pageSize > 16384 {
		pageSize = 16384
	}

	// Compute RAM workspace layout:
	// [code+data] [zeroed ZI/BSS reserve (1 KB)] [BKPT trampoline] [page buffer] [2 KB stack]
	codeSpan := alignUp32(uint32(len(codeBlob)), 16)
	bssEnd := codeSpan + 1024
	if ldr.DataSectionOffset <= 64*1024 && uint32(ldr.DataSectionOffset)+1024 > bssEnd {
		bssEnd = alignUp32(uint32(ldr.DataSectionOffset)+1024, 16)
	}
	trampOff := alignUp32(bssEnd, 4)
	pageBufOff := alignUp32(trampOff+16, 16)
	stackTopOff := alignUp32(pageBufOff+pageSize+2048, 8)

	ramBase, _, err := f.selectWorkRAM(uint64(stackTopOff))
	if err != nil {
		return err
	}

	// Backup RAM workspace if reasonably small (<= 32 KB) so ongoing debug sessions stay non-destructive.
	var ramBackup []byte
	if stackTopOff <= 32768 {
		bak := make([]byte, stackTopOff)
		if rErr := t.ReadMemoryRaw(ramBase, bak); rErr == nil {
			ramBackup = bak
		}
	}
	defer func() {
		if len(ramBackup) > 0 {
			_ = t.WriteMemoryRaw(ramBase, ramBackup)
		}
	}()

	// Stage code + zeroed ZI + BKPT #0 trampoline (`0xBE00, 0xBE00`).
	stageImg := make([]byte, trampOff+4)
	copy(stageImg, codeBlob)
	stageImg[trampOff] = 0x00
	stageImg[trampOff+1] = 0xBE
	stageImg[trampOff+2] = 0x00
	stageImg[trampOff+3] = 0xBE
	if err := t.WriteMemoryRaw(ramBase, stageImg); err != nil {
		return fmt.Errorf("staging .FLM %s to RAM 0x%08x: %w", ldr.Name, ramBase, err)
	}
	for off := uint32(0); off <= trampOff+4; off += 32 {
		t.SyncICacheAddr(ramBase + off)
	}

	staticBase := ramBase + uint32(ldr.DataSectionOffset)
	if ldr.DataSectionOffset > 64*1024 {
		staticBase = uint32(ldr.DataSectionOffset)
	}
	trampAddr := ramBase + trampOff
	pageBufAddr := ramBase + pageBufOff
	stackTop := ramBase + stackTopOff

	progTimeout := time.Duration(ldr.ProgTimeoutMs) * time.Millisecond
	if progTimeout < 3*time.Second {
		progTimeout = 3 * time.Second
	}
	eraseTimeout := time.Duration(ldr.EraseTimeout) * time.Millisecond
	if eraseTimeout < 10*time.Second {
		eraseTimeout = 10 * time.Second
	}

	callAlgo := func(entryRel uint64, r0, r1, r2, r3 uint32, timeout time.Duration) (uint32, error) {
		// Mask interrupts via PRIMASK = 1 so timers/peripherals cannot vector into flash during erase/program.
		_ = t.WriteCoreReg(dcrsrRegSpecial, 0x00000001)
		_ = t.WriteCoreReg(0, r0)
		_ = t.WriteCoreReg(1, r1)
		_ = t.WriteCoreReg(2, r2)
		_ = t.WriteCoreReg(3, r3)
		_ = t.WriteCoreReg(9, staticBase)                       // RWPI static base (r9 / sb)
		_ = t.WriteCoreReg(13, stackTop)                        // sp
		_ = t.WriteCoreReg(14, trampAddr|1)                     // lr -> BKPT #0 trampoline (Thumb)
		_ = t.WriteCoreReg(15, (ramBase+uint32(entryRel&^1))|1) // pc (Thumb)
		_ = t.WriteCoreReg(16, 0x01000000)                      // xPSR.T = 1

		if err := t.Resume(); err != nil {
			return 0, err
		}
		deadline := time.Now().Add(timeout)
		for {
			halted, hErr := t.IsHalted()
			if hErr != nil {
				return 0, hErr
			}
			if halted {
				break
			}
			if time.Now().After(deadline) {
				_ = t.Halt()
				return 0, fmt.Errorf("CMSIS .FLM %s timed out after %s", ldr.Name, timeout)
			}
			time.Sleep(time.Millisecond)
		}
		return t.ReadCoreReg(0)
	}

	// 1. Erase sectors covering queued vFlashErase ranges.
	if len(erases) > 0 {
		sectors := resolveEraseSectors(ldr, erases)
		if ret, err := callAlgo(ldr.PCInit, uint32(ldr.BaseAddr), 0, flmFuncErase, 0, progTimeout); err != nil || ret != 0 {
			return fmt.Errorf(".FLM %s Init(Erase) failed (ret=%d, err=%v)", ldr.Name, ret, err)
		}
		for _, secAddr := range sectors {
			if ret, err := callAlgo(ldr.PCEraseSector, secAddr, 0, 0, 0, eraseTimeout); err != nil || ret != 0 {
				_, _ = callAlgo(ldr.PCUnInit, flmFuncErase, 0, 0, 0, progTimeout)
				return fmt.Errorf(".FLM %s EraseSector(0x%08x) failed (ret=%d, err=%v)", ldr.Name, secAddr, ret, err)
			}
		}
		_, _ = callAlgo(ldr.PCUnInit, flmFuncErase, 0, 0, 0, progTimeout)
	}

	// 2. Program pages covering queued vFlashWrite chunks.
	if len(writes) > 0 {
		pages := buildProgramPages(ldr, pageSize, writes)
		if ret, err := callAlgo(ldr.PCInit, uint32(ldr.BaseAddr), 0, flmFuncProgram, 0, progTimeout); err != nil || ret != 0 {
			return fmt.Errorf(".FLM %s Init(Program) failed (ret=%d, err=%v)", ldr.Name, ret, err)
		}
		for _, pg := range pages {
			if err := t.WriteMemoryRaw(pageBufAddr, pg.data); err != nil {
				_, _ = callAlgo(ldr.PCUnInit, flmFuncProgram, 0, 0, 0, progTimeout)
				return err
			}
			if ret, err := callAlgo(ldr.PCProgramPage, pg.addr, uint32(len(pg.data)), pageBufAddr, 0, progTimeout); err != nil || ret != 0 {
				_, _ = callAlgo(ldr.PCUnInit, flmFuncProgram, 0, 0, 0, progTimeout)
				return fmt.Errorf(".FLM %s ProgramPage(0x%08x) failed (ret=%d, err=%v)", ldr.Name, pg.addr, ret, err)
			}
		}
		_, _ = callAlgo(ldr.PCUnInit, flmFuncProgram, 0, 0, 0, progTimeout)
		if t.hasCaches {
			for _, pg := range pages {
				for off := uint32(0); off < uint32(len(pg.data)); off += 32 {
					t.SyncICacheAddr(pg.addr + off)
				}
			}
		}
	}

	return nil
}

func resolveEraseSectors(ldr *flm.Loader, erases []flashEraseRange) []uint32 {
	base := uint32(ldr.BaseAddr)
	limit := uint32(ldr.BaseAddr + ldr.Size)

	// Expand CMSIS variable-sector descriptor table into concrete sector start addresses.
	var allSectors []struct {
		start uint32
		end   uint32
	}
	if len(ldr.Sectors) == 0 {
		for a := base; a < limit; a += 0x1000 {
			allSectors = append(allSectors, struct{ start, end uint32 }{a, min(a+0x1000, limit)})
		}
	} else {
		for i, s := range ldr.Sectors {
			secSize := s.Size
			if secSize == 0 {
				secSize = 0x1000
			}
			regionStart := base + s.Offset
			regionEnd := limit
			if i+1 < len(ldr.Sectors) {
				nextStart := base + ldr.Sectors[i+1].Offset
				if nextStart < regionEnd {
					regionEnd = nextStart
				}
			}
			for a := regionStart; a < regionEnd; a += secSize {
				end := a + secSize
				if end > regionEnd || end < a {
					end = regionEnd
				}
				allSectors = append(allSectors, struct{ start, end uint32 }{a, end})
			}
		}
	}

	seen := make(map[uint32]bool)
	var out []uint32
	for _, er := range erases {
		erStart := er.addr
		erEnd := er.addr + er.length
		for _, sec := range allSectors {
			if sec.end > erStart && sec.start < erEnd && !seen[sec.start] {
				seen[sec.start] = true
				out = append(out, sec.start)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

func buildProgramPages(ldr *flm.Loader, pageSize uint32, writes []flashWriteChunk) []flashWriteChunk {
	base := uint32(ldr.BaseAddr)
	pageMap := make(map[uint32][]byte)
	var pageAddrs []uint32

	for _, w := range writes {
		for i, b := range w.data {
			absAddr := w.addr + uint32(i)
			rel := absAddr - base
			pageStart := base + (rel/pageSize)*pageSize
			pg, ok := pageMap[pageStart]
			if !ok {
				pg = make([]byte, pageSize)
				for j := range pg {
					pg[j] = ldr.EmptyValue
				}
				pageMap[pageStart] = pg
				pageAddrs = append(pageAddrs, pageStart)
			}
			pg[absAddr-pageStart] = b
		}
	}

	sort.Slice(pageAddrs, func(i, j int) bool { return pageAddrs[i] < pageAddrs[j] })
	out := make([]flashWriteChunk, len(pageAddrs))
	for i, a := range pageAddrs {
		out[i] = flashWriteChunk{addr: a, data: pageMap[a]}
	}
	return out
}

func alignUp32(v, align uint32) uint32 {
	if align == 0 {
		return v
	}
	return (v + align - 1) &^ (align - 1)
}

var _ = errors.New
