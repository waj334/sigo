//go:build memcheck

package mem

import (
	"sync/atomic"
	"unsafe"
)

const memcheckEnabled = true

const (
	memcheckMagic      uint32 = 0x5160AEAE
	memcheckPoisonByte int    = 0xDE
)

type blockHeader struct {
	rawPtr unsafe.Pointer
	root   unsafe.Pointer
	size   uintptr
	magic  uint32
	freed  uint32
}

var (
	liveAllocs int32
	liveBytes  uintptr
	liveChans  int32
	liveMaps   int32
)

// Stats reports live manual-memory counters when built with -tags memcheck.
type Stats struct {
	LiveAllocs int
	LiveBytes  uintptr
	LiveChans  int
	LiveMaps   int
}

// MemCheckStats returns current live allocation counters.
func MemCheckStats() Stats {
	return Stats{
		LiveAllocs: int(atomic.LoadInt32(&liveAllocs)),
		LiveBytes:  atomic.LoadUintptr(&liveBytes),
		LiveChans:  int(atomic.LoadInt32(&liveChans)),
		LiveMaps:   int(atomic.LoadInt32(&liveMaps)),
	}
}

func memcheckInitHeader(hdr *blockHeader, size uintptr) {
	hdr.size = size
	hdr.magic = memcheckMagic
	hdr.freed = 0
	atomic.AddInt32(&liveAllocs, 1)
	atomic.AddUintptr(&liveBytes, size)
}

func memcheckBeforeFree(hdr *blockHeader, ptr unsafe.Pointer) {
	if hdr.magic != memcheckMagic {
		panic("mem memcheck: invalid free (not a mem allocation, GC/stack pointer, or interior pointer)")
	}
	if hdr.freed != 0 {
		panic("mem memcheck: double free")
	}
	hdr.freed = 1
	if hdr.size > 0 {
		mem_memset(ptr, memcheckPoisonByte, hdr.size)
	}
	atomic.AddInt32(&liveAllocs, -1)
	atomic.AddUintptr(&liveBytes, ^hdr.size+1)
}

func memcheckTrackChanCreate() {
	atomic.AddInt32(&liveChans, 1)
}

func memcheckTrackChanFree() {
	atomic.AddInt32(&liveChans, -1)
}

func memcheckTrackMapCreate() {
	atomic.AddInt32(&liveMaps, 1)
}

func memcheckTrackMapFree() {
	atomic.AddInt32(&liveMaps, -1)
}
