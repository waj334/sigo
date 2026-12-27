//go:build !memcheck

package mem

import "unsafe"

const memcheckEnabled = false

type blockHeader struct {
	rawPtr unsafe.Pointer
	root   unsafe.Pointer
}

// Stats reports live manual-memory counters (always zero unless built with
// -tags memcheck).
type Stats struct {
	LiveAllocs int
	LiveBytes  uintptr
	LiveChans  int
	LiveMaps   int
}

// MemCheckStats returns current live allocation counters.
func MemCheckStats() Stats {
	return Stats{}
}

func memcheckInitHeader(hdr *blockHeader, size uintptr)       {}
func memcheckBeforeFree(hdr *blockHeader, ptr unsafe.Pointer) {}
func memcheckTrackChanCreate()                                {}
func memcheckTrackChanFree()                                  {}
func memcheckTrackMapCreate()                                 {}
func memcheckTrackMapFree()                                   {}
