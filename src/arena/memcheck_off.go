//go:build !memcheck

package arena

const memcheckEnabled = false

// MemCheckStats reports live arena tracking counters (always zero unless built
// with -tags memcheck).
type MemCheckStats struct {
	LiveArenas int
}

// Stats returns live arena memcheck statistics.
func Stats() MemCheckStats {
	return MemCheckStats{}
}

func memcheckTrackArenaCreate()              {}
func memcheckTrackArenaFree()                {}
func memcheckPoisonRange(base, size uintptr) {}
func memcheckDoubleFreeArena()               {}
func memcheckUseAfterFreeArena()             {}
func auditReturn[T any](a *Arena, v T)       {}
