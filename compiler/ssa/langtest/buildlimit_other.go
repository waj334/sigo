//go:build !linux

package langtest

// limitBuildMemory is a no-op where per-process limits are unavailable.
func limitBuildMemory(int) {}
