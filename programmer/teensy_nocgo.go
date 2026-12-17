//go:build !(linux || darwin || windows) || !cgo

package programmer

import (
	"fmt"
	"runtime"
)

func halfKaySupported() bool { return false }

func listHalfKayHIDCandidates() []CandidateDevice { return nil }

func openHalfKay() (halfKayDevice, error) {
	return openHalfKayFiltered("", nil)
}

func openHalfKayFiltered(_ string, _ map[string]bool) (halfKayDevice, error) {
	if runtime.GOOS == "linux" || runtime.GOOS == "darwin" || runtime.GOOS == "windows" {
		return nil, fmt.Errorf("HalfKay programming on %s requires a cgo-enabled sigoc build", runtime.GOOS)
	}
	return nil, fmt.Errorf("HalfKay programming is not supported on %s", runtime.GOOS)
}
