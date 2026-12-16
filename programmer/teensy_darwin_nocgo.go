//go:build darwin && !cgo

package programmer

import "errors"

func halfKaySupported() bool { return false }

func openHalfKay() (halfKayDevice, error) {
	return nil, errors.New("HalfKay programming on macOS requires a cgo-enabled sigoc build")
}
