//go:build !linux && !darwin

package programmer

import (
	"fmt"
	"runtime"
)

func espSerialSupported() bool { return false }

func openESPPort(_ string, _ int, _ bool) (espPort, error) {
	return nil, fmt.Errorf("espserial: native serial flashing is not yet supported on %s (install esptool and pass -p esptool)", runtime.GOOS)
}
