//go:build mps2an500

package main

import (
	// Blank-importing mps2an500 routes os.Stdout and os.Stderr through ARM
	// semihosting and hooks program exit for QEMU.
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)
