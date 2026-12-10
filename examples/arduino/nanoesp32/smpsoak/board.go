//go:build esp32s3 && !qemu

package main

// The board package puts the console on USB; under QEMU (the esp32s3qemu
// CPU) the program runs without it and prints through semihosting.
import _ "pkg.si-go.dev/board/arduino/nanoesp32"
