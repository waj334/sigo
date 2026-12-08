# Getting Started with SiGo

<!-- toc -->
**Contents**

- [1. Verify Your Environment](#1-verify-your-environment)
- [2. Run "Hello, SiGo" in QEMU (Zero Hardware Required)](#2-run-hello-sigo-in-qemu-zero-hardware-required)
- [3. Run Unit Tests on Target (`sigoc test`)](#3-run-unit-tests-on-target-sigoc-test)
- [4. Setting Up a Hardware Project](#4-setting-up-a-hardware-project)
- [5. Using a Board Package](#5-using-a-board-package)
<!-- /toc -->

This guide walks through verifying your SiGo setup, running a bare-metal Go program in QEMU (no hardware required), running unit tests on an emulated ARM Cortex-M7, setting up a hardware project, and using a board support package.

---

## 1. Verify Your Environment

Run `sigoc doctor` and `sigoc targets` to confirm your toolchain, sysroots, and available target definitions:

```sh
sigoc version
sigoc doctor
sigoc targets
```

---

## 2. Run "Hello, SiGo" in QEMU (Zero Hardware Required)

Create a new Go module importing the `mps2an500` QEMU Cortex-M7 platform package, which routes `fmt` / `print` output and exit codes over ARM semihosting:

```sh
mkdir hello-sigo && cd hello-sigo
go mod init example.com/hello-sigo
go get pkg.si-go.dev/chip@latest
```

Create `main.go`:

```go
package main

import (
	"fmt"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

func main() {
	ch := make(chan string, 1)
	go func() {
		ch <- "Hello from a bare-metal SiGo goroutine!"
	}()
	fmt.Println(<-ch)
}
```

Create `target.yaml`:

```yaml
cpu: mps2an500
float: hardfp
stackSize: 16384
```

Build, inspect memory usage, and run in QEMU:

```sh
# Build and print Flash/RAM consumption
sigoc build --size -o firmware.elf .

# Or build and execute immediately in QEMU
sigoc flash .
```

---

## 3. Run Unit Tests on Target (`sigoc test`)

SiGo includes an embedded-friendly `testing` standard library package. Any standard `*_test.go` file can be compiled and executed on ARM Cortex-M7 in QEMU (the default) or on physical hardware:

```go
package main

import "testing"

func TestChannelRoundTrip(t *testing.T) {
	ch := make(chan int, 1)
	ch <- 42
	if got := <-ch; got != 42 {
		t.Fatalf("got %d, want 42", got)
	}
}
```

Run tests:

```sh
sigoc test -v .
sigoc test -v --run TestChannel ./...
```

---

## 4. Setting Up a Hardware Project

1. Check the CPU identifier and platform package for your MCU:
   ```sh
   sigoc targets stm32
   ```
2. Import your MCU's startup/platform package (for example, `_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/startup"`).
3. Add a `target.yaml` at your module root with your board's build and flash defaults:
   ```yaml
   cpu: stm32h747xi
   float: hardfp
   debug: true
   stackSize: 32768
   output: ./bin/firmware.elf

   flash:
     programmer: jlink
     speed: 4000
   ```
4. Build, inspect size, program, and debug:
   ```sh
   sigoc build --size .
   sigoc size --sections ./bin/firmware.elf
   sigoc flash .
   sigoc gdb ./bin/firmware.elf
   ```

---

## 5. Using a Board Package

If your hardware is a supported development board, import its board support package instead of working out pin numbers from a schematic. [`pkg.si-go.dev/board`](https://github.com/waj334/board) has packages for boards from Adafruit, Arduino, Espressif, Pimoroni, Raspberry Pi, Seeed Studio, and Waveshare. Each one:

- names the pins after the board's silkscreen (`GP17`, `SDA`, `TX`, `A0`, …),
- names on-board LEDs and buttons (`LEDGreen`, `SwitchBoot`, …),
- sets up the default UART, SPI, and I2C buses, and
- wires up integrated devices, such as the Wi-Fi/Bluetooth radio on the Pico W and Plasma 2350 W, or the display on the Waveshare RP2040-LCD-0.96,

all on top of the [`chip`](https://github.com/waj334/chip) HAL and [`drivers`](https://github.com/waj334/drivers).

1. Find your board in the board repository's [Supported Boards](https://github.com/waj334/board#supported-boards) tables. They list each board's package and the `--cpu` targets it supports.
2. Add the module:
   ```sh
   go get pkg.si-go.dev/board@latest
   ```
3. Import the board's package and use its names. For a Pimoroni Plasma 2350 W:
   ```go
   package main

   import (
   	"time"

   	"pkg.si-go.dev/board/pimoroni/plasma2350w"
   	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin"
   )

   func main() {
   	led := plasma2350w.LEDGreen
   	led.SetMode(pin.Output)
   	for {
   		led.Toggle()
   		time.Sleep(500 * time.Millisecond)
   	}
   }
   ```
4. Set the CPU in `target.yaml` as usual. A board package doesn't select the CPU for you; it builds for any of the targets its table lists:
   ```yaml
   cpu: rp2350          # or rp2350-riscv to run on the Hazard3 RISC-V cores
   float: hardfp        # softfp for rp2350-riscv
   output: build/blinky.elf
   flash:
     programmer: uf2
   ```
5. Build and flash:
   ```sh
   sigoc flash .
   ```

Board packages only name and configure the hardware; the chip HAL packages remain available for anything the board package doesn't cover.

---

See:
- [Device Programming (`docs/flashing.md`)](flashing.md)
- [Language, Directives & Packages (`docs/language-and-directives.md`)](language-and-directives.md)
- [Debugging with GDB & Ozone (`docs/debugging.md`)](debugging.md)
- [Board support packages (`pkg.si-go.dev/board`)](https://github.com/waj334/board)

For an example of advanced firmware, see [`sigo-arduino-giga-r1-example`](https://github.com/waj334/sigo-arduino-giga-r1-example). It's a complete application for the Arduino GIGA R1 WiFi (STM32H747) built on the `gigar1wifi` board package. The Cortex-M7 runs the application and the network stack (HTTPS over TLS, plus MQTT), while the Cortex-M4 runs the CYW4343W Wi-Fi driver and talks to it over IPC. It also drives the touch display and provisions the ATECC608A secure element, and its project setup shows a multi-core `target.yaml`, a custom `target.ld`, SDRAM and MPU configuration, and flashing external QSPI memory through a CMSIS flash loader.
