# Getting Started with SiGo

This guide walks through verifying your SiGo setup, running a bare-metal Go program in QEMU (no hardware required), running unit tests on an emulated ARM Cortex-M7, and setting up a hardware project.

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

See:
- [Device Programming (`docs/flashing.md`)](flashing.md)
- [Language, Directives & Packages (`docs/language-and-directives.md`)](language-and-directives.md)
- [Debugging with GDB & Ozone (`docs/debugging.md`)](debugging.md)
