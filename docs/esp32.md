# ESP32 Support Plan

SiGo gains RISC-V and ESP32 support in seven phases: RV32 on QEMU first, then
the ESP32-C3, then a Go Wi-Fi driver, with the C6 and the Xtensa parts (ESP32,
ESP32-S3) after that. Test hardware is an ESP32-C3-DevKitM-1 v1.6, built on the
ESP32-C3-MINI-1 module (built-in PCB antenna).

Live progress, notes and discussion are kept in the
[SiGo ESP32 Support Tracker](https://claude.ai/artifact/M8hFTfiUhxenJkcKnyWn32).
This file is the plan as of 2026-12-06.

## Overview

| Phase | Scope | Status | Exit criteria |
| --- | --- | --- | --- |
| 0 | Groundwork: LLVM RISC-V backend, board checks, toolchain smoke test | Done | `clang --target=riscv32-unknown-elf` builds and links picolibc tests; C3 chip revision known |
| 1 | RV32 on QEMU `virt`: builder, sysroots, `chip/riscv` runtime, tablegen-csp emitter | Done | Go language parity suite passes on rv32 in QEMU |
| 2 | ESP32-C3 bring-up: registers, memory map, atomics, boot image, all flashing paths | Done (JTAG/USB-device host test open) | Blinky and serial `fmt` output on the DevKitM-1 |
| 3 | ESP32-C3 HAL: pins, UART, timers, watchdogs, SPI, I2C, LEDC, GDMA, ADC, RMT | Done (usbserial host test open) | HAL test program passes on hardware, like the RP2040 HAL test |
| 4 | Boards and ESP32-C6: plain Go board packages, C6 port | In progress (`esp32c3devkitm1` done; `boardgen` retired) | Board packages compile; C6 blinky |
| 5 | Wi-Fi & BLE 5.0: Go drivers for the ESP32-C3 radio | Done (scan, WPA2 SoftAP, WPA2 join, lwIP DHCPv4, lwIP TCP, BLE 5.0 HCI/advertising/scan, and Wi-Fi + BLE coexistence verified over the air against CYW43439) | Scan, WPA2 join, DHCP and a TCP connection through lwIP |
| 6 | Xtensa: ESP32 and ESP32-S3 | Not started | Language parity suite and blinky on an Xtensa board |

## Decisions

RISC-V comes first because LLVM's RISC-V backend is mature; the bundled Xtensa
backend is experimental and Xtensa adds register windows to every context
switch.

| Date | Decision | Choice |
| --- | --- | --- |
| 2026-12-06 | First target and test board | ESP32-C3, tested on an ESP32-C3-DevKitM-1 v1.6; C6 follows |
| 2026-12-06 | Wi-Fi | Required, delivered as a Go driver (see [Wi-Fi Go driver](#wi-fi-go-driver)) |
| 2026-12-06 | Flashing and debug | All supported paths: ROM serial loader over UART0 or USB serial/JTAG, OpenOCD, probe-rs, J-Link |
| 2026-12-06 | Bring-up order | Generic RV32 on QEMU `virt` before ESP hardware |
| 2026-12-06 | Bootloader safety | Flashing reads the device's partition table and writes its first app partition (0x20000 on the test board), erasing otadata so the bootloader boots it; bootloader and partition-table writes are opt-in |
| 2026-12-06 | Atomics on the C3 (no A extension) | Interrupt masking in GoIR lowering and the runtime (`+forced-atomics` plus `__atomic_*` helpers), never in `compiler/ssa` |
| 2026-12-06 | Boot image | Ship Espressif's prebuilt second-stage bootloader and partition table; SiGo emits the ESP app image |

## Phase checklists

Each phase closes when its exit criteria in the Overview table pass.

### Phase 0: Groundwork

- [x] Survey ARM assumptions in sigo, chip and boardgen
- [x] Record decisions on target, Wi-Fi, flashing and bring-up order
- [x] Read the DevKitM-1's chip revision and flash size (esptool `chip-id`, `flash-id`)
- [x] Back up the factory flash image before any write
- [x] Build LLVM with `RISCV` (`LLVM_BUILD_COMPONENTS`) and `Xtensa` (new `LLVM_EXPERIMENTAL_COMPONENTS`); sigoc links both
- [x] Smoke test: `clang --target=riscv32-unknown-elf` compiles and links picolibc test programs (link only; no `qemu-system-riscv32` installed)

### Phase 1: RV32 on QEMU

- [x] Builder: `riscv` in `goarch()`; `Architecture.cflags` (`-march`/`-mabi`) replace the Cortex-M flag derivation (`-mthumb` only on ARM); `Architecture.sysroot` names the sysroot; ARM-only LLVM features (`soft-float`, `fpregs`) gated on the ARM family
- [x] `go list` accepts only real ports, so `GOARCH=riscv` is listed as `arm` with the `riscv` tag (`compiler/ssa/golist.go`); ARM-only stubs say `!riscv`
- [x] Check `framepointer.go` stays ARM-only (it returns early unless `goarch` is `arm`)
- [x] Add `src/runtime/extern_riscv.go` with `GOARCH`; fix the swapped `goarch_riscv`/`goarch_riscv64` families; `asm/register` RISC-V registers
- [x] Sysroots: picolibc and compiler-rt for `rv32imac-ilp32` and `rv32imc-ilp32`, plus lwIP and mbedTLS (sysroot.mk)
- [x] `chip/riscv/family.td`: RISC-V family and RV32IMC/RV32IMAC architectures (triple `riscv32-unknown-elf`, 16-byte stack alignment)
- [x] `chip/riscv/rv32` runtime package:
  - [x] Startup: `gp` from `__global_pointer$`, stack, `.data`/`.bss`
  - [x] Trap vector (direct `mtvec`) saving a 128-byte frame; handler runs on its own trap stack; context switch on trap exit
  - [x] Interrupt hooks via `mstatus.MIE`; `gosched` defers to an `ecall` (PendSV-like) when interrupts are masked or a trap is active
  - [x] `coro.S` saving `ra`, `s0`-`s11`
  - [x] Fault handler printing `mcause`, `mepc`, `mtval` and the frame
  - [x] Semihosting via the `slli`/`ebreak`/`srai` sequence; `program.ld`
- [x] tablegen-csp: RISC-V emitter (`riscv.go`): `__irq_table`, `rv32_dispatch_interrupt`, `rv32.Interrupt` constants; architecture family selects it
- [x] Platform `qemu/rv32virt` (CLINT 1 ms tick, PLIC dispatch, semihosting stdout and exit); `qemu` programmer passes `-bios none` for RISC-V
- [x] Language suite on rv32 (`make test-lang-run-rv32`, baseline in `compiler/ssa/langtest/rv32virt/`): 2174/2246 (96.8%), no test that passes on ARM fails on rv32
- [x] Vectored `mtvec` (256-byte aligned table, every entry jumps to `__trap_vector`); startup leaves `mie` to the platform

### Phase 2: ESP32-C3 bring-up

- [x] Generate registers from Espressif's SVD with tbdef-gen into `chip/riscv/platform/espressif/esp32c3/` (tbdef-gen now escapes `\` and `"` in descriptions)
- [x] Linker script `esp32c3.ld` (selected by the new `Variant.programLayout`): rodata at DROM 0x3C00_0000, code at IROM on the first 64 KB page past the rodata pages (both buses share one MMU table), IRAM code then DRAM data in the shared SRAM, loaded segments below the bootloader's memory
- [x] IRAM placement for interrupt handlers and code that runs while flash is busy (`//sigo:section` emits `noinline` section attributes; `//sigo:interrupt` defaults to `.text.interrupt` in IRAM; `rv32_trap`, `_rv32_interrupt`, `rv32_dispatch_interrupt`, `DisableInterrupts`/`EnableInterrupts` and ROM flash wrappers run from IRAM, `__irq_table` in DRAM)
- [x] Atomics without the A extension: the existing interrupt-masking `__atomic_*` helpers in `sync/atomic` (from the Cortex-M0 port) serve RV32IMC; images contain no A instructions
- [x] ELF to ESP app image in `programmer/elfimg/esp.go`: byte-identical to esptool `elf2image`
- [x] App-only flashing: reads the device's partition table, writes the factory or `ota_0` partition and erases otadata; the factory v4.3-beta2 bootloader loads SiGo images
- [x] Bundle a prebuilt bootloader and partition table for blank chips (opt-in `--write-bootloader` / `flash.writeBootloader`; embedded Apache-2.0 bootloader in `programmer/elfimg/espboot.go` and partition table encoder in `esppart.go`)
- [x] Startup: disable the timer-group and RTC watchdogs, super watchdog on auto-feed (`_preinit`, fixed addresses only)
- [x] ROM functions from Espressif's `rom.ld` for early printing and flash access (`rom.go`: `ROMWriteByte`, `ROMWriteString`, `ROMFlush`, `ROMDelayMicros`, `FlashRead`, `FlashEraseSector`, `FlashWrite`; verified on hardware)
- [x] Runtime timing from the system timer (16 MHz, 1 ms tick on target 0); single core
- [x] Console on UART0 (115200, left configured by the ROM)
- [x] Interrupt matrix: enabled sources share CPU line 1 and dispatch through `__irq_table`; the tick has line 2
- [x] Flashing: ROM serial loader through esptool over the DevKitM-1's USB-to-UART bridge
- [x] Native Go implementation of the serial loader protocol; USB serial/JTAG (`espserial`, now the default programmer: SLIP framing, 460800-baud UART boost, USB-Serial/JTAG `303a` detection and reset sequence, ROM partition-table read, otadata erase, zlib deflated writes, `SPI_FLASH_MD5` verify; verified on `/dev/ttyUSB0`, USB-Serial/JTAG host test open)
- [ ] Flashing and debug: OpenOCD, probe-rs, J-Link (`programmer/*` and `sigoc gdb` wired and unit-tested with ESP physical flash staging, `interface/esp_usb_jtag.cfg` + `program_esp`, `probe-rs` binary offset downloads, and J-Link RISC-V JTAG; physical probe test open until GPIO18/19 or GPIO4-7 are wired)
- [x] Blinky: `examples/espressif/esp32c3/blinky` drives the DevKitM-1's WS2812 on GPIO8 through RMT (50 ns ticks); verified on hardware

### Phase 3: ESP32-C3 HAL

Packages live under `chip/riscv/platform/espressif/esp32c3/` (`hal/<name>/<name>_esp32c3.go`).
The HAL test program (`examples/espressif/esp32c3/haltest`) runs every
peripheral against itself on spare pins (GPIO6, GPIO7, GPIO10, plus GPIO3 for
ADC1), with no external wiring.

- [x] Clock setup: startup switches to 160 MHz from the PLL (`SetCPUFrequency` also updates ROM `ets_update_cpu_frequency`); `CPUFrequency`, `APBFrequency` (80 MHz) and live 80/160 MHz switching verified on hardware
- [x] System: `Peripheral` clock/reset control, `Ticks`/`Micros`/`DelayMicros`, `SystemReset` (`system.go`)
- [x] Pin: IO MUX and GPIO matrix, pulls, drive, open drain, glitch filter, edge/level interrupts, `ConnectOutput`/`ConnectInput` (output keeps the input buffer on so `Get` reads the driven level; `Disconnect` clears open drain and pulls)
- [x] UART0/UART1: interrupt-filled RX ring buffer, crystal-clocked divider
- [ ] USB serial/JTAG (`hal/usbserial`): written; bounded writes without a host verified; not tested against a host (the DevKitM-1's USB connector goes to the CP2102, GPIO18/19 only reach the headers)
- [x] Timers (`hal/timer`): TIMG0/TIMG1 T0 at 1 MHz, `coretimer.Timer` and `OneShotTimer`
- [x] System timer: scheduler tick (Phase 2)
- [x] Watchdog (`hal/watchdog`): TIMG0 MWDT, 1 kHz ticks, system reset; `LastReason` from RTC_CNTL
- [x] RNG (`hal/rng`)
- [x] Interrupt matrix routing to CPU interrupt lines (Phase 2)
- [x] RMT (`hal/rmt`): TX0/TX1 with streaming refill past one 48-word block, carrier; RX2/RX3 with idle threshold and filter
- [x] LEDC (`hal/pwm`): four timers (`corepwm.Group`), six channels (`corepwm.Channel`), up to 14-bit resolution
- [x] SPI (`hal/spi`): GPSPI2 master (`SPI2`), modes 0-3 with runtime `SetMode`/`SetFrequency`, 64-byte buffer chunks; chip select is driven by the device driver
- [x] I2C (`hal/i2c`): I2C0 master on the command list, `corei2c.I2C` (7-bit addresses, repeated-START `Tx`), NACK/arbitration/timeout recovery
- [x] ADC (`hal/adc`): SAR ADC1 one-shot on GPIO0-4; offset self-calibrated per attenuation through the ROM's regi2c routines (`regi2c.go`, ROM addresses in `esp32c3.ld`); eFuse gain calibration not applied; `adc.ADC1` implements `coreadc.ADC` (16-bit left-justified)
- [x] GDMA (`hal/dma`): memory-to-memory (`Copy`, 4092-byte word-aligned chained chunks, unaligned slices, SRAM bounds check, free peripheral ID from valid mask `0x1CD` rather than `0x3F` disconnect) and peripheral mode (`Attach`, `OUT_AUTO_WRBACK`, verified with 512-byte SPI2 full-duplex DMA loopback)
- [x] HAL test program (`examples/espressif/esp32c3/haltest`): 52/52 checks pass on the DevKitM-1

### Phase 4: Boards and ESP32-C6

- [x] Retire `boardgen` and `.td` definitions in `board` in favor of plain Go board packages
- [ ] Board packages: [x] ESP32-C3-DevKitM-1 (`pkg.si-go.dev/board/espressif/esp32c3devkitm1`), [ ] Seeed XIAO ESP32C3/C6, [ ] ESP32-C6-DevKitC-1
- [ ] ESP32-C6 port: RV32IMAC, its interrupt controller, LP core left idle

### Phase 5: Wi-Fi

Tasks live under [Wi-Fi Go driver](#wi-fi-go-driver) below.

### Phase 6: Xtensa

- [ ] Target the windowed ABI (`+windowed`, CPU `esp32`); ESP32-S3 needs a CPU definition the bundled LLVM lacks (upstream it, or Espressif's LLVM fork as fallback)
- [ ] Window overflow/underflow vectors; window spill on context switch
- [ ] Dual-core SMP through the `multicore_smp` hooks

## Wi-Fi Go driver

The recommended Go driver runs Espressif's closed radio libraries under a Go OS
layer, because the ESP32-C3's Wi-Fi MAC and PHY are not publicly documented.
Everything around the libraries is Go: OS services, events, the station API and
the lwIP network interface. Rust's esp-wifi takes the same approach. Facts in
this section come from memory and are marked for checking.

### What is open and what is closed

| Part | Availability | Driver work |
| --- | --- | --- |
| MAC and 802.11 state machine | Closed: `libnet80211`, `libpp` (esp32-wifi-lib, C3 build) | Link as-is |
| PHY and RF calibration | Closed: `libphy`, plus ROM functions | Link; supply calibration storage |
| OS adapter (about 100 callbacks: locks, queues, timers, tasks, ISR install, heap) | Interface published in ESP-IDF headers | Implement in Go on goroutines |
| WPA supplicant | Bundled `libwpa_supplicant.a` (`esp-wifi-sys-esp32c3` v0.3.0) | Linked as-is with weak `__atomic_*` helpers on RV32IMC |
| Network interface | lwIP already in SiGo sysroots | Reuse the CYW4343W path to `net.NetInterface` |

### Options

| Option | What is Go | Feasibility |
| --- | --- | --- |
| A. Go driver over the radio libraries (recommended) | OS adapter, event loop, station/AP API, netif glue | Proven in Rust (esp-wifi); needs SiGo to link C archives and call back into Go |
| B. Go MAC/PHY from reverse engineering | Everything | Research-grade; public reverse-engineering work targets the original ESP32 (Xtensa), not the C3 (to verify) |

### Work breakdown (option A)

- [x] Pin the esp32-wifi-lib and ESP-IDF versions the driver targets (`esp-rs/esp-wifi-sys` commit `34d9bb19fba5ec5fa8a68d340a1081877bd88c97`, `esp-wifi-sys-esp32c3` v0.3.0; Wi-Fi firmware `e12a754`, coex `a830d28`, ROM `9387209`)
- [x] Link the C3 radio archives and ROM symbol files into a SiGo image; dual-licensed Apache-2.0 / MIT archives, headers, `ld/esp32c3_rom.ld`, `LICENSE-APACHE`, `LICENSE-MIT`, and `NOTICE` bundled in `drivers/espressif/esp32/wifi/` (with `${SRCDIR}` expansion in `compiler/ssa` and `-Wl,` unwrapping in `builder`)
- [x] Radio power-up: modem clocks (`APB_CTRL.WIFI_CLK_EN`), RF power/isolation (`RTC_CNTL.DIG_PWC`/`DIG_ISO`), MAC reset, eFuse factory MAC readout, PHY enable with full RF calibration (`register_chipv7_phy`)
- [x] Go OS adapter: mutexes/recursive mutexes, counting/binary semaphores, queues, event groups, microsecond `ets_timer` loop, Wi-Fi task goroutine with matching task-handle identity, ISR registration through the interrupt matrix (`CPU_INTR_FROM_CPU_0` line 1), GC-cooperative heap (`runtime.cCalloc`/`runtime.cFree`), hardware RNG, microsecond time
- [x] Event dispatch from the libraries to Go (`WIFI_EVENT` start/stop, scan done, STA connected/disconnected, AP start/stop, AP client join/leave)
- [x] Station API: `Init`, `Close`, `Scan`/`ScanFunc`, WPA/WPA2/WPA3 `Connect`, `Disconnect`, `SetPowerSave`, `SetMaxTxPower`, `RSSI`
- [x] lwIP glue: zero-copy RX callback (`esp_wifi_internal_reg_rxcb` + `esp_wifi_internal_free_rx_buffer`), TX flow-control retry on `WIFI_EVENT_TX_DONE`, and `net.NetDevice` for both Station (`*wifi.Device`) and SoftAP (`drv.APDevice()`)
- [x] Board package integration: `WiFi`, `WiFiConfig`, `NewWiFi`, and `NewDefaultWiFi` in `pkg.si-go.dev/board/espressif/esp32c3devkitm1`
- [x] Soft AP (`StartAP`, `StopAP`, concurrent `APSTA` mode, verified over the air on channel 6 WPA2)

### Wi-Fi risks

- RAM: measured with `examples/espressif/esp32c3/wifi` (Wi-Fi + WPA supplicant + coexistence + lwIP): `.iram.text` 7.6 KB, `.data` 5.7 KB, `.bss` 72.2 KB, leaving **278.5 KB** of `.heap` (`0x3FC9_6600`..`0x3FCD_C000`); flash footprint is 131.0 KB DROM (`.rodata`) + 509.0 KB IROM (`.text`). Routing OS-adapter allocations through `runtime.cCalloc`/`runtime.cFree` reclaims uncollected Go heap objects automatically under memory pressure.
- Library code and interrupt handlers must sit in IRAM while flash is busy.
- Library releases change the OS-adapter ABI; pin versions and test on each upgrade.
- The test board's ESP32-C3-MINI-1 has a built-in PCB antenna; keep the antenna end clear of metal and cables during RF testing.

## Codebase touchpoints

ARM assumptions are confined to a few places; the GoIR lowering is mostly
target-neutral, and its ARM-only workarounds in
`goir/lib/Go/Transforms/Passes.cxx` stay.

| Repo | Path | Today | Change |
| --- | --- | --- | --- |
| sigo | `Makefile` (`LLVM_BUILD_COMPONENTS`) | `ARM` only | Done: `ARM RISCV`, plus `Xtensa` in `LLVM_EXPERIMENTAL_COMPONENTS` |
| sigo | `builder/build.go` (`goarch()`) | Maps `arm`, `thumb`, `thumb2` | Add `riscv` |
| sigo | `builder/toolchain.go` | Always `-mthumb`, `-mfloat-abi` | Flags per architecture (`-march`, `-mabi`) |
| sigo | `builder/framepointer.go` | ARM only | Confirm it skips RISC-V |
| sigo | `sysroot.mk` | ARMv6/7/8-M sysroots | RV32 sysroots |
| sigo | `src/runtime` | `extern_arm.go`; arch hooks via `//sigo:extern` | `extern_riscv.go`; hooks implemented in chip |
| sigo | `cmd/tablegen-csp` (`arm.go`) | ARM vector tables and linker scripts | `riscv.go` emitter |
| sigo | `programmer/elfimg`, `programmer/*` | UF2, J-Link, OpenOCD, probe-rs, QEMU | ESP app image, ROM serial loader, ESP flash settings |
| sigo | `cmd/boardgen` | Retired | Board packages in `board` are written directly in Go |
| chip | `arm/family.td`, `arm/cortexm` | Cortex-M family and runtime glue (about 1.8k lines) | `riscv/family.td`, `riscv/rv32` |
| chip | `riscv/platform/espressif/esp32c3` | none | Registers, HAL, linker script |
| board | boards | Cortex-M boards | Plain Go packages; `espressif/esp32c3devkitm1` added; C6 boards next |
| drivers | `espressif/esp32/{wifi,bluetooth,internal/radio}` | none | Go Wi-Fi & BLE 5.0 drivers with shared PHY/coexistence/OS adapter |

## Risks and open issues

The largest risks are the closed Wi-Fi libraries and Xtensa toolchain maturity;
both sit in late phases.

| Risk or issue | Affects | Mitigation |
| --- | --- | --- |
| Wi-Fi libraries are closed and tied to ESP-IDF versions | Phase 5 | Pin versions; isolate the OS adapter; test each upgrade |
| Licence terms for redistributing the radio libraries | Phase 5 | Check before shipping them in SiGo sysroots |
| SiGo linking C archives and calling back into Go | Phase 5 | Prove with a small C archive in Phase 2 |
| Code that must run while flash is busy needs IRAM | Phases 2, 5 | Section placement (`//sigo:section`) and linker script support |
| No atomic instructions on the C3 | Phases 2-3 | Interrupt masking; measure the cost |
| Writing over a working bootloader | Phase 2 | App-only flashing by default; bootloader writes opt-in |
| Early C3 chip revisions may differ in ROM and bootloader support | Phase 2 | Test board is revision v0.3; check ROM symbol files and ESP-IDF support for v0.3 |
| Experimental Xtensa backend and windowed ABI | Phase 6 | Espressif's LLVM fork as fallback |
| The DevKitM-1's micro-USB port reaches UART0 through a USB-to-UART bridge, not the C3's native USB serial/JTAG (confirmed: Silicon Labs CP210x, /dev/ttyUSB0) | Phases 2, 5 | Flash with the ROM serial loader over the bridge first; for OpenOCD, probe-rs and J-Link, wire GPIO18/19 to a USB cable or GPIO4-7 to a JTAG probe |

## Progress log

Newest first. The tracker linked above holds the current log.

| Date | Area | Note |
| --- | --- | --- |
| 2026-12-07 | Phase 5 | Added ESP32-C3 BLE 5.0 H4 HCI driver (`pkg.si-go.dev/drivers/espressif/esp32/bluetooth`) and shared PHY/coexistence/OS-adapter package (`internal/radio`), plus `CYW43439` shared-bus `wifi.BluetoothBus`; bound `memset`/`memcpy`/`memmove`/`memcmp` to ESP32-C3 Mask ROM (required for 32-bit word writes to hardware WPA2-CCMP key MMIO `0x60034408`), hardened thread-mode interrupt-masked OS-adapter paths, and decoupled Wi-Fi RX delivery. Validated dual-board over-the-air WPA2-AES join, lwIP DHCPv4, lwIP TCP echo, 3-way BLE discovery, and concurrent 2.4 GHz Wi-Fi + BLE 5.0 coexistence between ESP32-C3-DevKitM-1 and Pimoroni Plasma 2350 W (`CYW43439`) |
| 2026-12-06 | Phase 4 | Retired `cmd/boardgen` and `.td` specs in `board` in favor of plain Go board packages; added `pkg.si-go.dev/board/espressif/esp32c3devkitm1` with header/onboard pins, buses, RMT NeoPixel channel, and Wi-Fi helpers; updated `blinky` and `wifi` examples to use it |
| 2026-12-06 | Phase 5 | Go Wi-Fi driver (`pkg.si-go.dev/drivers/espressif/esp32/wifi`, Option A) implemented and verified on the ESP32-C3-DevKitM-1 (`/dev/ttyUSB0`): bundled Apache-2.0/MIT `esp-wifi-sys-esp32c3` v0.3.0 archives/headers/ROM script + licenses; `${SRCDIR}` CGo flag expansion and `-Wl,` `ld.lld` unwrapping in `sigoc`; weak `__atomic_compare_exchange_1`/`__atomic_fetch_sub_4` in `sync/atomic`; Wi-Fi/PHY section placement in `esp32c3.ld`; Go OS adapter, radio/PHY init, Station + SoftAP APIs, `net.NetDevice` lwIP integration, and `ESP32WiFi` board component (`board/components/espressif/esp32.td`). Hardware test (`examples/espressif/esp32c3/wifi`) passes `Init` (10 ms), 2.4 GHz `Scan` (32 APs in 1.75 s), WPA2 `StartAP`/`StopAP` (`SiGo-ESP32C3` verified over the air on channel 6 at 135 Mbit/s), and lwIP `RegisterNetDevice` with 278.5 KB `.heap` available |
| 2026-12-06 | Phase 2 | Follow-ups done: `//sigo:section` (`noinline`) and automatic `.text.interrupt` IRAM placement; `esp32c3` ROM console/delay/flash wrappers (`rom.go`); embedded Apache-2.0 bootloader and partition-table encoder (`--write-bootloader`); built-in Go `espserial` ROM serial programmer (460800 baud + zlib + MD5 verify, plus USB-Serial/JTAG reset support); OpenOCD/probe-rs/J-Link/`sigoc gdb` ESP32-C3 plans wired and unit-tested. Flashed via `espserial` (no `esptool`) and verified 52/52 in `haltest` |
| 2026-12-06 | Phase 3 | Done: `examples/espressif/esp32c3/haltest` passes 47/47 on the DevKitM-1 at 160 MHz (live 80/160 MHz `SetCPUFrequency` switching, multi-channel/chained/unaligned GDMA M2M copies, 512-byte SPI2 peripheral DMA loopback). GDMA failed earlier because `0x3F` disconnects `PERI_SEL` and slot 1 is reserved; M2M now picks a free ID from valid mask `0x1CD`. Also cleared open-drain state in `pin.Disconnect` and `spi.Configure` |
| 2026-12-06 | Phase 3 | GDMA mem2mem fails with descriptor errors on both halves; addresses, PMS and peripheral select ruled out (see Phase 3 status) |
| 2026-12-06 | Phase 3 | ADC offset self-calibration through the ROM's regi2c routines: driven-low input reads 0, driven-high 4095 (was 1370-1673 low) |
| 2026-12-06 | Phase 3 | HAL test program on the DevKitM-1: 39/41 on the first run (system, pin, UART, RMT, LEDC, timers, watchdog, RNG, SPI, I2C, USB serial pass; DMA and ADC failed) |
| 2026-12-06 | Phase 3 | HAL packages written: pin, uart, rmt, pwm (LEDC), timer, watchdog, rng, spi, i2c, dma, adc, usbserial |
| 2026-12-06 | Phase 2 | Blinky: WS2812 on GPIO8 through RMT cycles red, green, blue and white (`examples/espressif/esp32c3/blinky`) |
| 2026-12-06 | Phase 2 | First Go program on the DevKitM-1: the factory ESP-IDF v4.3-beta2 bootloader loads the SiGo app from `ota_0`; `fmt` output on UART0, goroutines, channels and `time.Sleep` (system-timer tick) work |
| 2026-12-06 | Phase 2 | `esptool` programmer: app-only flashing from the device's partition table; ESP app images byte-identical to esptool `elf2image` |
| 2026-12-06 | Phase 1 | Done. Language suite on rv32: 2174/2246 (96.8%) against ARM's 96.6%; no test that passes on ARM fails on rv32. 121 transient build failures in the first run came from editing the chip tree during the run and pass on re-run |
| 2026-12-06 | Phase 1 | Language suite runs on rv32 with `SIGO_LANGTEST_TARGET=rv32virt`; `ken` passes 40/40 |
| 2026-12-06 | Phase 1 | First Go program on RV32: hello world with goroutines, channels and `time.Sleep` runs on `qemu-system-riscv32 -machine virt -bios none` and exits 0 through semihosting. Fixes on the way: DRAM capped at 120 MB (QEMU puts the device tree after the image), `.data` load address aligned to its address so the startup copy is skipped |
| 2026-12-06 | Toolchain | Smoke test passes: a picolibc program (`printf`, `snprintf` with `%f`, `malloc`, 64-bit division, soft-float doubles) compiles with clang 21 and links with ld.lld for rv32imc and rv32imac; no undefined symbols, no A-extension instructions in the rv32imc image, compiler-rt helpers (`__divdi3`, `__muldf3`, ...) resolved. Not run: no `qemu-system-riscv32` installed |
| 2026-12-06 | Toolchain | Sysroots `rv32imc-ilp32` (C3) and `rv32imac-ilp32` (C6) build unchanged through `sysroot.mk`: picolibc, compiler-rt builtins, lwIP, mbedTLS |
| 2026-12-06 | Toolchain | Language suite (lower stage) after the LLVM rebuild: 2228 pass, 18 expected failures, 99.2% parity, no regressions |
| 2026-12-06 | Toolchain | Bundled Xtensa backend: `+windowed` emits `entry`/`retw` (call0 is the default); CPUs `esp32` and `esp32s2` exist, `esp32s3` does not |
| 2026-12-06 | Toolchain | LLVM rebuilt with ARM, RISCV and experimental Xtensa; `llc` generates code for `riscv32` (+m,+c), `xtensa` and `thumbv7em`; sigoc relinked. The bundled clang/lld build uses the same target lists |
| 2026-12-06 | Hardware | Factory flash backed up (4 MB, SHA-256 e14d4890...c5e6) to `~/esp32c3-devkitm1-v1.6-factory.bin`; restore with `esptool write-flash 0 <file>` |
| 2026-12-06 | Hardware | Factory firmware: RainMaker `led_light` 1.1 on an ESP-IDF v4.3-beta2 bootloader. Partitions: nvs 0x10000, otadata 0x16000, phy_init 0x18000, ota_0 0x20000 and ota_1 0x1B0000 (1.5625 MB each), fctry 0x340000, coredump 0x350000 |
| 2026-12-06 | Hardware | ESP32-C3 (QFN32) revision v0.3, embedded 4 MB XMC flash (ID 0x204016), 40 MHz crystal, secure boot and flash encryption off; console is a CP210x bridge on `/dev/ttyUSB0` |
| 2026-12-06 | Hardware | Test board is an ESP32-C3-DevKitM-1 v1.6 (ESP32-C3-MINI-1 module, built-in PCB antenna); first flashing path is the ROM serial loader over its USB-to-UART bridge |
| 2026-12-06 | Planning | Plan and tracker created; decisions recorded; Phase 0 started |
| 2026-12-06 | Survey | Bundled llvm-project includes the Xtensa backend (experimental); SiGo builds only ARM today |
| 2026-12-06 | Survey | `src/internal/goarch` already has `riscv` stubs; runtime arch contract is the `//sigo:extern` hooks |
