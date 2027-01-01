# SiGo Documentation

<!-- toc -->
**Contents**

- [Guides](#guides)
- [Examples](#examples)
- [Related repositories](#related-repositories)
<!-- /toc -->

SiGo compiles Go to bare-metal firmware for microcontrollers. Start with the quickstart, then use the other guides as reference.

## Guides

| Guide | What it covers |
| --- | --- |
| [Getting Started](quickstart.md) | Checking your setup, running a program in QEMU with no hardware, unit testing on an emulated Cortex-M7 (`sigoc test`), setting up a hardware project, and using board support packages |
| [Device Programming](flashing.md) | `sigoc flash`: building and flashing in one step or flashing prebuilt `.elf`/`.bin`/`.hex`/`.uf2` images, the `target.yaml` schema, external QSPI flash loaders, and the programmer backends (J-Link, probe-rs, OpenOCD, UF2, DFU, QEMU, …) |
| [Language, Directives & Packages](language-and-directives.md) | `//sigo:*` and `//go:*` directives, inline `asm`, `volatile` and other embedded packages, stack sizing and custom linker scripts, and the supported standard library |
| [Native C Interoperability & CGo](c-interop.md) | Clang-backed `import "C/..."` header imports and unified `import "C"` CGo, structs/unions/bitfields/macros, zero-overhead calls & LLVM bitcode inlining, variadics, `//export`, `--safety=strict` `noescape` borrows, `modules.C`, and `sigoc lsp` |
| [Manual Memory Management](memory-management.md) | Scoped bump arenas (`arena`), ownership-typed manual memory (`mem.Box`, `Slice`, `Chan`, `Map`), `HasPointers` & `NoEscape` helpers, `--gc=none`, and `-tags memcheck` UAF detection |
| [Compile-Time Memory Safety](memory-safety.md) | Borrow checker (`--safety=check\|strict`), `mem.Ref`/`Mut`/`RefSlice`/`MutSlice`, `//sigo:affine` & `//sigo:drop` RAII, `//sigo:ro`/`mut`/`lifetime`, `//sigo:safe`/`trusted`, `safe/*` zero-GC stdlib, and IDE ownership hints |
| [Debugging](debugging.md) | `sigoc gdb` for one-command GDB sessions on hardware or QEMU, the `gdb.py` pretty-printer, and goroutine-aware debugging in SEGGER Ozone (`rtos.js`) |
| [AI Coding Agents](ai-agents.md) | `sigoc mcp`: registering the MCP server with Claude Code, Cursor, Codex and JetBrains agents, the tools it offers for building, flashing, testing, debugging and reading serial output, its safety flags, and sharing debug sessions with the IDE through `sigoc daemon` |

## Examples

The [`examples`](../examples) directory has firmware for boards from Adafruit, Arduino, Espressif, Microchip, Nordic, Raspberry Pi, ST, Waveshare, and QEMU. Some have their own guides:

- [RP2350 examples](../examples/raspberrypi/rp2350/README.md): Arm and RISC-V SMP, mixed Arm + RISC-V AMP, choosing each core's architecture, and the linker scripts multi-image firmware needs.
- [QEMU memory-safety example](../examples/qemu/mps2an500/memory-safety): zero-GC (`gc: none`, `safety: strict`) telemetry pipeline demonstrating `//sigo:safe`, `mem.Ref`/`Mut`/`RefSlice`/`MutSlice`, `//sigo:affine`/`//sigo:drop` RAII, `safe/sync.Mutex[T]`, `//sigo:lifetime`, and the `safe/*` standard library.

For an example of advanced firmware, see [`sigo-arduino-giga-r1-example`](https://github.com/waj334/sigo-arduino-giga-r1-example), a complete dual-core application for the Arduino GIGA R1 WiFi. The Cortex-M7 runs the application and the network stack (HTTPS over TLS, plus MQTT), and the Cortex-M4 runs the CYW4343W Wi-Fi driver, connected over IPC. It also drives the touch display, provisions the ATECC608A secure element, and uses external SDRAM and QSPI flash.

## Related repositories

| Repository | Go module | Contents |
| --- | --- | --- |
| [chip](https://github.com/waj334/chip) | `pkg.si-go.dev/chip` | Chip definitions, startup code, and the HAL for each supported MCU |
| [board](https://github.com/waj334/board) | `pkg.si-go.dev/board` | Board support packages: pin names, on-board LEDs and buttons, default buses, and integrated radios and displays |
| [drivers](https://github.com/waj334/drivers) | `pkg.si-go.dev/drivers` | Device drivers for peripherals, built on the `chip` HAL interfaces |
