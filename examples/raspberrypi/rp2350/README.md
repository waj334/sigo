# RP2350 examples

The RP2350 has two Arm Cortex-M33 cores and two Hazard3 RISC-V cores. Only two
run at a time: each of the chip's two core slots runs either its Cortex-M33 or
its Hazard3. SiGo can target either architecture and can run the two slots
as one SMP system or as two independent programs, including one Arm and one
RISC-V.

All examples were written for the Pimoroni Plasma 2350 W (LED on GPIO17, the
green channel of the active-low RGB LED) and report over USB CDC. A 1200-baud
touch on the CDC port reboots into the UF2 bootloader, so `sigoc flash` works
without pressing BOOTSEL.

| Example | Cores | What it shows |
| --- | --- | --- |
| [`smp-usb`](smp-usb) | 2 × Cortex-M33, SMP | One Go program scheduled across both Arm cores: unpinned workers, a goroutine pinned to Core 1, cross-core atomics and mutexes, stop-the-world GC |
| [`smp-riscv`](smp-riscv) | 2 × Hazard3, SMP | The same on both RISC-V harts, plus per-hart `mhartid`/`misa` checks from pinned goroutines and RV32 AMO and 64-bit atomics |
| [`amp-mixed`](amp-mixed) | 1 × Cortex-M33 + 1 × Hazard3, AMP | Two independent Go programs, one per architecture, exchanging messages over a shared SRAM ring and SIO doorbells. `target.yaml` runs Arm on Core 0; `target-rv0-arm1.yaml` runs RISC-V on Core 0 |

## Selecting the architecture

### The `--cpu` targets

The architecture is picked by the CPU target, in `target.yaml` (`cpu:`) or on
the command line (`--cpu`):

| | `rp2350` | `rp2350-riscv` |
| --- | --- | --- |
| Cores | Cortex-M33 | Hazard3 (`-mcpu=rp2350-hazard3`: `rv32imac` + bit-manipulation and `Zc*` compressed extensions) |
| `float:` | `hardfp` (FPv5-SP) or `softfp` | `softfp` only; Hazard3 has no FPU (`ilp32` ABI) |
| Sysroot | `armv8m.main-fp` | `rv32imac-ilp32` |
| Build tags | `rp2350`, `arm`, `cortexm`, `cortexm33`, `thumb` | `rp2350`, `rp2350_riscv`, `riscv`, `rv32`, `hazard3` |
| UF2 family ID | `0xe48bff59` | `0xe48bff5a` |
| J-Link device | `RP2350_M33_0` | `RP2350_RV32_0` |

Both targets share one HAL, `pkg.si-go.dev/chip/platform/raspberrypi/rp2350`,
so the same application code builds for either. Architecture-specific code
goes in files constrained with `//go:build arm` or `//go:build riscv`. The
`smp-riscv` example's inline `csrr` reads, for example, only build for RISC-V.

### How a core ends up in an architecture

- **Core 0** runs whatever the boot image asks for. SiGo puts a PICOBIN
  `IMAGE_DEF` block in the first 4 KB of every RP2350 image, marked as an Arm
  or a RISC-V executable to match `cpu:`. The RP2350 bootrom reads it and, if it
  names the other architecture, switches the cores to that architecture and
  reboots into the image. Nothing needs configuring.
- **Core 1 in an SMP image** is started by the runtime, in the same
  architecture as Core 0, through the bootrom's SIO FIFO launch handshake.
- **Core 1 in a mixed AMP image** is switched by your Core 0 program. It sets
  Core 1's bit in `OTP.ARCHSEL`, warm-resets Core 1 through the power-state
  machine (PSM), then launches it with the same FIFO handshake:

  ```go
  // Core 0 is Arm: boot a Hazard3 image linked at 0x10080000 on Core 1.
  rp2350.LaunchCore1RISCVImage(0x10080000)

  // Core 0 is RISC-V: boot a Cortex-M33 image whose vector table is at 0x10080000.
  rp2350.LaunchCore1ARMImage(0x10080000)
  ```

  `rp2350.IsCoreRISCV(core)` reports a core's current architecture from
  `OTP.ARCHSEL_STATUS`.

## SMP: one program on both cores

Set `cpu:` and that's all. Both cores run the same image, so they're always the
same architecture:

```yaml
# smp-riscv/target.yaml
cpu: rp2350-riscv
float: softfp
opt: z
output: build/smp-riscv.elf
flash:
  programmer: uf2
```

- SiGo adds the `smp` build tag automatically because the RP2350 has two cores.
  Build with `--tags nosmp` to run on Core 0 only.
- The scheduler spreads goroutines across both cores. `runtime.PinToCore(n)`
  pins the calling goroutine, `runtime.CoreID()` returns the current core, and
  `runtime.NumCPU()` returns 2.
- Cross-core locks are SRAM spinlocks: `LDREX`/`STREX` on Arm, `amoswap.w` on
  RISC-V. The SIO hardware spinlocks aren't used because of RP2350 erratum E2.
  Wakeups between cores use SIO doorbell interrupts.

## AMP: a separate program on each core

List the cores under `cores:`. Each entry is built as its own image with its
own `package`, `cpu`, `float` and `tags`, inheriting anything it doesn't set
from the top level:

```yaml
# amp-mixed/target.yaml
opt: z
output: build/amp-mixed.elf      # the combined image
flash:
  programmer: uf2
cores:
  - name: core0
    package: ./core0
    cpu: rp2350                   # Cortex-M33
    float: hardfp
    tags: [nosmp]
    output: build/core0.elf
  - name: core1
    package: ./core1
    cpu: rp2350-riscv             # Hazard3
    float: softfp
    tags: [nosmp]
    output: build/core1.elf
    flash:
      reset: false
```

- **The first entry is Core 0.** Its image is the one the bootrom boots, and
  the combined image is flashed with its settings, including its UF2 family ID.
- **Every core needs `nosmp`.** Without it, each image would try to start
  Core 1 as an SMP secondary. The AMP APIs (`LaunchCore1*Image`,
  `rp2350.SIODoorbell`) only exist in `nosmp` builds.
- **Each core runs its own runtime.** It has its own scheduler, heap and
  garbage collector. Core 1's `runtime.CoreID()` is 0 inside its own program;
  use `rp2350.HardwareCoreID()` for the physical core.
- **`flash: reset: false` on Core 1** stops sigoc from resetting the chip when
  that core's image is flashed on its own. Core 1 only runs once Core 0
  launches it.

`sigoc build` builds every core and then merges the images, Arm and RISC-V
ELFs alike, into the top-level `output`. `--core <name>` builds or flashes a
single core.

```sh
cd amp-mixed
sigoc build                            # core0.elf, core1.elf -> amp-mixed.elf
sigoc build -c target-rv0-arm1.yaml    # RISC-V on Core 0, Arm on Core 1
sigoc build --core core1               # just Core 1's image
sigoc flash                            # build, combine and flash over UF2
```

## Linker requirements

### SMP

None. The chip's default linker script (`linker_rp2350.ld` or
`linker_rp2350_riscv.ld`, picked by `cpu:`) gives the image all 4 MB of flash
and 520 KB of SRAM and places the PICOBIN block. SiGo defines `NUM_CORES` for
the linker, which sizes per-core stacks such as RISC-V's per-hart trap stacks.

If you supply your own `target.ld` for an SMP image, keep the
`POST_VECTOR_SECTIONS` define shown below. Without it the bootrom finds no
`IMAGE_DEF` and won't boot the image.

### AMP

Each core's package needs a `target.ld` next to its sources. The memory map
below is the one all the `amp-mixed` scripts use:

| Region | Core 0 image | Core 1 image |
| --- | --- | --- |
| Flash | `0x10000000`, 512 KB | `0x10080000`, 512 KB |
| SRAM | `0x20000000`, 256 KB (SRAM0–3) | `0x20040000`, 256 KB (SRAM4–7) |
| Shared IPC | `0x20080000`, 8 KB (SRAM8–9) | `0x20080000`, 8 KB (SRAM8–9), the same memory |

```ld
MEMORY
{
    FLASH (rx)  : ORIGIN = 0x10080000, LENGTH = 512K   /* this core's own window */
    SRAM  (rwx) : ORIGIN = 0x20040000, LENGTH = 256K   /* this core's own window */
    IPC   (rwx) : ORIGIN = 0x20080000, LENGTH = 8K     /* identical in both images */
}

REGION_ALIAS("TEXT",  FLASH);
REGION_ALIAS("RAM",   SRAM);
REGION_ALIAS("HEAP",  SRAM);
REGION_ALIAS("STACK", SRAM);

/* ... the .flash/.sram sections from the chip's default script ... */

#define IPC_REGION IPC
__stack_size = 8K;
#define POST_VECTOR_SECTIONS . = ALIGN(4); KEEP(*(.picobin_block))
#include <program.ld>
```

The same script text works for either architecture: `#include <program.ld>`
resolves to the Cortex-M or the RV32 version from `cpu:`. The rules:

1. **Flash windows must not overlap.** Core 0's image starts at `0x10000000`,
   where the bootrom looks for a boot image. Core 1's `FLASH` origin must equal
   the address Core 0 passes to `LaunchCore1RISCVImage` or
   `LaunchCore1ARMImage`, so keep the two in sync.
2. **SRAM windows must not overlap.** Each image's data, BSS, heap and stacks
   belong to its own runtime and garbage collector; overlapping them corrupts
   both programs.
3. **The IPC region must be identical in both scripts**, with the same origin
   and length, and both must `#define IPC_REGION IPC`. `program.ld` then emits a
   `NOLOAD` `.ipc_shared` section there. `NOLOAD` means neither image's startup
   code clears or initializes it; the producer side sets the rings up
   (`InitProducer`) and the other side attaches (`AttachConsumer`).
4. **Shared variables must have the same address and layout in both images.**
   Put exactly one variable in `.ipc_shared` in each program, of the same type
   from a package both import (`amp-mixed/messages`):

   ```go
   //sigo:section .ipc_shared
   var sharedIPC messages.SharedLayout
   ```

   Arm and RISC-V are both 32-bit little-endian here, so fixed-size fields
   (`uint32`, arrays of them) have the same layout on both. Don't put
   pointers, slices, strings, maps or interfaces in shared memory: they'd
   point into the other core's private heap.
5. **Both images need the PICOBIN block** (the `POST_VECTOR_SECTIONS` define),
   within their first 4 KB:
   - Core 0's lets the bootrom boot it in the right architecture.
   - A RISC-V Core 1 image's block holds its entry point and initial stack
     pointer, which `LaunchCore1RISCVImage` reads.
   - An Arm Core 1 image is launched from its vector table instead (initial SP
     and reset handler) at the start of its flash window.
6. **A RISC-V Core 1 image's flash origin must be 256-byte aligned.**
   `LaunchCore1RISCVImage` sets Core 1's `mtvec` to the image base rounded up
   to 256 bytes, which is where the RV32 trap vectors are linked.
7. **Set `__stack_size` in each image.** It's the main stack size per core;
   `program.ld` reserves `__stack_size × NUM_CORES`, and `NUM_CORES` is 1 in a
   `nosmp` image. It must be 8-byte aligned on Arm and 16-byte aligned on
   RISC-V.

## Building and flashing

From an example's directory:

```sh
sigoc build              # writes build/<example>.elf under examples/
sigoc flash              # builds, then flashes over USB (UF2)
```

The images are standard ELF files, so SWD probes work too. Use J-Link device
`RP2350_M33_0` for Arm images and `RP2350_RV32_0` for RISC-V; `sigoc gdb`
picks the right one from `cpu:`.
