# RP2350 Hazard3 RISC-V Support Plan

SiGo supports the Raspberry Pi RP2350's dual Hazard3 RISC-V cores (`--cpu rp2350-riscv`) alongside its Cortex-M33 cores (`--cpu rp2350`), sharing all 45 SVD peripherals and 16 RP2350 HAL drivers under `pkg.si-go.dev/chip/platform/raspberrypi/rp2350` and enabling pure Hazard3 single-core, dual-core SMP, and mixed ARM + RISC-V AMP builds. Verified end-to-end on a Pimoroni Plasma 2350 W over USB CDC/UF2 and SEGGER J-Link V12 SWD.

## Overview

| Phase | Scope | Status | Exit criteria |
| --- | --- | --- | --- |
| 0 | Hardware inspection and 4 MB QSPI flash backup | Done | Full flash backup saved via J-Link (`~/plasma2350w-backup.bin`, SHA-256 `6cc04156...fc652`); bootrom UF2/PICOBOOT verified in mask ROM |
| 1 | Shared RP2350 path (`chip/platform/raspberrypi/rp2350`) and multi-arch TableGen | Done | `rp2350` ARM and `rp2350-riscv` Hazard3 build cleanly from shared path; `boardgen`, `board`, `drivers`, and `examples` updated |
| 2 | Hazard3 architecture and single-core `rp2350-riscv` bring-up | Done | `Hazard3` (`-mcpu=rp2350-hazard3`), RISC-V Picobin `IMAGE_DEF` (`1BS_ENTRY_POINT`), `Xh3irq` CSRs, `SIO.MTIME` tick, and RISC-V `ResetUSBBoot` verified |
| 3 | RV32 dual-core SMP and Hazard3 Core 1 launch | Done | `rv32` SMP runtime (`mhartid`, `amoswap` spinlocks, per-hart trap stacks, STW `HandleIPI`) + `SIO.FIFO` Core 1 launch & `SIO_IRQ_BELL` IPIs verified |
| 4 | Flashing, SWD debugging, and mixed ARM + RISC-V AMP | Done | UF2 (`0xe48bff5a`), J-Link SWD (`RP2350_RV32_0`), `probe-rs`, OpenOCD, `sigoc gdb`, heterogeneous `EM_ARM` + `EM_RISCV` `CombineELF`, and `OTP.ARCHSEL` + `PSM` Core 1 switching |
| 5 | Hardware verification on Plasma 2350 W | Done | Single-core HAL, dual-core `smp-usb`, J-Link SWD debug/flash without reset pin, and mixed ARM + Hazard3 AMP verified on Plasma 2350 W |

## Decisions

| Date | Decision | Choice |
| --- | --- | --- |
| 2026-12-06 | Target CPU selector | `--cpu rp2350-riscv` for Hazard3 RISC-V; `--cpu rp2350` remains Cortex-M33; both define build tag `rp2350` |
| 2026-12-06 | Shared HAL module path | `pkg.si-go.dev/chip/platform/raspberrypi/rp2350/...` shared by ARM and RISC-V |
| 2026-12-06 | Mixed-architecture AMP | Supported: `CombineELF` merges `EM_ARM` + `EM_RISCV`, and `rp2350.LaunchCore1RISCVImage` / `LaunchCore1ARMImage` switch Core 1 ISA via `OTP.ARCHSEL` + `PSM` warm reset |
| 2026-12-06 | LLVM target & sysroot | Bundled LLVM `rp2350-hazard3` (`rv32imac` + `B`/`Zbkb` + `Zca`/`Zcb`/`Zcmp`, `ilp32` soft-float) paired with `rv32imac-ilp32` sysroot |
| 2026-12-06 | Bootloader safety | Full 4 MB QSPI flash backed up to `~/plasma2350w-backup.bin`; sector erase only (`0x10200000+` verified byte-for-byte unchanged); J-Link uses SWD `<ndmreset>` without needing `nRESET` |

## Phase checklists

### Phase 0: Groundwork & Flash Backup
- [x] Verify connected Plasma 2350 W (`2e8a:000f` on `/dev/ttyACM0`) and SEGGER J-Link V12 (`1366:1020`, SWD, 3.3 V)
- [x] Back up full 4 MB QSPI flash (`0x10000000..0x10400000`) to `~/plasma2350w-backup.bin` (`6cc04156a6ebff672169e79952bd64664256bb17058e7d504f08b416691fc652`)
- [x] Verify RISC-V bootrom lookup pointers in live RP2350 mask ROM (`*uint16(0x7DFA) = 0x75C2`, `*uint16(0x7DF8) = 0x75FE`, table `0x7CD4`)

### Phase 1: Shared RP2350 Path & Multi-Arch TableGen
- [x] Add optional `Variant.arch` override in `chip/base.td`, `cmd/tablegen-csp`, and `sigo/builder`
- [x] Emit arch-guarded `isr_<variant>.S`, `interrupts_<variant>.go`, `init_<family>.go` (`arm && !riscv` vs `riscv`), and multi-arch `reg/*/peripheral.go` in `cmd/tablegen-csp`
- [x] Relocate `chip/arm/cortexm/platform/raspberrypi/rp2350` -> `chip/platform/raspberrypi/rp2350` with `arch_arm.go` and `arch_riscv.go`
- [x] Update `cmd/boardgen`, `cyw4343w.td` (`cache.NoCache`), regenerate RP2350 boards in `board/`, and update imports in `drivers/` and `examples/`

### Phase 2: Hazard3 Architecture & Single-Core `rp2350-riscv`
- [x] Add `Hazard3` (`rp2350-hazard3`) in `chip/riscv/family.td` and `SetPriority` hook on `rv32.Interrupt`
- [x] Add `RP2350RiscvVariant` in `chip/platform/raspberrypi/rp2350/def/platform.td`
- [x] Add `picobin_rp2350_riscv.S` (`EXE_CPU_RISCV` + `1BS_ENTRY_POINT` pointing to `_start` and `__stack_top`)
- [x] Implement Hazard3 `Xh3irq` (`meiea`, `meipra`, `meinext`, `meicontext`) and `SIO.MTIME` 1 kHz scheduler tick
- [x] Implement RISC-V bootrom `ResetUSBBoot` (`0x7DFA`, `RT_FLAG_FUNC_RISCV`) and watchdog `SystemReset`

### Phase 3: RV32 Dual-Core SMP & Hazard3 Multicore
- [x] Add `multicore_smp.go`, `multicore_spin.go`, and `_rv32_start_secondary` (`start.S`) to `chip/riscv/rv32` (`mhartid`, `amoswap.w.aq`/`rl` SRAM spinlocks, `Xh3power` `h3.block`/`h3.unblock` hooks, migration-safe `InterruptStatus`/`gosched`/`EnableInterrupts`)
- [x] Update `chip/riscv/rv32/program.ld` and `trap.S` for per-hart trap stacks (`TRAP_STACK_SIZE * NUM_CORES`), per-hart `inTrap`/`switchPending`/`trapFrameSP`, and `runtime.currentCPUSlot()`, plus SMP-safe `runtime.getg`
- [x] Implement `smp_riscv.go` in `chip/platform/raspberrypi/rp2350` (`SIO.FIFO` Core 1 launch + `SIO_IRQ_BELL` IPI handler + Core 1 `MTIMECMP` scheduler tick)

### Phase 4: Flashing, SWD Debug, & Mixed ARM + RISC-V AMP
- [x] Verify UF2 (`0xe48bff5a`), J-Link SWD (`RP2350_RV32_0`), `probe-rs` (`RP235x`), OpenOCD (`rp2350-riscv.cfg`), and `sigoc gdb` (`JLinkGDBServerCLExe` + `gdb-multiarch`)
- [x] Support heterogeneous `EM_ARM` + `EM_RISCV` inputs in `elfimg.CombineELF`
- [x] Add `amp.go` (`LaunchCore1RISCVImage`, `LaunchCore1ARMImage`, `IsCoreRISCV`) and `ipc_amp.go` (`SIODoorbell`) in `chip/platform/raspberrypi/rp2350`, plus `examples/raspberrypi/rp2350/amp-mixed`

### Phase 5: Hardware Verification on Plasma 2350 W
- [x] Single-core `rp2350-riscv` (`--tags nosmp`) GPIO LED + USB CDC + 1200-baud `ResetUSBBoot` UF2 flashing (`NumCPU=1 GOMAXPROCS=1 core0_jobs=500 core1_jobs=0 atomic64=OK gc=5`)
- [x] Dual-core `rp2350-riscv` `smp-usb` (`NumCPU=2 GOMAXPROCS=2 core0_jobs=754 core1_jobs=845 pin1_ticks=97 pin_drift=0 mutex=1599 atomic64=OK gc=16` + 1200-baud UF2 reboot from Hazard3 mode)
- [x] J-Link SWD attach/flash/readback on `RP2350_RV32_0` via `<ndmreset>` without hardware reset pin (`sigoc flash -p jlink --erase sector` + `JLinkGDBServerCLExe` + `gdb-multiarch`)
- [x] Mixed-core AMP (`examples/raspberrypi/rp2350/amp-mixed`: verified both orientations — `target.yaml` with Core 0 Cortex-M33 + Core 1 Hazard3 RISC-V, and `target-rv0-arm1.yaml` with Core 0 Hazard3 RISC-V + Core 1 Cortex-M33 `hardfp` `cpacr=0xf0c000` — exchanging lock-free `drivers/ipc` rings over `.ipc_shared` SRAM + `SIO` doorbells)
- [x] Verify upper flash `0x10200000..0x10226000` matches `~/plasma2350w-backup.bin` byte-for-byte and QEMU `rv32virt` / ESP32-C3 regression builds pass

## Progress log

| Date | Area | Note |
| --- | --- | --- |
| 2026-12-06 | Phase 0 | Backed up Plasma 2350 W 4 MB flash via J-Link SWD (`~/plasma2350w-backup.bin`, SHA-256 `6cc04156...fc652`) and verified RISC-V bootrom table pointers at `0x7DF8`/`0x7DFA` |
| 2026-12-06 | Phase 1 | Added per-variant `Architecture` support to `base.td`/`tablegen-csp`/`builder`, moved RP2350 CSP & 16 HAL packages to `pkg.si-go.dev/chip/platform/raspberrypi/rp2350`, and regenerated all RP2350 boards |
| 2026-12-06 | Phase 2 | Implemented `Hazard3` (`rp2350-hazard3`), `RP2350-RISCV` variant (`0xe48bff5a`, `RP2350_RV32_0`), `picobin_rp2350_riscv.S`, `Xh3irq` interrupt controller, `SIO.MTIME` tick, and RISC-V `ResetUSBBoot` |
| 2026-12-06 | Phase 3 | Implemented generic RV32 dual-core SMP (`trap.S`, `start.S`, `program.ld`, `multicore_smp.go`, `multicore_spin.go`), fixed cross-hart migration race in `rv32.InterruptStatus` and `runtime.getg`, and wired RP2350 Hazard3 Core 1 `SIO.FIFO` + `SIO_IRQ_BELL` SMP |
| 2026-12-06 | Phase 4 | Enabled `EM_ARM` + `EM_RISCV` merging in `elfimg.CombineELF`, added `rp2350.LaunchCore1RISCVImage`/`SIODoorbell` (`OTP.ARCHSEL` + `PSM` warm reset), and created `examples/raspberrypi/rp2350/amp-mixed` |
| 2026-12-06 | Phase 5 | Verified single-core Hazard3, dual-core Hazard3 SMP (`smp-usb`), J-Link SWD `<ndmreset>` flash & GDB attach without `nRESET`, 1200-bps `ResetUSBBoot`, mixed Cortex-M33 + Hazard3 AMP (`amp-mixed`), and byte-for-byte preservation of upper flash on Plasma 2350 W |
