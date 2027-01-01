# Device Programming (`sigoc flash`)

<!-- toc -->
**Contents**

- [Quick Start](#quick-start)
  - [Build and Flash a Package](#build-and-flash-a-package)
  - [Flash a Prebuilt Image](#flash-a-prebuilt-image)
- [How Target Metadata Is Resolved](#how-target-metadata-is-resolved)
- [Project Configuration (`target.yaml` or Custom YAML)](#project-configuration-targetyaml-or-custom-yaml)
- [Supported Programmer Backends](#supported-programmer-backends)
  - [Host USB Permissions & Drivers (DFU, HalfKay, Serial)](#host-usb-permissions--drivers-dfu-halfkay-serial)
  - [Multi-Device Disambiguation (`--device-id`)](#multi-device-disambiguation---device-id)
  - [Backend Examples](#backend-examples)
- [External Flash, QSPI & Multi-Bank Images](#external-flash-qspi--multi-bank-images)
  - [Zero-Install CMSIS `.FLM` Loaders](#zero-install-cmsis-flm-loaders)
  - [Disjoint Segment Extraction & Safety Checks](#disjoint-segment-extraction--safety-checks)
  - [Fast Code-Only Iteration (`--skip-region`)](#fast-code-only-iteration---skip-region)
- [Defining Programmer Metadata in TableGen (`platform.td`)](#defining-programmer-metadata-in-tablegen-platformtd)
- [CLI Reference](#cli-reference)
<!-- /toc -->

`sigoc flash` programs target hardware (or runs emulated targets in QEMU) either by building a Go package from source and immediately flashing it, or by flashing a prebuilt `.elf`, `.bin`, `.hex`, or `.uf2` image directly.

---

## Quick Start

### Build and Flash a Package

`sigoc flash` accepts all `sigoc build` flags:

```sh
# Explicit CLI flags
sigoc flash --cpu=stm32h747xi --float=hardfp -g -O0 --stack-size=32768 .

# Or using project defaults from target.yaml in the module root
sigoc flash .

# Or using an explicit custom target YAML (positional, -c / --config, or --target)
sigoc flash configs/provision.yaml
sigoc flash -c configs/provision.yaml ./cmd/app
sigoc flash --target configs/provision.yaml
```

When `-o` / `output:` is not set, `sigoc flash` builds into a temporary directory, programs the target, and cleans up automatically.

### Flash a Prebuilt Image

Pass an existing `.elf`, `.bin`, `.hex`, or `.uf2` file (or `--image <path>`) to skip compilation:

```sh
# SiGo-built ELF (reads embedded .sigo.target metadata automatically)
sigoc flash ./bin/firmware.elf

# Prebuilt raw binary (requires target metadata or explicit --address + --device)
sigoc flash ./bin/firmware.bin --cpu=stm32h747xi

# Inspect staged configuration files and exact tool commands without touching hardware
sigoc flash ./bin/firmware.elf --dry-run
```

---

## How Target Metadata Is Resolved

Configuration merges four layers from lowest to highest precedence:

1. **Embedded `.sigo.target` ELF section / TableGen (`platform.td`)**
   - Every ELF linked by `sigoc` embeds a non-allocatable `.sigo.target` JSON section (`sh_flags = 0`, **0 bytes** in target flash/RAM) containing the resolved CPU, architecture, floating-point mode, optimization level (`optimization`), memory map (`nonVolatile` flash regions vs. volatile RAM), and `FlashConfig` programmer defaults from `chip` TableGen.
   - Because SiGo-built ELFs carry `.sigo.target`, `sigoc flash firmware.elf` works even outside a Go module without passing `--cpu`.
   - **Foreign ELFs and raw `.bin` / `.hex` / `.uf2` files** do not have `.sigo.target`, so `sigoc flash` requires either `target.yaml` or explicit CLI flags (`--cpu` / `--device`, plus `--address` for raw `.bin` files when no target memory map is known).
2. **Package-level `target_<cpu>.yaml` / `target_<tag>.yaml`**
   - Imported board/platform packages can provide build-tagged defaults matching SiGo's `linker_<cpu>.ld` / `target_<cpu>.ld` convention.
3. **Target YAML (`target.yaml`, positional `<file>.yaml`, `-c` / `--config`, or `--target`)**
   - Project-level overrides at the Go module root (paired with `target.ld`) or an explicitly specified YAML file.
4. **CLI flags** (`sigoc build` / `sigoc flash`)
   - Explicit command-line flags always take highest precedence.

---

## Project Configuration (`target.yaml` or Custom YAML)

Placing an optional `target.yaml` (or `target.yml`) at the module root provides defaults automatically, or you can maintain multiple configurations (for example, `configs/dev.yaml` and `configs/provision.yaml`) and pass any YAML file to `sigoc build` or `sigoc flash` positionally, via `-c` / `--config`, or via `--target`. Relative paths inside nested YAML files resolve relative to the YAML's directory first and fall back to the Go module root automatically:

```yaml
# Optional build defaults (used by both 'sigoc build' and 'sigoc flash'
# whenever the corresponding CLI flag is not explicitly passed)
package: .                 # Optional default Go package when none is passed on CLI
cpu: stm32h747xi
float: hardfp
debug: true
opt: "0"
stackSize: 32K               # bytes; K, M and G units (1K = 1024) are accepted
coroStackSize: 512
tags:
  - enable_tls
output: ./bin/firmware.elf
regions:                   # Optional memory regions from the chip's memory map
  text: FLASH              # TEXT_REGION: code and read-only data
  ram: SRAM_AXI            # RAM_REGION: data and bss
  heap: SRAM_AXI           # HEAP_REGION
  stack: SRAM_AXI          # STACK_REGION
linkerDefines:             # Optional -DNAME=value for linker scripts and assembly
  EXAMPLE_DEFINE: "1"
modules:                   # Optional external language/SDK modules (e.g. C headers & libraries)
  C:
    - name: hal-sdk        # Optional C/<prefix> filter; omit to apply to all C imports
      cflags:
        - -DUSE_HAL_DRIVER
        - -Ivendor/hal/Inc
      ldflags:
        - -Lvendor/hal/lib
        - -lstm32hal
        - -lmylib.a

# Device programming configuration
flash:
  image: ""                  # Optional prebuilt image path when flashing via YAML without compiling
  programmer: jlink          # auto | jlink | probe-rs | cubeprog | openocd | stlink | dfu | bossac | espserial | esptool | nrfdfu | teensy | uf2 | qemu
  deviceId: ""               # Optional target device selector (COMx, /dev/ttyACM*, USB serial, VID:PID, or UF2 mount)
  probe: ""                  # Optional probe serial, VID:PID, /dev/ttyACM*, or UF2 mount directory
  device: ""                 # Optional global device/chip override
  interface: swd             # swd | jtag
  speed: 4000                # Interface clock in kHz
  erase: sector              # sector (default) | chip | none
  verify: true               # Verify flash after programming (default true)
  reset: true                # Reset and start target after programming (default true)
  skipRegion: []             # Optional sections/regions/addresses to skip (e.g. [".qspi_flash"])

  # External / custom CMSIS .FLM flash algorithms (relative to target.yaml)
  loaders:
    - path: cmsis-loader/at25sf128a_giga_r1.FLM
      alwaysPresent: true    # Base address & size are read automatically from DevDscr
      # name: Custom Name    # Optional override of FlashDevice.name
      # base: 0x90000000     # Optional override of FlashDevice.addr
      # size: 0x01000000     # Optional override of FlashDevice.size

  jlink:
    device: STM32H747XI_M7
    script: qspi.jlinkscript # Optional J-Link script file

  probeRs:
    chip: STM32H747XI
    chipDescription: target/arduino_giga_r1.yaml

  openocd:
    interface: interface/cmsis-dap.cfg
    target: target/stm32h7x_dual_bank.cfg
    extraArgs: []

  dfu:
    vidPid: "2341:0366"
    altSettings:             # Map flash bank base address -> USB DFU altsetting
      0x08000000: 0
      0x90000000: 1

  uf2:
    familyID: 0x00000000     # UF2 family ID (also used by 'sigoc build -o firmware.uf2')

  qemu:
    machine: mps2-an500
    cpu: cortex-m7
    extraArgs: []
```

> **Note on `target/` directories and `probe-rs` YAMLs**: `target.yaml` discovery only matches regular files, so it coexists cleanly with a `target/` directory containing `probe-rs` CMSIS-Pack target descriptions (such as `target/arduino_giga_r1.yaml`). Passing a `probe-rs` chip YAML to `--config` by mistake produces an explicit error directing you to `--chip-description` or `flash.probeRs.chipDescription`.

---

## Supported Programmer Backends

When `--programmer=auto` (the default), SiGo uses `Target.Flash.DefaultProgrammer` if set (for example, `espserial` on ESP32 targets, `teensy` on PJRC Teensy 4.x, `uf2` on RP2040/RP2350/nRF52, or `qemu` on `mps2an500`), prefers built-in `dfu` when a matching USB DFU bootloader is connected on USB with no SWD/JTAG debug probe attached, or selects the first available backend matching the target's metadata in priority order: `jlink`, `probe-rs`, `cubeprog`, `openocd`, `stlink`, `dfu`, `bossac`, `espserial`, `esptool`, `nrfdfu`, `teensy`, `uf2`.

| Backend (`-p`) | Host Tool | Env Override | Supported Formats | Notes / External Flash Support |
| --- | --- | --- | --- | --- |
| `jlink` | `JLinkExe` / `JLink.exe` | `$JLINK` | `.elf`, `.hex`, `.bin` | Automatic CMSIS `.FLM` (`JLinkDevices.xml` staged) |
| `probe-rs` | `probe-rs` | `$PROBE_RS` | `.elf`, `.hex`, `.bin`, `.uf2` | Automatic CMSIS `.FLM` (target YAML or `.FLM` synthesis) |
| `cubeprog` | `STM32_Programmer_CLI` | `$STM32_PROGRAMMER_CLI` | `.elf`, `.hex`, `.bin` | Automatic CMSIS `.FLM` (stages `.stldr` via `-el`) |
| `openocd` | `openocd` | `$OPENOCD` | `.elf`, `.hex`, `.bin` | Needs an OpenOCD build with a `cmsis_flash` driver for `.FLM` |
| `stlink` | `st-flash` | `$ST_FLASH` | `.elf`, `.hex`, `.bin` | Internal STM32 flash only |
| `dfu` | Built-in USB DFU 1.1 & ST DfuSe 1.1a | `$DFU_UTIL` (optional external `dfu-util` override) | `.elf`, `.bin` | Auto-parses DfuSe sector maps & `dfu.altSettings`; readback verify & `:leave` |
| `bossac` | `bossac` (PATH, BOSSA install dir, or Arduino packages) | `$BOSSAC` | `.elf`, `.bin` | Internal SAMD/SAMx5x flash via 1200-bps SAM-BA auto-reset |
| `espserial` | Built-in Espressif ROM serial / USB-Serial-JTAG flasher | — | `.elf` | ESP32, ESP32-C3, ESP32-C6, ESP32-S2, ESP32-S3 (deflated write + MD5 verify) |
| `esptool` | `esptool` / `esptool.py` | `$ESPTOOL` | `.elf` | External Espressif serial flasher alternative |
| `nrfdfu` | Built-in Nordic / Adafruit Serial DFU | — | `.elf`, `.bin` | nRF52840 SLIP/HCI Serial DFU over USB CDC |
| `teensy` | Built-in PJRC HalfKay USB HID loader | — | `.elf`, `.hex` | Teensy 4.0 / 4.1 (134-bps CDC auto-reboot into HalfKay HID `16c0:0478`) |
| `uf2` | Built-in UF2 encoder & volume writer | — | `.elf`, `.bin`, `.uf2` | 1200-bps auto-reset, encodes UF2, writes to `INFO_UF2.TXT` volume |
| `qemu` | `qemu-system-<arch>` | `$QEMU_SYSTEM_ARM`, etc. | `.elf`, `.bin` | Emulated execution with semihosting |

### Host USB Permissions & Drivers (DFU, HalfKay, Serial)

SiGo's built-in `dfu`, `teensy`, `espserial`, `nrfdfu`, and `uf2` backends talk directly to OS USB/HID/CDC interfaces without requiring `libusb`, `dfu-util`, `esptool`, or `teensy_loader_cli`:

#### Linux (`udev` rules)

On Linux, raw USB DFU devices (`/dev/bus/usb/*`, such as STM32 mask-ROM DFU `0483:df11` or Arduino GIGA R1 / Portenta H7 DFU `2341:0366` / `2341:035b`) and USB HID bootloaders (`/dev/hidraw*`, such as Teensy HalfKay `16c0:0478`) default to `root`-only permissions unless granted user access via `udev`:

```sh
# Grant logged-in desktop/console users access to STM32 ROM DFU (0483:df11) and Arduino H7 DFU bootloaders
cat <<'EOF' | sudo tee /etc/udev/rules.d/60-stm32-dfu.rules
SUBSYSTEM=="usb", ATTR{idVendor}=="0483", ATTR{idProduct}=="df11", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="2341", ATTR{idProduct}=="0366", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="2341", ATTR{idProduct}=="035b", MODE="0660", TAG+="uaccess"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger --action=change --subsystem-match=usb
```

For PJRC Teensy HalfKay (`16c0:0478`), install [PJRC's `00-teensy.rules`](https://www.pjrc.com/teensy/00-teensy.rules) into `/etc/udev/rules.d/` (which also sets `ID_MM_DEVICE_IGNORE=1` so `ModemManager` does not probe Teensy CDC ports).

On Linux desktop distributions running `ModemManager` (such as Ubuntu and Fedora), prevent `ModemManager` from opening and sending `AT` probe commands to microcontroller USB CDC / SAM-BA bootloaders (`/dev/ttyACM*`):

```sh
cat <<'EOF' | sudo tee /etc/udev/rules.d/60-sigo-cdc.rules
ACTION!="add|change|move|bind", GOTO="sigo_cdc_end"
ATTRS{idVendor}=="2341", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
ATTRS{idVendor}=="239a", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
ATTRS{idVendor}=="2886", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
ATTRS{idVendor}=="2e8a", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
ATTRS{idVendor}=="303a", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
ATTRS{idVendor}=="1915", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
LABEL="sigo_cdc_end"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger
```

#### Windows (`WinUSB` driver for legacy USB DFU)

- **ESP32 (`usbser.sys`), SAM-BA / nRF52 / RP2040 CDC (`usbser.sys`), UF2 drives (`USBSTOR.SYS`), and Teensy HalfKay (`HidUsb.sys`)** use built-in Windows class drivers automatically with no driver installation.
- **STM32 mask-ROM USB DFU (`0483:df11`, "DFU in FS Mode")** does not embed a Microsoft OS `WINUSB` compatible-ID descriptor in silicon ROM, so a fresh Windows machine leaves the device without a driver (**Device Manager Error Code 28**). Perform a one-time `WinUSB` driver binding as Administrator:
  1. Download and open **[Zadig](https://zadig.akeo.ie/)** (with the board connected in DFU mode).
  2. Select **`DFU in FS Mode`** (`0483:df11`) from the device list (enable *Options -> List All Devices* if already bound to another driver such as `STTub30`).
  3. Select **`WinUSB`** as the target driver and click **Install Driver** (or **Replace Driver**).
  *(Alternatively, installing recent versions of **STM32CubeProgrammer** registers ST's signed WinUSB DFU driver automatically.)*

#### macOS

No driver or kernel extension installation is needed on macOS; `sigoc` accesses USB DFU, HID, and `cu.usbmodem*` / `cu.usbserial*` interfaces natively via IOKit.

### Multi-Device Disambiguation (`--device-id`)

When multiple compatible target devices are connected at the same time, `sigoc` refuses to guess:
- **`sigoc tui`**: Opens an interactive **Select Target Device** modal (also accessible anytime with **`d`**) listing each attached board's port/ID, USB `VID:PID`, hardware serial number, and `[recommended]` match.
- **`sigoc flash` / `sigoc gdb`**: Pass `-d, --device-id <id>` (or set `flash.deviceId` in `target.yaml`) using a serial port (`COM11`, `/dev/ttyACM0`), UF2 mount path (`E:\`), USB serial number (`200364500000`), or `VID:PID[:SERIAL]` (`0483:df11`).

### Backend Examples

```sh
# SEGGER J-Link targeting a specific probe serial number
sigoc flash . -p jlink --probe 602001721

# probe-rs with verification and reset
sigoc flash . -p probe-rs --speed 4000

# USB DFU bootloader (writes internal 0x08000000 to alt 0 and QSPI 0x90000000 to alt 1, then leaves DFU)
sigoc flash ./bin/firmware.elf -p dfu

# Generate a standalone UF2 image during build, or flash directly to a mounted UF2 bootloader drive
sigoc build --cpu=atsamd21g18a -o firmware.uf2 .
sigoc flash firmware.uf2 -p uf2 --probe /media/$USER/ARDUINO

# Run an mps2-an500 image headlessly in QEMU
sigoc flash --cpu=mps2an500 --float=hardfp .
```

---

## External Flash, QSPI & Multi-Bank Images

Firmware images that place read-only assets in external memory (for example, `//sigo:section .qspi_flash` mapped to `0x90000000` in `target.ld`) produce ELF files with disjoint `PT_LOAD` segments across internal flash (`0x08000000`) and external flash (`0x90000000`).

### Zero-Install CMSIS `.FLM` Loaders

SiGo parses standard CMSIS v1.01 `.FLM` ELF files in pure Go (`programmer/flm`), reading the `FlashDevice` struct in section `DevDscr` along with `PrgCode`/`PrgData` and entry symbols (`Init`, `UnInit`, `EraseSector`, `EraseChip`, `ProgramPage`, `Verify`, `BlankCheck`).

From a single `.FLM` entry in `target.yaml` (or `--flash-loader path/to/loader.FLM[@base[:size]]`):

- **J-Link**: Stages a temporary directory containing a generated `JLinkDevices.xml` (`<ChipInfo>` + `<FlashBankInfo LoaderType="FLASH_ALGO_TYPE_CMSIS">`) and the `.FLM` file, setting `exec JLinkDevicesXMLPath=<staged_dir>/` before selecting the device. No manual copying into `~/.config/SEGGER/JLinkDevices/` is required.
- **OpenOCD**: Registers `flash bank <name> cmsis_flash <base> <size> 1 1 $_TARGETNAME <loader.FLM>` before `program`. Upstream OpenOCD has no `cmsis_flash` driver, so this works only with an OpenOCD build that adds one; with upstream OpenOCD, program external flash through J-Link or probe-rs instead.
- **STM32CubeProgrammer**: Stages `<name>.stldr` and passes `-el <staged.stldr>`.
- **probe-rs**: Uses `flash.probeRs.chipDescription` if configured. Otherwise it synthesizes a temporary target, `<chip>-external`, from the `.FLM` binary and the chip's RAM, and downloads the image segment by segment: segments in a loader's range through that target, the rest through probe-rs's built-in chip and its internal-flash algorithm.

Loaders are matched by content, not by name: a `.flm` extension in any case works everywhere, and J-Link gets a staged copy named `.FLM`.

### Running a Program From External Flash

`regions` in `target.yaml` (or `--text-region`, `--ram-region`, `--heap-region` and `--stack-region`) moves code or data into another region of the chip's memory map. An unknown name is an error that lists the valid ones. The image's `.sigo.target` metadata records the regions in use, so the size report and the default load address follow them.

`linkerDefines` (or a repeatable `-D NAME=value`) passes any other define to the linker-script preprocessor and the assembler. These override the chip's defaults and the `//sigo:define` pragmas of the packages being built. Setting one name both through `regions` and through `linkerDefines` is an error. Both keys are also accepted per core, under `cores:`.

A chip usually cannot run from external flash out of reset, so the board package supplies a boot stub that enables memory-mapped mode. On the FANKE FK750M1-VBT6 it is built with the `qspi_boot` tag, which also places it in internal flash ahead of the program:

```yaml
cpu: stm32h750vb
tags: [qspi_boot]
regions:
  text: QSPI
flash:
  loaders:
    - path: build/qspiloader.flm
```

See `examples/st/stm32h7/stm32h750/qspi-xip`.

### Writing a Loader in Go

A CMSIS loader is a Go package without `main`, built to a `.flm` output:

```bash
sigoc build --cpu stm32h750vb --opt z -o build/qspiloader.flm ./qspiloader
```

The package exports the CMSIS entry points (`Init`, `UnInit`, `EraseSector`, `ProgramPage`, and optionally `EraseChip`, `BlankCheck` and `Verify`) with `//sigo:export`, and a `FlashDevice` descriptor (`pkg.si-go.dev/chip/core/cmsis/flashloader.Device`) in section `DevDscr`. It must import the chip's platform package so `sigoc` can find the target.

A `.flm` output builds the package *freestanding*: position-independent (ARM's ropi-rwpi), with no runtime, scheduler, heap or garbage collector, and no package initialization. Bounds, nil and division checks are removed, and a panic traps. The build fails with a source location if the code allocates, converts to an interface, needs package initialization, or reads `FlashDevice` (hosts do not load `DevDscr` into target RAM). Hosts reject a loader without the CMSIS entry points, so a missing one is an error too.

`sigoc` does not build loaders on its own: build one from a Makefile next to the program, as the `qspi-xip` example does with the board's `qspiloader` package, and list it under `flash.loaders`. A `.flm` build is always a single build of the named package for `--cpu`: a `cores:` list in the `target.yaml` it finds does not apply, so a dual-core program can build its loader with `--cpu` set to the core that runs it (for the Arduino GIGA R1, `--cpu stm32h747xi-cm7`).

### Disjoint Segment Extraction & Safety Checks

Before invoking any programmer, SiGo inspects all `PT_LOAD` segments in the ELF (`programmer/elfimg`):

1. **Unmapped external segment guard**: If an ELF contains loadable data outside internal `nonVolatile` flash (such as `.qspi_flash` at `0x90000000`) and no external loader or DFU altsetting covers that range, `sigoc flash` stops immediately with a clear error instead of silently dropping data or failing mid-flash.
2. **Volatile RAM filtering & bank coalescing**: Volatile RAM segments (`.bss`, `.axi_sram`, `.heap`, `.stack`) are skipped, and adjacent segments within the same flash bank (such as `.text` + `.data` LMA) are coalesced with `0xFF` padding so binary tools (`dfu-util`, `st-flash`, `bossac`, `uf2`) never erase a shared sector twice or generate multi-gigabyte sparse `.bin` files across `0x08000000..0x90000000`.

### Fast Code-Only Iteration (`--skip-region`)

External SPI/QSPI NOR flash erases and programs much slower than internal MCU flash. When iterating on application code without changing embedded `.qspi_flash` assets, skip re-flashing the external region:

```sh
# Skip by section name, region name, or hex base address
sigoc flash . --skip-region=.qspi_flash
sigoc flash ./bin/firmware.elf --skip-region=0x90000000
```

For ELF-based programmers, SiGo stages a filtered ELF with `llvm-objcopy --remove-section`; for segment-based programmers, matching segments are omitted from the plan.

---

## Defining Programmer Metadata in TableGen (`platform.td`)

Chip and custom board definitions in `chip` (or project-local `platform.td` files) configure memory volatility and programmer defaults using `FlashMemoryRange` and `FlashConfig` from `base.td`:

```tablegen
// Mark flash banks as non-volatile so ELF segment extraction distinguishes them from SRAM
def FLASH2M_I : FlashMemoryRange<"FLASH", 0x08000000, MB<2>, true, ReadWrite, "Flash bank [1:2] (2MB)">;
def SRAM_AXI  : MemoryRange<"SRAM_AXI", 0x24000000, KB<512>, true, ReadWrite, "SRAM mapped on AXI bus">;

// Define probe and programmer defaults for a variant or series
class STM32H7x7CM7Flash<string Name> : FlashConfig<
    /* DefaultProgrammer */ "",
    /* DebugInterface    */ "swd",
    /* DefaultSpeedKHz   */ 4000,
    /* JLinkDevice       */ !strconcat(Name, "_M7"),
    /* JLinkCore         */ "JLINK_CORE_CORTEX_M7",
    /* JLinkVendor       */ "ST",
    /* ProbeRsChip       */ Name,
    /* OpenOCDInterface  */ "",
    /* OpenOCDTarget     */ "target/stm32h7x_dual_bank.cfg",
    /* DFUVidPid         */ "0483:df11">;
```

All `FlashConfig` and `nonVolatile` fields are optional; standalone custom `platform.td` files that omit them remain supported.

---

## CLI Reference

```text
Usage:
  sigoc flash [flags] [target.yaml] [package | image.(elf|bin|hex|uf2)]

Programming Flags:
      --address uint               load address when flashing a raw .bin file
      --chip-description string    probe-rs target description YAML file
  -c, --config string              path to target YAML configuration file
      --target string              path to target YAML configuration file (alias for --config)
      --device string              override target device/chip name for programmer
  -d, --device-id string           target device selector when multiple boards are attached (port, USB serial, VID:PID, or UF2 mount)
      --dry-run                    print planned programmer config and commands without executing
      --erase string               flash erase mode (sector, chip, none) (default "sector")
      --flash-loader stringArray   CMSIS .FLM external flash loader path[@base[:size]] (repeatable)
      --image string               prebuilt firmware image (.elf, .bin, .hex, .uf2) to flash without building
      --interface string           debug interface (swd, jtag)
      --jlink-script string        J-Link script file (.jlinkscript)
      --probe string               probe selector (serial number, VID:PID, serial port, or UF2 mount path)
  -p, --programmer string          programmer backend (jlink, probe-rs, cubeprog, openocd, stlink, dfu, bossac, espserial, esptool, nrfdfu, teensy, uf2, qemu) (default "auto")
      --reset                      reset and run target after programming (default true)
      --skip-region stringArray    skip ELF section, region, or base address (e.g. .qspi_flash or 0x90000000)
      --speed int                  interface clock speed in kHz
      --verify                     verify flash contents after programming (default true)

Build Flags (when compiling a package):
      --coro-stack-size int        default stack size of each coroutine (iter.Pull) (default 512)
      --cpu string                 target cpu
  -g, --debug                      generate debug information
      --debug-lowering             output the IR before and after each lowering pass
      --dump-ir                    dump the IR
      --float string               floating-point mode (softfp, hardfp) (default "softfp")
  -j, --jobs int                   number of concurrent builds (default NumCPU)
  -O, --opt string                 optimization level (default "0")
  -o, --output string              output file (default ".")
  -s, --stack-size int             stack size of each goroutine (default 4096)
  -t, --tags string                build tags
  -v, --verbose string             verbosity level
      --work                       do not delete the work directory upon build
```
