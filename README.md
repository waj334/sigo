# SiGo

A Go compiler and language implementation for embedded systems.

> **Note**: This compiler is under active development and changes often.

## Supported architectures

- **ARM Cortex-M0 / M0+** (`armv6m`)
- **ARM Cortex-M3** (`armv7m`)
- **ARM Cortex-M4 / M7** (`armv7em`, `softfp` and `hardfp`)
- **ARM Cortex-M23 / M33** (`armv8m.base`, `armv8m.main`)

## Prerequisites

- **Go** 1.21 or later
- **Clang** — recommended over GCC; cross-compiles to all supported targets out of the box. On Windows, only the `x86_64-pc-windows-gnu` variant of clang is compatible with Go.
- **CMake** and **Ninja** — for building the LLVM/MLIR submodule and the GoIR dialect
- **System libraries** — on Debian/Ubuntu:
  ```sh
  sudo apt install clang-20 lld-20 cmake ninja-build libzstd-dev
  ```

> **Heads-up on `clang-21`**: as of this writing, `clang-21` crashes when compiling parts of MLIR. Stick with `clang-20` (or GCC) as the host compiler for building LLVM. This is a clang frontend bug, not a SiGo issue.

## Building SiGo

The build has three phases. The first is one-time; the latter two iterate while you develop.

### 1. Build LLVM (one-time, ~30 minutes)

LLVM lives at a fixed location independent of SiGo's build mode and is always built Release. You only rebuild it when the submodule moves.

```sh
git clone https://github.com/waj334/sigo.git --recurse-submodules
cd sigo
make CC=clang-20 CXX=clang++-20 LD=lld install-llvm
```

This installs LLVM to `build/llvm/install`. To use a faster linker for this step (highly recommended — links 10–20x faster than GNU `ld`):

```sh
make CC=clang-20 CXX=clang++-20 LD=lld install-llvm    # LLVM's lld
make CC=clang-20 CXX=clang++-20 LD=mold install-llvm   # mold, often even faster
```

### 2. Build sigoc

```sh
make sigo
```

This builds GoIR, the sysroots (picolibc + compiler-rt + lwIP for each target architecture), and finally the `sigoc` binary at `./bin/sigoc`. A debug build is the default; for a release build:

```sh
make SIGO_BUILD_RELEASE=1 sigo
```

GoIR and sigoc are rebuilt in the same mode (Debug or Release), but LLVM is shared between them. Switching modes does not trigger an LLVM rebuild.

### 3. Verify

```sh
./bin/sigoc version
./bin/sigoc doctor
./bin/sigoc targets
```

## CLI Subcommands

| Command | Description |
| --- | --- |
| `sigoc build` | Compile a Go package into an `.elf`, `.bin`, `.hex`, or `.uf2` firmware image |
| `sigoc flash` | Compile and program a target device (or program a prebuilt image / run in QEMU) |
| `sigoc test` | Compile and execute `*_test.go` unit tests in QEMU (`mps2an500`) or on hardware |
| `sigoc size` | Report Flash, RAM, external memory, and section usage for an ELF or package |
| `sigoc targets` | List supported target CPUs, cores, FPU modes, memory sizes, and packages |
| `sigoc gdb` | Launch a GDB server and attach GDB with `gdb.py` runtime pretty-printers |
| `sigoc env` | Print resolved SiGo environment and cross-toolchain paths |
| `sigoc doctor` | Check host Go, cross-compiler, sysroots, target definitions, and flash probes |
| `sigoc root` | Stage a merged `GOROOT` directory for IDE language-server support |
| `sigoc clean` | Clean temporary SiGo build cache directories |
| `sigoc version` | Print compiler version, commit revision, and host platform |

## Documentation

- **[Getting Started (`docs/quickstart.md`)](docs/quickstart.md)** — Zero-hardware QEMU quickstart, unit testing, and hardware project setup
- **[Device Programming (`docs/flashing.md`)](docs/flashing.md)** — `sigoc flash`, `target.yaml`, CMSIS `.FLM` external QSPI loaders, and programmer backends
- **[Language, Directives & Packages (`docs/language-and-directives.md`)](docs/language-and-directives.md)** — `//sigo:*` pragmas, inline `asm`, `volatile`, stack sizing, and supported standard library
- **[Debugging Guide (`docs/debugging.md`)](docs/debugging.md)** — `sigoc gdb`, `gdb.py`, and SEGGER Ozone goroutine-aware debugging (`rtos.js`)
- **[Language Feature Progress (`docs/progress.md`)](docs/progress.md)** — Supported Go language specification checklist

## Toolchain selection

Three variables control which compiler and linker the build uses:

| Variable | Purpose | Default |
|---|---|---|
| `CC`  | Host C compiler   | system `cc` |
| `CXX` | Host C++ compiler | system `c++` |
| `LD`  | Linker name passed to `-fuse-ld` | `ld` (system default) |

`LD` accepts short names (`lld`, `mold`, `gold`), versioned names (`lld-20`, `ld.lld-20`), or absolute paths (`/usr/bin/ld.lld-20`). All three forms are normalized internally.

```sh
# Versioned toolchain
make CC=clang-20 CXX=clang++-20 LD=lld-20 install-llvm sigo

# Absolute paths if needed
make CC=/opt/llvm-20/bin/clang \
     CXX=/opt/llvm-20/bin/clang++ \
     LD=/opt/llvm-20/bin/ld.lld \
     install-llvm sigo
```

If these are omitted, CMake picks the host system default.

### Sysroot toolchain

The sysroots are cross-compiled to bare-metal ARM Cortex-M targets, so they need a clang (GCC isn't a cross-compiler in the same way). By default, the sysroot build follows `CC` if it's clang-flavored, otherwise it falls back to `which clang`. You can override independently:

```sh
make SYSROOT_CC=clang-20 SYSROOT_CXX=clang++-20 SYSROOT_LD=lld-20 sysroots
```

## Using a pre-installed LLVM

If you already have LLVM/MLIR built somewhere, point at it instead of building one:

```sh
make LLVM_PREFIX=/usr/local sigo
```

This skips `install-llvm` entirely. Run `make env` first to confirm what got resolved.

## Available targets

```
install-llvm        Build and install LLVM (one-time)
sigo                Build sigoc (default target)
release             Same as `sigo` but for release builds
sysroots            Build all sysroots (libc, compiler-rt, lwIP per target)
test                Run SSA compiler tests
env                 Print resolved build flags (useful for debugging)
clean               Remove all build artifacts including LLVM
clean-sigo          Remove only the sigoc binary
clean-sysroots      Remove all sysroots
clean-goir          Remove the GoIR build tree
clean-llvm          Remove the LLVM build tree (forces a full rebuild)
configure           Configure both LLVM and GoIR CMake builds
reconfigure         Force re-configure (useful after toolchain changes)
```

## Related Projects

### Device Drivers and Chip Support

- **[https://github.com/waj334/chip](https://github.com/waj334/chip)**: This repository contains the chip definition files and low-level hardware abstractions used by SiGo.
- **[https://github.com/waj334/drivers](https://github.com/waj334/drivers)**: A collection of device drivers written in Go for various peripherals, designed to work with the SiGo compiler and the `chip` repository.

### Example Firmware

- **[https://github.com/waj334/sigo-arduino-giga-r1-example](https://github.com/waj334/sigo-arduino-giga-r1-example)**: An example firmware for the Arduino GIGA R1, demonstrating how to use SiGo to build a complete application.

## Compiling a firmware image

A firmware image is built with the `build` subcommand. Specify a target CPU via `--cpu` (or configure defaults in a module-root `target.yaml`):

```sh
./bin/sigoc build -j8 --cpu stm32h747xi --float hardfp -O0 -g \
    -o ./bin/firmware.elf \
    .
```

Output format is selected by file extension (`.elf` by default, `.bin`, `.hex`, or `.uf2`). Every SiGo-built ELF also embeds a non-alloc `.sigo.target` metadata section so `sigoc flash` can identify the target and memory map automatically.

Full flag reference:

```
Usage:
  sigoc build [flags] [target.yaml] [package...]

Flags:
  -c, --config string           path to target YAML configuration file
      --coro-stack-size int     default stack size of each coroutine (iter.Pull) (default 512)
      --cpu string              target cpu
      --ctypenames              use C type names for primitives in debug information
  -g, --debug                   generate debug information
      --debug-lowering          output the IR before and after each lowering pass
      --dump-ir                 dump the IR
      --float string            floating-point mode (softfp, hardfp) (default "softfp")
  -h, --help                    help for build
  -j, --jobs int                number of concurrent builds (default NCPU)
  -O, --opt string              optimization level (default "0")
  -o, --output string           output file (default ".")
  -s, --stack-size int          stack size of each goroutine (default 4096)
  -t, --tags string             build tags
      --target string           path to target YAML configuration file (alias for --config)
  -v, --verbose string          verbosity level
      --work                    do not delete the work directory upon build
```

## Programming a device

Use `sigoc flash` to either compile and program a package in one step, or program a prebuilt `.elf`, `.bin`, `.hex`, or `.uf2` image:

```sh
# Build and flash the current package (reads defaults and external .FLM loaders from target.yaml if present)
./bin/sigoc flash .

# Build or flash using a specific YAML configuration (positional, -c / --config, or --target)
./bin/sigoc flash configs/provision.yaml
./bin/sigoc flash -c configs/provision.yaml ./bin/firmware.elf

# Flash a prebuilt SiGo ELF directly
./bin/sigoc flash ./bin/firmware.elf

# Select a specific programmer backend or inspect the generated commands without touching hardware
./bin/sigoc flash ./bin/firmware.elf -p probe-rs --dry-run
```

Supported backends include **J-Link** (`jlink`), **probe-rs** (`probe-rs`), **STM32CubeProgrammer** (`cubeprog`), **OpenOCD** (`openocd`), **stlink** (`stlink`), **USB DFU** (`dfu`), **BOSSA** (`bossac`), **UF2 mass-storage** (`uf2`), and **QEMU** (`qemu`), with automatic CMSIS `.FLM` external flash loader staging (e.g. QSPI NOR flash).

See [docs/flashing.md](docs/flashing.md) for the full `target.yaml` schema, external flash/QSPI configuration, TableGen `FlashConfig` reference, and backend options.

## Troubleshooting

**`make sigo` fails immediately with "LLVM not found"** — Run `make install-llvm` first. The error message tells you which variable would let you point at an existing LLVM install instead.

**Linking takes forever** — Add `LD=lld` (or `LD=mold`) to your make invocation. Default GNU `ld` can take minutes to link sigoc; `lld` brings it down to seconds.

**`clang-21` crashes during the LLVM build** — Known issue. Use `clang-20` or GCC for the host build (`make CC=clang-20 CXX=clang++-20 install-llvm`).

**`-fuse-ld=ld.lld-NN` rejected as "invalid linker name"** — Should be fixed in the current Makefile, but if you hit it: clang only accepts short suffixes for `-fuse-ld`. The Makefile auto-strips `ld.` prefixes, so `LD=ld.lld-22` becomes `-fuse-ld=lld-22` internally. If you're building outside of `make`, pass `-fuse-ld=lld-22`, not `-fuse-ld=ld.lld-22`.

**Windows: symlink errors during sysroot build** — Enable Developer Mode in Windows settings.

**Need to see what flags `make` is actually passing?** — `make env` prints the resolved `CGO_CFLAGS`, `CGO_LDFLAGS`, etc., plus runs `go env` with them set.

## License

See `LICENSE`.