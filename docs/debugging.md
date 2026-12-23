# Debugging SiGo Firmware (GDB, IDEs & SEGGER Ozone)

<!-- toc -->
**Contents**

- [1. One-Command GDB Debugging (`sigoc gdb`)](#1-one-command-gdb-debugging-sigoc-gdb)
- [2. SEGGER Ozone Goroutine-Aware Debugging (`rtos.js`)](#2-segger-ozone-goroutine-aware-debugging-rtosjs)
- [3. IDE Debugging (`sigoc dap`)](#3-ide-debugging-sigoc-dap)
<!-- /toc -->

SiGo generates DWARF debug symbols (`-g` / `debug: true` in `target.yaml`) and ships runtime-aware debugger extensions at the repository root:
- **`gdb.py`**: GDB pretty-printer for Go `string` values, which are explicit-length UTF-8 byte sequences rather than NUL-terminated C strings.
- **`rtos.js`**: SEGGER Ozone RTOS awareness plugin providing per-goroutine call stacks, saved CPU/FPU register contexts, per-goroutine stack high-water usage, and live picolibc heap usage.

---

## 1. One-Command GDB Debugging (`sigoc gdb`)

`sigoc gdb` (alias `sigoc debug`) automatically starts the target's GDB server (`JLinkGDBServerCLExe`, `probe-rs gdb`, `openocd`, or `qemu-system-arm -S -gdb`), waits for the TCP port, and attaches `gdb-multiarch` / `arm-none-eabi-gdb` with `gdb.py` preloaded:

```sh
# Build the current package (with -g automatically enabled) and attach GDB
sigoc gdb .

# Debug an existing ELF image
sigoc gdb ./bin/firmware.elf

# Run a QEMU target paused at reset and step through startup in GDB
sigoc gdb --cpu=mps2an500 .

# Pass initial GDB commands (e.g. set a breakpoint on main.main and continue)
sigoc gdb ./bin/firmware.elf --ex "b main.main" --ex "c"

# Start only the GDB server (for VS Code Cortex-Debug or CLion)
sigoc gdb ./bin/firmware.elf --server-only --port 2331

# Preview exact GDB server and client commands without hardware
sigoc gdb ./bin/firmware.elf --dry-run
```

If you launch GDB manually instead of via `sigoc gdb`, load `gdb.py` from `~/.gdbinit` or at the `(gdb)` prompt:

```gdb
source /path/to/sigo/gdb.py
```

DWARF types are named as Go spells them, with packages as full import paths: `int64`, `string`, `[]uint8`, `map[string]int`, `chan error`, `time.Duration`, `*net/http.Request`. Strings and slices keep the runtime's layout (`array`, `len`, and for slices `cap`), with `array` pointing at the element type, so GDB can print a slice's elements:

```gdb
(gdb) print nums
$1 = {array = 0x24001a20, len = 3, cap = 4}
(gdb) print *nums.array@nums.len
$2 = {1, 2, 3}
```

GDB shows a byte array as text (`print *buf.array@buf.len` gives `"hello"`), as it does C's `char` arrays.

Interfaces, maps and channels also keep the runtime's layout, under names such as `error`, `interface {}`, `map[string]int` and `chan int`. GDB debugs SiGo programs in its C mode, where names containing `.` or `/` must be quoted: `ptype 'main.node'`, `print 'pkg.si-go.dev/drivers/foo.Default'`.

---

## 2. SEGGER Ozone Goroutine-Aware Debugging (`rtos.js`)

When debugging Cortex-M4/M7 targets in **SEGGER Ozone**, load `$SIGOROOT/rtos.js` as the project's RTOS plugin:

1. Build your firmware with debug info (`sigoc build -g` or `debug: true` in `target.yaml`).
2. In Ozone, open your `.elf` and run the console command (or add to your `.jdebug` project file):
   ```c
   Project.SetOSPlugin("/path/to/sigo/rtos.js");
   ```
3. Open **View -> SiGo** in Ozone to inspect:
   - **Goroutines table**: Every active goroutine's ID/entry symbol, status (`Running`, `Ready`, `Parked`, `Panicking`), stack usage vs. `--stack-size`, and full unwound call stack + saved `R0–R15` / `S16–S31` registers when clicked.
   - **Memory table**: Live heap allocation usage (`used KB / total KB`) computed from `__heap_start`, `__heap_end`, and the allocator free list.

---

## 3. IDE Debugging (`sigoc dap`)

`sigoc dap` is a [Debug Adapter Protocol](https://microsoft.github.io/debug-adapter-protocol/) server on stdin and stdout. IDEs use it to debug SiGo firmware: the SiGo plugin for GoLand and IntelliJ IDEA runs it for **SiGo Debug** configurations, and for the Debug button of **SiGo Flash** configurations. It needs GDB 14 or later, built with Python (`gdb-multiarch` on most Linux distributions).

A `launch` or `attach` request takes `sigoc gdb` arguments, so an IDE configuration can say anything the command line can:

```json
{"command": "launch", "arguments": {"args": ["target.yaml", "--core", "cm7", "-p", "jlink"], "cwd": "/path/to/project", "stopOnEntry": false}}
```

- **`launch`** builds with debug information, programs the target, and starts its GDB server with the goroutine middleware. **`attach`** skips programming, so the image must match what runs on the target. `--remote host:port` uses a GDB server that's already running.
- Build and flash output arrives as `output` events, so it appears in the IDE's debug console.
- The adapter relays the session to `gdb -i=dap`, with the ELF loaded first so that breakpoints set before the target connects verify.
- Variables and watch expressions read as Go values, rendered by the adapter itself (it doesn't load `gdb.py`):
  - A `string` is its text, and a `[]byte` previews its text after its length and capacity.
  - A slice shows `len: N, cap: M` and expands to its elements `[0]`, `[1]`, ...
  - A map shows `len: N` and expands to its entries, named by key; an entry with a struct or other composite key expands to its `key` and `value`.
  - A channel shows `len: N, cap: M`, with `closed` once it's closed.
  - An interface shows `nil`, its dynamic type and value for numbers and strings (`int(42)`, `string("hi")`), or its dynamic type, expanding to its value (`*errors.errorString(0x...)`).
  - An `int8` or `uint8` is a number, and a nil pointer is `nil`.
  - Types are spelled in Go: `*main.node` and `[3]uint16`.
  - The REPL (`print x` in the debug console) is still GDB's C view of the value.
- Expressions (watches, hovers, the evaluate field, and `print` in the debug console) can use Go's builtins that only read, rewritten as C for GDB from the argument's type:
  - `len` of a string, slice, array, pointer to array, map or channel.
  - `cap` of a slice, array or channel.
  - `real`, `imag`, `min` and `max`.
  - Indexing works on slices and strings too (`nums[len(nums)-1]`, `s[0]`).
  - A comparison reads `true` or `false`.
  - Builtins that allocate or change state (`append`, `make`, `new`, `delete`, `close`, ...) are refused, since the debugger doesn't run code on the target.

SiGo additions on top of GDB's DAP support:

| Feature | Behavior |
| :--- | :--- |
| Goroutines | Threads are goroutines, named `entry [State, used/size]`. A step stays on its goroutine. While it runs, other goroutines' breakpoint hits are passed over (`monitor sigo focus`, below), so GDB doesn't end the step in the scheduler. |
| `main.<name>` | Function breakpoints and expressions may name the main package's functions and variables as `main.<name>`. SiGo names their symbols after the package's import path, and the adapter rewrites them. `main.main` keeps its name. |
| Exception breakpoints | `panic` (stop in `runtime._panic`) and `hardfault` (stop in the fault handler). Stops are reported with reason `exception`. |
| Pause | An interrupted target stops with reason `pause`. |
| Hit conditions | A breakpoint's `hitCondition` is `N` (stop from the Nth hit on, the same as `>= N`) or an operator and N: `==`, `!=`, `>`, `>=`, `<`, `<=`, or `%` (every Nth hit). Hits count only when the breakpoint's condition holds, and a changed hit condition counts from zero again. The adapter counts them, because GDB only has ignore counts, so the target still halts briefly at each hit it passes over. |
| Memory | `readMemory`, `writeMemory` and expressions reach any address, peripherals included. GDB normally refuses addresses outside the server's memory map, which lists only flash and RAM. The adapter turns that off (`set mem inaccessible-by-default off`), so the probe reports a bad address instead. |
| Peripheral registers | The custom requests in [Peripheral registers](#peripheral-registers) below. |
| Reset | `sigo/reset`, in [Reset, symbols and disassembly](#reset-symbols-and-disassembly) below. |
| Goroutines and heap | `sigo/goroutines`, `sigo/heap` and `sigo/resetStackPeaks`, in [Goroutines, stack peaks and the heap](#goroutines-stack-peaks-and-the-heap) below. |
| Image sizes | `sigo/sizes`, in [Image sizes](#image-sizes) below. |
| Disassembly | `sigo/symbols` and `sigo/disassemble`, also below. Instruction breakpoints and `granularity: "instruction"` steps are GDB's own. |

Expressions are GDB expressions: GDB's Go support covers variables, fields, indexing and pointers, but not method calls or conversions.

Breakpoints in flash use hardware comparators: 6 to 8 on most Cortex-M cores, minus one that a step uses. When more are set, resuming fails with GDB's "Cannot insert hardware breakpoint" error, which the IDE reports. J-Link can patch flash for more breakpoints.

Backend notes:

- **Teensy 4.x (usb-stub):** attach, pause and inspection work; breakpoints, steps and watchpoints don't. The board's bootloader chip holds the core's halting debug enable (`DHCSR.C_DEBUGEN`), so these debug events halt the core instead of entering the stub, and the bootloader chip takes a halt as a request to reboot into HalfKay. The stub refuses them with an error rather than letting the board reboot.
- **ESP32 / ESP32-S2 / ESP32-S3 (Xtensa):** use `-p openocd` with Espressif's OpenOCD ([openocd-esp32](https://github.com/espressif/openocd-esp32); set `OPENOCD` to its binary if it's not the `openocd` on `PATH`) and Espressif's GDB (`xtensa-esp32-elf-gdb` / `xtensa-esp32s3-elf-gdb` from [binutils-gdb](https://github.com/espressif/binutils-gdb)): `gdb-multiarch` can't read Xtensa registers from a target description. OpenOCD reports every stop on core 0, so on an SMP image a breakpoint hit on core 1 shows the wrong goroutine and registers; build with `--tags nosmp` to debug on one core. (OpenOCD's `hwthread` mode reports the right core, but then loses track of core 0 and reads memory as zeros.)

### USB stub permissions on Linux

The usb-stub backend opens the target's USB device (`/dev/bus/usb/*`) directly, and those nodes are `root`-only by default. The stub has no USB IDs of its own: with `-tags gdbstub` it adds a "SiGo GDB" interface to the program's USB device (the board's USB serial port, say) or, when the program doesn't start USB, enumerates as `1209:5347`. This rule matches the interface instead, so it covers every board; it gives the `plugdev` group access (check `id -nG` lists it):

```sh
cat <<'EOF' | sudo tee /etc/udev/rules.d/60-sigo-gdbstub.rules
# SiGo's GDB stub ('sigoc gdb -p usb-stub', the IDE's usb-stub debugging):
# give the plugdev group access to any USB device with a "SiGo GDB"
# interface (vendor class 0xff, subclass 0x53, protocol 0x47), whatever its
# vendor and product IDs: the stub joins the program's own USB device.
ACTION=="add", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_interface", ATTR{bInterfaceClass}=="ff", ATTR{bInterfaceSubClass}=="53", ATTR{bInterfaceProtocol}=="47", ATTRS{busnum}=="?*", ATTRS{devnum}=="?*", RUN+="/bin/sh -c 'f=$$(printf /dev/bus/usb/%%03d/%%03d $attr{busnum} $attr{devnum}); chgrp plugdev $$f && chmod 0664 $$f'"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger --action=add --subsystem-match=usb
```

Unplug and replug the board, or reflash it, if it was attached already.

### `monitor sigo focus`

The goroutine middleware of `sigoc gdb` takes `monitor sigo focus <thread-id>`. While it's set, only that goroutine's stops reach GDB: when another goroutine stops at one of GDB's breakpoints, the middleware steps it over the breakpoint and resumes the target. Clear it with `monitor sigo focus off`. `sigoc dap` sets it for each step. From the GDB prompt it's useful the same way:

```gdb
(gdb) monitor sigo focus 3
(gdb) next
(gdb) monitor sigo focus off
```

The thread id is GDB's `Target Id` number (`Thread 3`), not the `info threads` index.

### Goroutines, stack peaks and the heap

`monitor sigo goroutines` lists the goroutines and `monitor sigo heap` shows the heap's use. Add `json` to either for the same report as one line of JSON, which is what `sigoc dap` serves to an IDE:

| Request | Response body |
| :--- | :--- |
| `sigo/goroutines` | `{"goroutines": [{"id", "threadId", "address", "function", "state", "idle", "current", "core", "pinned", "stackBase", "stackSize", "stackUsed", "stackPeak", "pc", "location"}], "peaks", "message"}` |
| `sigo/heap` | `{"regionStart", "regionEnd", "total", "used", "arena", "free", "freeBlocks", "message"}` |
| `sigo/resetStackPeaks` | none |

`id` is the middleware's thread id (`Thread N`) and `threadId` the goroutine's DAP thread. A running goroutine has `core`, and a suspended one has the `pc` and `location` (`function+0xoffset`) it will resume at. `stackUsed` is absent while a goroutine's stack pointer isn't known: its core is in an interrupt handler on another stack. The target must be stopped.

Stack peaks are high-water marks. `malloc` zeroes every goroutine stack when it is allocated, and the stack grows down from its top, above the 16 canary words (`0xA55AA55A`) the chip runtime puts at its base to catch overflows. The middleware scans each stack up from its base, past the canaries, to the first non-zero word: that is the deepest the stack has been written. Data in or right after the canaries means the stack overflowed, and the peak is the whole stack. A word written with zero looks unused, so a peak can be a few words short. The reports show the larger of the scan and the stack in use at the stop. `monitor sigo stacks reset` (`sigo/resetStackPeaks`) zeroes each stack between its canaries and 64 bytes below its stack pointer (on Xtensa, registers are spilled just below it), so peaks count from then on. `peaks` is false when no goroutine's peak could be read.

### Peripheral registers

`sigoc ide peripherals [target.yaml] [package]` (or `--cpu C`) prints the chip's peripherals as JSON, from its `.td` definitions. Each peripheral has its registers at their absolute addresses, with their width in bits, their access (`R`, `W` or `RW`) and their bit fields. A field has its offset, its width, its access mode (`R`, `W`, `RW`, `RW1C`, `W1C`, `RW1S`, `W1S`, `RW1T`, `W1T`, `RW0C` or `RC`) and its named values. Arrays of registers, of register groups and of whole peripheral blocks are expanded, each element named with its index, such as `Bank[1].ACR`. The processor's own peripherals (SCB, NVIC, SysTick, MPU, ...) are marked `"core": true`. Only the ones the core's architecture has are listed.

`sigoc dap` serves the same map, and register access, to an IDE:

| Request | Arguments | Response body |
| :--- | :--- | :--- |
| `sigo/peripherals` | none | the map, as `sigoc ide peripherals` prints it |
| `sigo/readRegisters` | `{"registers": [{"address": A, "size": bits}]}` | `{"values": [{"address": A, "value": V}` or `{"address": A, "error": "..."}]}`, in order |
| `sigo/writeRegister` | `{"address": A, "size": bits, "value": V}` | none |

Each register is read alone at its own width (8, 16, 32 or 64 bits), so a read never touches a neighbor such as a FIFO. Reading a register can still have side effects, such as popping a data register or clearing read-to-clear (`RC`) flags. A writer composing a field write from a read value should write zeros to `W1C`/`RW1C` fields it doesn't mean to clear.

### Reset, symbols and disassembly

| Request | Arguments | Response body |
| :--- | :--- | :--- |
| `sigo/reset` | `{"halt": bool}` | none |
| `sigo/symbols` | none | `{"symbols": [{"name", "address", "size", "kind"}]}`: the ELF's functions (`func`) and data objects (`object`) |
| `sigo/disassemble` | `{"address": A}` (a number or a `0x` string) | `{"name", "start", "end", "instructions": [{"address", "instruction", "bytes", "path", "line"}]}` |

`sigo/reset` resets the target without rebuilding or flashing, with the backend's own command: `monitor reset` (J-Link, probe-rs), `monitor reset halt` (OpenOCD, CMSIS-DAP, ESP USB-JTAG) or `monitor system_reset` (QEMU). The USB stub can't reset, so the request fails there. With `halt` the target stops at its reset vector, reported as a `stopped` event with reason `entry` and description `Reset`. Until it runs again only the CPU's own thread (`boot`) is listed, because RAM still holds the previous run's goroutines. Without `halt` it runs from reset.

`sigo/disassemble` covers the whole function containing the address, from the ELF's symbol table, or 64 instructions where no function contains it. Every instruction has its source file's full path and line, from the DWARF line table. Data in code, such as literal pools, is shown as `.word`, `.short` and `.byte` directives instead of as instructions.

### Image sizes

`sigo/sizes` (no arguments) reports what the firmware takes, read from its ELF images without the target, so it also works while the target runs:

```json
{"combined": {"regions": [{"name", "origin", "used", "size", "images": [{"name", "used"}]}], ...},
 "images": [{"name", "path", "cpu", "primary", "built", "error",
             "report": {"text", "data", "bss", "total", "regions": [...], "sections": [{"name", "vma", "lma", "size", "noBits", "write", "exec"}]},
             "symbols": [{"name", "address", "size", "kind", "section", "path", "line"}]}]}
```

Each image's `report` is what `sigoc size --sections --json` prints for it, with the regions and flash loaders of its core's `target.yaml`. `symbols` are its functions and data objects that have a size, largest first, each with its section and the file and line DWARF declares it at. A function without a declaration in DWARF gets the line of its first instruction. Symbols from libraries built without debug information, such as the C library and compiler-rt, have no `path`.

A multi-core target has an image per core. The debugged core's is first (`primary`). Without `--core` the session builds every core, so all of them are `built`. With `--core`, the other cores' images are their `output:` (or `flash.image:`) files from an earlier build, if they exist, and are not `built`: they may not be what the target runs. `combined` adds every image's use of each memory region, with each image's share, so a region shared between cores (such as an IPC buffer) shows its total use.

Set `SIGO_DAP_LOG=/path/to/file` to write GDB's DAP log, for debugging the adapter.
