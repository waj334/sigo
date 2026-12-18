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
- The adapter relays the session to `gdb -i=dap` with `gdb.py` loaded, and the ELF loaded first so that breakpoints set before the target connects verify.

SiGo additions on top of GDB's DAP support:

| Feature | Behavior |
| :--- | :--- |
| Goroutines | Threads are goroutines, named `entry [State, used/size]`. A step stays on its goroutine. While it runs, other goroutines' breakpoint hits are passed over (`monitor sigo focus`, below), so GDB doesn't end the step in the scheduler. |
| `main.<name>` | Function breakpoints and expressions may name the main package's functions and variables as `main.<name>`. SiGo names their symbols after the package's import path, and the adapter rewrites them. `main.main` keeps its name. |
| Exception breakpoints | `panic` (stop in `runtime._panic`) and `hardfault` (stop in the fault handler). Stops are reported with reason `exception`. |
| Pause | An interrupted target stops with reason `pause`. |
| Hit conditions | A breakpoint's `hitCondition` is `N` (stop from the Nth hit on, the same as `>= N`) or an operator and N: `==`, `!=`, `>`, `>=`, `<`, `<=`, or `%` (every Nth hit). Hits count only when the breakpoint's condition holds, and a changed hit condition counts from zero again. The adapter counts them, because GDB only has ignore counts, so the target still halts briefly at each hit it passes over. |

Expressions are GDB expressions: GDB's Go support covers variables, fields, indexing and pointers, but not method calls or conversions.

Breakpoints in flash use hardware comparators: 6 to 8 on most Cortex-M cores, minus one that a step uses. When more are set, resuming fails with GDB's "Cannot insert hardware breakpoint" error, which the IDE reports. J-Link can patch flash for more breakpoints.

Backend notes:

- **Teensy 4.x (usb-stub):** attach, pause and inspection work; breakpoints, steps and watchpoints don't. The board's bootloader chip holds the core's halting debug enable (`DHCSR.C_DEBUGEN`), so these debug events halt the core instead of entering the stub, and the bootloader chip takes a halt as a request to reboot into HalfKay. The stub refuses them with an error rather than letting the board reboot.
- **ESP32-S2/S3 (Xtensa):** use `-p openocd` with Espressif's OpenOCD ([openocd-esp32](https://github.com/espressif/openocd-esp32); set `OPENOCD` to its binary if it's not the `openocd` on `PATH`) and Espressif's GDB (`xtensa-esp32s3-elf-gdb` from [binutils-gdb](https://github.com/espressif/binutils-gdb)): `gdb-multiarch` can't read Xtensa registers from a target description. OpenOCD reports every stop on core 0, so on an SMP image a breakpoint hit on core 1 shows the wrong goroutine and registers; build with `--tags nosmp` to debug on one core. (OpenOCD's `hwthread` mode reports the right core, but then loses track of core 0 and reads memory as zeros.)

### `monitor sigo focus`

The goroutine middleware of `sigoc gdb` takes `monitor sigo focus <thread-id>`. While it's set, only that goroutine's stops reach GDB: when another goroutine stops at one of GDB's breakpoints, the middleware steps it over the breakpoint and resumes the target. Clear it with `monitor sigo focus off`. `sigoc dap` sets it for each step. From the GDB prompt it's useful the same way:

```gdb
(gdb) monitor sigo focus 3
(gdb) next
(gdb) monitor sigo focus off
```

The thread id is GDB's `Target Id` number (`Thread 3`), not the `info threads` index.

Set `SIGO_DAP_LOG=/path/to/file` to write GDB's DAP log, for debugging the adapter.
