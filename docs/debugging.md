# Debugging SiGo Firmware (GDB & SEGGER Ozone)

<!-- toc -->
**Contents**

- [1. One-Command GDB Debugging (`sigoc gdb`)](#1-one-command-gdb-debugging-sigoc-gdb)
- [2. SEGGER Ozone Goroutine-Aware Debugging (`rtos.js`)](#2-segger-ozone-goroutine-aware-debugging-rtosjs)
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

Tip: Passing `--ctypenames` to `sigoc build` emits C primitive type names in DWARF if your third-party debugger GUI expects C-style integer names.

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
