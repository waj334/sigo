"""
GDB pretty-printers for the sigo runtime.

Usage:
    (gdb) source /path/to/sigo_pretty_printers.py

Or add to ~/.gdbinit:
    source /path/to/sigo_pretty_printers.py
"""

import gdb
import gdb.printing


class StringPrinter:
    """Pretty-printer for runtime._string."""

    def __init__(self, val):
        self.val = val

    def to_string(self):
        length = int(self.val['len'])

        if length == 0:
            return '""'

        if length < 0:
            return '<invalid string: negative length {}>'.format(length)

        # Guard against absurd lengths from uninitialized memory
        if length > (1 << 24):
            return '<suspect string: length {}>'.format(length)

        array = self.val['array']
        if int(array) == 0:
            return '<nil string with len {}>'.format(length)

        try:
            # Read `length` raw bytes from the string's backing array.
            # Strings in sigo are not NUL-terminated, so we must use the
            # explicit length rather than relying on GDB's string reader.
            inferior = gdb.selected_inferior()
            raw = inferior.read_memory(int(array), length).tobytes()
        except (gdb.MemoryError, gdb.error) as e:
            return '<unreadable string at {}: {}>'.format(array, e)

        try:
            # Strings in Go (and sigo) are conventionally UTF-8.
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            # Fall back to a best-effort representation with escapes
            # for invalid byte sequences.
            text = raw.decode('utf-8', errors='backslashreplace')

        # Escape embedded quotes and control characters for readability.
        return '"{}"'.format(
            text.replace('\\', '\\\\')
            .replace('"', '\\"')
            .replace('\n', '\\n')
            .replace('\r', '\\r')
            .replace('\t', '\\t')
        )

    def display_hint(self):
        return 'string'


def build_pretty_printer():
    pp = gdb.printing.RegexpCollectionPrettyPrinter('sigo_runtime')
    # Match both the qualified and unqualified forms that GDB may present,
    # depending on how the compiler emits the DWARF type name.
    pp.add_printer('_string', r'^runtime__string$', StringPrinter)
    return pp


gdb.printing.register_pretty_printer(
    gdb.current_objfile(),
    build_pretty_printer(),
    replace=True,
)


class SigoGoroutinesCommand(gdb.Command):
    """List SiGo goroutines and per-core active goroutine assignments."""

    STATES = {
        0: 'NotStarted',
        1: 'Ready',
        2: 'Running',
        3: 'Panicking',
        4: 'Recovered',
        5: 'Parked',
        6: 'Exiting',
    }

    def __init__(self):
        super(SigoGoroutinesCommand, self).__init__('sigo-goroutines', gdb.COMMAND_STATUS)

    def invoke(self, arg, from_tty):
        try:
            num_cores = int(gdb.parse_and_eval('runtime._numCores'))
        except gdb.error:
            num_cores = 1

        try:
            cpus = gdb.parse_and_eval('runtime.cpus')
            for c in range(num_cores):
                cur = cpus[c]['currentGoroutine']
                idle = cpus[c]['idleGoroutine']
                tag = ' (idle)' if int(cur) != 0 and int(cur) == int(idle) else ''
                gdb.write('core {}: currentGoroutine = 0x{:08x}{}\n'.format(c, int(cur), tag))
        except gdb.error:
            pass

        try:
            head = gdb.parse_and_eval('runtime.headGoroutine')
        except gdb.error as e:
            gdb.write('runtime.headGoroutine unavailable: {}\n'.format(e))
            return

        if int(head) == 0:
            gdb.write('No user goroutines in scheduler ring.\n')
            return

        g = head
        idx = 0
        seen = set()
        while int(g) != 0 and int(g) not in seen:
            seen.add(int(g))
            st = int(g['state'])
            st_name = self.STATES.get(st, str(st))
            act = int(g['activeCore'])
            pin = int(g['pinnedCore'])
            sp = int(g['stackTop'])
            gdb.write(
                '  [{}] g=0x{:08x} state={:<10} activeCore={} pinnedCore={} stackTop=0x{:08x}\n'.format(
                    idx, int(g), st_name, act, pin, sp
                )
            )
            idx += 1
            g = g['next']
            if int(g) == int(head):
                break


SigoGoroutinesCommand()
