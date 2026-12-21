# AI Coding Agents (`sigoc mcp`)

<!-- toc -->
**Contents**

- [1. What it does](#1-what-it-does)
- [2. Registering the server](#2-registering-the-server)
- [3. Options and safety](#3-options-and-safety)
- [4. Tools](#4-tools)
- [5. Logs](#5-logs)
- [6. A typical session](#6-a-typical-session)
- [7. Troubleshooting](#7-troubleshooting)
<!-- /toc -->

`sigoc mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server for SiGo projects. It lets AI coding agents such as Claude Code, Cursor, Codex, and JetBrains AI Assistant work on firmware through tool calls instead of parsing terminal output:

- build with structured compiler diagnostics;
- run tests in QEMU or on the board;
- flash;
- debug on the board or in QEMU: breakpoints, stepping, Go values, goroutines, peripheral registers, memory, and decoded panics and hard faults;
- read the board's serial output.

---

## 1. What it does

The server speaks MCP over stdin and stdout. Each tool runs `sigoc` itself as a child process in the project directory (`sigoc build --json`, `sigoc flash --json`, `sigoc dap`, `sigoc monitor`, …). The results are the same as on the command line, and a compiler crash ends one tool call, not the server.

A debug session is a `sigoc dap` child: the same debug adapter the IDEs use, with goroutine-aware stacks and the fault decoding described in [Debugging](debugging.md). The server holds one debug session at a time.

## 2. Registering the server

`sigoc` has to be on the agent's `PATH`, or use its full path in place of `sigoc` below. In GoLand with the SiGo plugin, the plugin's terminal already has the SDK's `sigoc` on `PATH`.

**Claude Code**, for the current project:

```sh
claude mcp add sigo -- sigoc mcp
```

To share the setup with everyone on the project, add `--scope project`. Claude Code then writes a `.mcp.json` file that you can commit:

```json
{
  "mcpServers": {
    "sigo": {
      "command": "sigoc",
      "args": ["mcp"]
    }
  }
}
```

**Cursor**: put the same `mcpServers` object in `.cursor/mcp.json` in the project, or in `~/.cursor/mcp.json` to use it in every project.

**Codex**: add the server to `~/.codex/config.toml`:

```toml
[mcp_servers.sigo]
command = "sigoc"
args = ["mcp", "--project", "/path/to/project"]
```

**JetBrains AI Assistant and Junie**: in the IDE's MCP settings, add a stdio server with the command `sigoc` and the arguments `mcp --project <project directory>`. The SiGo plugin doesn't register the server for you yet.

The server runs in the directory the agent starts it in. `--project` names the project explicitly, which is needed when the agent starts servers elsewhere (Codex starts them in its own directory).

## 3. Options and safety

| Flag | Default | Meaning |
| --- | --- | --- |
| `--project` | the startup directory | The project. Tools run in it, and every path argument must resolve inside it. |
| `--allow-flash` | `true` | Allow tools that program a board: `flash`, `test` with `on_hardware`, and `debug_start` with `flash: true`. With `--allow-flash=false`, the agent can still attach to what the board runs (`debug_start` with `flash: false`). |
| `--allow-writes` | `false` | Allow tools that write target memory while debugging: `peripherals_write`, `debug_set_variable`, `debug_memory_write`. |
| `--max-timeout` | `30m` | The longest any tool call may run. |

The person who configures the server sets these flags, not the agent. A refused call tells the agent which flag would allow it, so it can ask you.

Even with `--allow-writes`:

- Raw memory writes go only to RAM regions of the target's memory map. Flash and option bytes are written only by `flash`.
- Register field writes leave write-one-to-clear (and similar) status bits unchanged.

The server has no tool that runs arbitrary GDB or monitor commands.

## 4. Tools

| Group | Tools |
| --- | --- |
| Project | `project_info` (target, cores, CPU, programmer, SDK), `targets_list` (supported CPUs and boards), `devices_list` (attached probes, boards and serial ports) |
| Build and run | `build`, `size`, `flash`, `test` (QEMU by default; `on_hardware` for the board) |
| Debug session | `debug_start`, `debug_stop`, `debug_state`, `debug_breakpoints`, `debug_continue`, `debug_pause`, `debug_step`, `target_reset` |
| Inspection (while stopped) | `debug_evaluate`, `debug_variables`, `debug_goroutines`, `heap_stats`, `peripherals_read`, `debug_memory`, `debug_fault` |
| Writes (`--allow-writes`) | `peripherals_write`, `debug_set_variable`, `debug_memory_write` |
| Output | `logs_read`, `serial_monitor` |

How the tools behave:

- **Results are bounded.** Go values come back as trees with a depth and a number of children. Values not expanded carry a `ref`, which `debug_variables` expands later. A `ref` stops being valid once the target runs. Lists take `max`, and memory reads are at most 4096 bytes.
- **Waits are bounded.** `debug_continue` and `debug_step` pause a target that doesn't stop within `timeout_ms` and report the reason `"timeout"` with where it was. `build`, `flash` and `test` stop `sigoc` after `timeout_seconds`.
- **Breakpoints belong to the agent, not the session.** They can be set before `debug_start` and are kept across sessions.
- **Panics and hard faults stop the session by default.** `debug_state` then includes the decoded cause:
  - a panic's value and the line that panicked;
  - on Cortex-M, the CFSR, HFSR, MMFAR and BFAR causes and the faulting address;
  - on RISC-V, `mcause` and `mtval`;
  - on Xtensa, `EXCCAUSE` and `EXCVADDR`;
  - the faulting line and its caller.
- **`flash` restarts an open debug session.** It ends the session, programs the board, and attaches again with the same breakpoints, then resets the board so early breakpoints are still hit. Under QEMU it rebuilds and restarts the session.

## 5. Logs

`logs_read` reads output by cursor from one of three sources:

| Source | Contents |
| --- | --- |
| `serial` | The board's serial port, through a `sigoc monitor` child (`serial_monitor` chooses the port and baud rate; by default it uses the only USB serial port). The port is closed while the board is programmed and reopened afterward. |
| `console` | The debugger's console: GDB and sigoc messages, and program output that reaches the debugger, such as QEMU semihosting. |
| `sigoc` | Each `build`, `flash` and `test` command and its log lines. |

Each result has a `next` cursor. Passing it back returns only newer lines, and `wait_ms` waits for new output. A reader that falls more than 10,000 lines behind is told how many lines it missed.

## 6. A typical session

An agent fixing a bug on a board might:

1. call `project_info` to learn the target;
2. `build`, then fix any diagnostics;
3. `debug_breakpoints` on the suspect function, then `debug_start`;
4. `debug_continue` until the breakpoint, then `debug_evaluate` and `debug_goroutines`;
5. edit the code and `flash`, which restarts the session on the new firmware;
6. `debug_continue` to confirm the fix, and `logs_read` on `serial` to see the firmware's output;
7. `debug_stop`.

## 7. Troubleshooting

- **The agent doesn't list the tools.** Run `sigoc mcp --help` in the agent's environment to check that `sigoc` is on its `PATH`, and check the agent's MCP log for the server's stderr.
- **`debug_start` fails with the probe in use.** Another debugger (the IDE, a terminal `sigoc gdb`) holds the probe. Only one program can use a probe at a time.
- **Serial output is missing.** Another program, such as the IDE's console or a terminal `sigoc monitor`, may hold the port. `serial_monitor` with `action: status` shows the monitor's last status line.
- **A session ended.** `debug_state` gives the reason, such as the program exited, the GDB server exited, or GDB exited, along with the end of the debugger's console.
