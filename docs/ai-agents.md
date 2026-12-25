# AI Coding Agents (`sigoc mcp`)

<!-- toc -->
**Contents**

- [1. What it does](#1-what-it-does)
- [2. Registering the server](#2-registering-the-server)
- [3. Options and safety](#3-options-and-safety)
- [4. Tools](#4-tools)
- [5. Logs](#5-logs)
- [6. A typical session](#6-a-typical-session)
- [7. Sharing a session with the IDE](#7-sharing-a-session-with-the-ide)
- [8. Troubleshooting](#8-troubleshooting)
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

A debug session is a `sigoc dap` child: the same debug adapter the IDEs use, with goroutine-aware stacks and the fault decoding described in [Debugging](debugging.md). Each board debugged is its own debug session, and several can be open at once (see [Several boards](#several-boards)).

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

**JetBrains AI Assistant and Junie**: in the IDE's MCP settings, add a stdio server with the command `sigoc` and the arguments `mcp --project <project directory>`.

To share debug sessions with the IDE, use `sigoc mcp --connect` instead (see [Sharing a session with the IDE](#7-sharing-a-session-with-the-ide)). In GoLand, **Tools | Share SiGo Debugging with AI Agents** writes that into `.mcp.json` for you.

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
| Debug session | `debug_start`, `debug_stop`, `debug_sessions`, `debug_state`, `debug_breakpoints`, `debug_continue`, `debug_pause`, `debug_step`, `target_reset` |
| Inspection (while stopped) | `debug_evaluate`, `debug_variables`, `debug_goroutines`, `heap_stats`, `peripherals_read`, `debug_memory`, `debug_fault` |
| Writes (`--allow-writes`) | `peripherals_write`, `debug_set_variable`, `debug_memory_write` |
| Output | `logs_read`, `serial_monitor` |

How the tools behave:

- **Results are bounded.** Go values come back as trees with a depth and a number of children. Values not expanded carry a `ref`, which `debug_variables` expands later. A `ref` stops being valid once the target runs. Lists take `max`, and memory reads are at most 4096 bytes.
- **Building and programming separately.** `build` compiles without programming; `flash` with `build: false` programs the image the target's last `build` or `flash` wrote, without compiling again. Both take `output` to name the image file, to keep a history of builds or variants side by side, and `flash`'s `image` programs any of them. A flash in an open debug session compiles once: the restarted session reuses what was built.
- **Waits are bounded.** `debug_continue` and `debug_step` pause a target that doesn't stop within `timeout_ms` and report the reason `"timeout"` with where it was. To leave the target running instead (the user is using the device, and a breakpoint may take a while to hit), `debug_continue` takes `wait: false` and answers at once; `debug_state` with `wait_ms` then waits for a stop without pausing anything. `build`, `flash` and `test` stop `sigoc` after `timeout_seconds`.
- **Breakpoints belong to the agent, not the session.** They can be set before `debug_start` and are kept across sessions.
- **Panics and hard faults stop the session by default.** `debug_state` then includes the decoded cause:
  - a panic's value and the line that panicked;
  - on Cortex-M, the CFSR, HFSR, MMFAR and BFAR causes and the faulting address;
  - on RISC-V, `mcause` and `mtval`;
  - on Xtensa, `EXCCAUSE` and `EXCVADDR`;
  - the faulting line and its caller.
- **`flash` restarts an open debug session** (the one on the board it programs; with several open, name it with `session` or `probe`). It ends the session, programs the board, and attaches again with the same breakpoints, then resets the board so early breakpoints are still hit. Under QEMU it rebuilds and restarts the session.

### Several boards

To debug firmware that talks across boards, such as a sender and a receiver, open one session per board:

- **Starting.** Call `debug_start` once per board with its `probe` (from `devices_list`); for another QEMU instance, pass `new_session: true`. A start with a probe joins the session already on that probe; a start without one joins the only open session, and fails when several are open. Each session has an id, kept when `flash` restarts it (`restarts` counts the restarts). Two boards may run the same firmware: each session debugs its own copy of the image, so building it again for the second board doesn't disturb the first.
- **Choosing a session.** `debug_sessions` lists the open sessions with their targets and probes. With more than one open, the debug and inspection tools need `session`, and an error lists the open sessions when it is missing.
- **Breakpoints.** A breakpoint applies to every session unless it is given `session`. Each breakpoint reports whether it was placed; one that applies to several sessions lists each placement in `placements`. Clearing a location without `session` clears it in every session.
- **Running them together.** `debug_continue` and `debug_pause` take `sessions` (or `all: true`) and act on those sessions together; the result has each one's state in `sessions`. With `halt_others_on_stop`, the first board to stop pauses the rest (their reason is `halted`). The boards are resumed and paused within milliseconds of each other, not on the same clock edge.
- **Testing on hardware.** `test` with `on_hardware` is refused while a session may hold the board; name another board's `probe` to test there.

## 5. Logs

`logs_read` reads output by cursor from one of three sources:

| Source | Contents |
| --- | --- |
| `serial` | The board's serial port, through a `sigoc monitor` child (`serial_monitor` chooses the port and baud rate; by default it uses the only USB serial port). The port is closed while the board is programmed and reopened afterward. |
| `console` | The debugger's console: GDB and sigoc messages, and program output that reaches the debugger, such as QEMU semihosting. |
| `sigoc` | Each `build`, `flash` and `test` command and its log lines. |

Each result has a `next` cursor. Passing it back returns only newer lines, and `wait_ms` waits for new output. A reader that falls more than 10,000 lines behind is told how many lines it missed.

With several debug sessions, `console` holds all of their lines in the order they came, and each result tags every line with its session in `sessions`. Pass `session` to read one session's lines only.

## 6. A typical session

An agent fixing a bug on a board might:

1. call `project_info` to learn the target;
2. `build`, then fix any diagnostics;
3. `debug_breakpoints` on the suspect function, then `debug_start`;
4. `debug_continue` until the breakpoint, then `debug_evaluate` and `debug_goroutines`;
5. edit the code and `flash`, which restarts the session on the new firmware;
6. `debug_continue` to confirm the fix, and `logs_read` on `serial` to see the firmware's output;
7. `debug_stop`.

## 7. Sharing a session with the IDE

On its own, `sigoc mcp` runs its own debug sessions. To debug together with the person at the IDE, both go through `sigoc daemon`: one long-lived process per project that holds the debug session, the logs and the probe.

```
GoLand ── sigoc dap --connect ──┐
                                ├── sigoc daemon ── sigoc dap ── GDB ── probe or QEMU
agent ─── sigoc mcp --connect ──┘
```

- **Setup in GoLand.** **Tools | Share SiGo Debugging with AI Agents** turns on **Settings | Languages & Frameworks | SiGo | Share debug sessions with AI agents** and adds a `sigo` server running `sigoc mcp --connect` to the project's `.mcp.json`. Restart the agent to pick it up.
- **Setup by hand.** Register the agent's server as `sigoc mcp --connect` (with `--project` if needed), and have the IDE's debug adapter run `sigoc dap --connect`. Either one starts the daemon when none is running.
- **Agents that take a URL.** The daemon also serves MCP over Streamable HTTP on 127.0.0.1. `sigoc daemon status` shows the URL and the bearer token to send in the `Authorization` header. Requests from web pages (with an `Origin` header) are refused. The token changes with each daemon, so the `--connect` bridge is the easier choice.

What sharing does:

- **One session per board.** A debug launch in the IDE, or `debug_start` from the agent, starts the board's session, or joins it if one is already open (`joined: true`). An IDE launch joins only a session on the same board: the same probe or, without one, the same directory and target. Each board's run configuration gets its own debug tab, which sees only its session and the agent's breakpoints that apply to it. An agent's function breakpoint shows on the line GDB placed it on. Both see every stop: the IDE shows where the agent's `debug_continue` stopped, and `debug_state` shows where the user stopped.
- **Breakpoints are combined.** The agent's line breakpoints appear in the IDE with a violet breakpoint icon. Changing one's condition changes the agent's breakpoint (reported as `changedBy: "ide"`). Removing one removes it from the agent too (reported in `debug_breakpoints` as `removed_by_ide`). `debug_breakpoints` lists the user's breakpoints under `others`.
- **The IDE always wins.** When the user pauses, steps or resets, an agent call waiting on the target returns at once with `preempted: "ide"`. Until the user continues, agent run control (`debug_continue`, `debug_step`, `debug_pause`, `target_reset`, `flash`) is refused with `busy: ide-has-control`. Reading the target still works, and `debug_state` with `wait_ms` waits for the user to continue. `session.controller` says who is driving. The agent can't end a session the user is debugging: the user stops it in the IDE.
- **Handing control back.** In GoLand, the debug console says who holds control as it changes, and **Hand Control to Agent** on the debugger toolbar releases the user's control without resuming the target. **Copy Stop for AI Agent** copies why the target stopped (with the decoded panic or fault) and the stack, to paste into the agent's chat.
- **Flashing restarts it for both.** When the agent flashes, the IDE stays connected and continues on the new firmware. In GoLand, running a Flash configuration while the board is being debugged programs it through the debug session, which attaches again with its breakpoints.

- **One serial console.** With sharing on, GoLand's SiGo Console is the daemon's (`sigoc monitor --connect`): the daemon monitors the port and keeps what the board printed since it opened it, so a console tab opened late, or reconnecting, shows the output from boot on, and the agent's `logs_read` reads the same lines. What you type goes to the board. The daemon closes the port while a board is programmed (by the agent, a debug launch, or `sigoc flash`) and opens it again after.
- **Attaching to what runs.** The toolbar's **Attach to Running Firmware** button, beside Run and Debug, debugs the selected configuration's board without building or programming it, with the image `sigoc` last programmed to that target (`sigoc gdb --last-image`; each `sigoc flash` and debug launch keeps a copy in the user's cache). With sharing on, an agent's session already open on the board is joined.
- **Faster debug starts.** With **Keep the debug probe connected between debug sessions** (on by default when sharing), the daemon keeps each board's GDB server (OpenOCD or J-Link) running after its session ends, and the next debug start programs the board through it with GDB's `load`, skipping the server's start and a separate programmer run. Boards whose programming needs more than the probe (an ESP32's app image, every core of a multi-core target, external flash loaders) start as before. A kept server holds the probe: `sigoc flash` and the IDE's Flash runs ask the daemon to free it first, and one left unused for 10 minutes stops.
- **Status.** The SiGo icon in GoLand's status bar shows the boards' state (gray: none debugged, green: running, amber: halted, red: faulted). Its tooltip and popup list each session (where it stopped, who drives it), the probes kept connected, the agents connected and the monitored port, with the daemon's log and a **Stop the Daemon** action. `sigoc daemon watch` prints the same status as JSON lines.

`sigoc daemon` flags: `--allow-flash`, `--allow-writes` and `--max-timeout` work as in [Options and safety](#3-options-and-safety), for every agent connected; `--idle-timeout` (default `2m`) ends the daemon once it has had no clients and no session that long. A `--connect` bridge that starts the daemon passes its own flags; a running daemon keeps its own, except that the IDE's settings win: `sigoc dap --connect --allow-flash=… --allow-writes=…` sets them on the daemon, running or not. In GoLand they are **Agents may program boards** and **Agents may write target memory** under **Settings | Languages & Frameworks | SiGo**, applied when a debug session starts.

| Command | Does |
| --- | --- |
| `sigoc daemon start` | Start the project's daemon in the background. |
| `sigoc daemon status` | Show its URL, token, socket and log. |
| `sigoc daemon watch` | Print its sessions, clients and kept servers as JSON lines, as they change. |
| `sigoc daemon stop` | End it, and its debug session. |
| `sigoc daemon` | Run it in the foreground. |

The daemon's files (discovery, socket, log) are in `sigo/daemon` under the user's cache directory, readable by the user only. If the daemon dies, its debug adapter, GDB and QEMU end with it.

## 8. Troubleshooting

- **The agent doesn't list the tools.** Run `sigoc mcp --help` in the agent's environment to check that `sigoc` is on its `PATH`, and check the agent's MCP log for the server's stderr.
- **`debug_start` fails with the probe in use.** Another debugger (the IDE, a terminal `sigoc gdb`) holds the probe. Only one program can use a probe at a time. To debug alongside the IDE, share the session through `sigoc daemon` (section 7).
- **Agent calls fail with `busy: ide-has-control`.** The user is stepping in the IDE. Continuing there hands control back.
- **Serial output is missing.** Another program, such as the IDE's console or a terminal `sigoc monitor`, may hold the port. `serial_monitor` with `action: status` shows the monitor's last status line.
- **A session ended.** `debug_state` gives the reason, such as the program exited, the GDB server exited, or GDB exited, along with the end of the debugger's console.
