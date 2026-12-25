package mcpserver

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

const maxLogWait = 30 * time.Second

func (s *Server) addLogTools(server *mcp.Server) {
	mcp.AddTool(server, &mcp.Tool{
		Name:  "logs_read",
		Title: "Read output",
		Description: `Read output by cursor from a source:
- serial: the board's serial port (started with serial_monitor, or here with the default port: the only USB serial port).
- console: the debugger's console: GDB and sigoc messages, and program output that reaches the debugger (QEMU semihosting, println under QEMU).
- sigoc: build, flash and test log lines.
Without cursor, returns the last max_lines lines; pass the result's next as cursor to read only what comes after. wait_ms waits for new output when there is none (after debug_continue or flash, say). dropped counts lines lost because the reader fell behind.
With several debug sessions, console holds every session's lines in arrival order, tagged in sessions; session reads only that session's.`,
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, s.logsRead)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "serial_monitor",
		Title: "Serial monitor",
		Description: `Start, stop or check the serial monitor that copies the board's serial port into logs_read's serial source. It keeps the port across resets and re-enumeration, and is closed while the board is flashed, then reopened.
port: device path, USB serial number or VID:PID (default: the only USB serial port); baud default 115200.`,
	}, s.serialMonitorTool)
}

type logsReadIn struct {
	Source   string `json:"source,omitempty" jsonschema:"serial, console (default) or sigoc"`
	Cursor   *int   `json:"cursor,omitempty" jsonschema:"read from here: a previous result's next (default: the last max_lines lines)"`
	MaxLines int    `json:"max_lines,omitempty" jsonschema:"lines to return (default 100, at most 1000)"`
	WaitMs   int    `json:"wait_ms,omitempty" jsonschema:"wait this long for output when there is none (at most 30000)"`
	Session  int    `json:"session,omitempty" jsonschema:"console: only this debug session's lines"`
}

type logsReadOut struct {
	LogRead
	// Serial is the monitor's state, for the serial source.
	Serial *serialStatus `json:"serial,omitempty"`
}

type serialStatus struct {
	Running bool   `json:"running"`
	Port    string `json:"port,omitempty"`
	Baud    int    `json:"baud,omitempty"`
	Status  string `json:"status,omitempty" jsonschema:"the monitor's last status line"`
}

func (s *Server) serialStatusNow() *serialStatus {
	running, cfg, status := s.serialState()
	return &serialStatus{Running: running, Port: cfg.Port, Baud: cfg.Baud, Status: status}
}

func (s *Server) logsRead(ctx context.Context, _ *mcp.CallToolRequest, in logsReadIn) (*mcp.CallToolResult, logsReadOut, error) {
	source := in.Source
	if source == "" {
		source = sourceConsole
	}
	if !slices.Contains(logSources, source) {
		return nil, logsReadOut{}, fmt.Errorf("source %q: want %s", in.Source, strings.Join(logSources, ", "))
	}
	var out logsReadOut
	if in.Session != 0 && source != sourceConsole {
		return nil, out, errors.New("session applies to the console source only")
	}
	if source == sourceSerial {
		if running, _, _ := s.serialState(); !running {
			if err := s.startSerial(serialConfig{}); err != nil {
				return nil, out, fmt.Errorf("starting the serial monitor: %v (choose a port with serial_monitor)", err)
			}
		}
	}
	n := in.MaxLines
	if n <= 0 {
		n = 100
	}
	n = min(n, 1000)
	cursor := -1
	if in.Cursor != nil {
		if *in.Cursor < 0 {
			return nil, out, fmt.Errorf("cursor %d: cursors start at 0", *in.Cursor)
		}
		cursor = *in.Cursor
	}
	wait := min(time.Duration(max(in.WaitMs, 0))*time.Millisecond, maxLogWait)
	out.LogRead = s.logs.rings[source].read(ctx, cursor, n, wait, in.Session)
	out.Source = source
	if source == sourceSerial {
		out.Serial = s.serialStatusNow()
	}
	return nil, out, nil
}

type serialMonitorIn struct {
	Action string `json:"action,omitempty" jsonschema:"start (default), stop or status"`
	Port   string `json:"port,omitempty" jsonschema:"serial port: device path, USB serial number or VID:PID"`
	Baud   int    `json:"baud,omitempty" jsonschema:"baud rate (default 115200)"`
}

type serialMonitorOut struct {
	Serial serialStatus `json:"serial"`
	// Cursor is the serial source's cursor when the monitor started: read
	// from it to see only what came after.
	Cursor int `json:"cursor"`
}

func (s *Server) serialMonitorTool(ctx context.Context, _ *mcp.CallToolRequest, in serialMonitorIn) (*mcp.CallToolResult, serialMonitorOut, error) {
	var out serialMonitorOut
	out.Cursor = s.logs.cursors()[sourceSerial]
	switch in.Action {
	case "", "start":
		if in.Baud < 0 {
			return nil, out, fmt.Errorf("baud %d", in.Baud)
		}
		if err := s.startSerial(serialConfig{Port: in.Port, Baud: in.Baud}); err != nil {
			return nil, out, err
		}
	case "stop":
		s.stopSerial()
	case "status":
	default:
		return nil, out, fmt.Errorf("action %q: want start, stop or status", in.Action)
	}
	out.Serial = *s.serialStatusNow()
	return nil, out, nil
}
