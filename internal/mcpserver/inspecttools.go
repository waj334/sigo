package mcpserver

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// maxMemoryRead caps debug_memory.
const maxMemoryRead = 4096

func (s *Server) addInspectTools(server *mcp.Server) {
	readOnly := &mcp.ToolAnnotations{ReadOnlyHint: true}

	mcp.AddTool(server, &mcp.Tool{
		Name:  "debug_evaluate",
		Title: "Evaluate a Go expression",
		Description: `Evaluate a Go expression in a frame of the stopped target: variables, fields, indexing, len/cap, main.<name> for the main package's globals, pointer dereferences. Returns the value as Go shows it, with children (struct fields, elements, map entries, an interface's value) to depth levels.
Children not expanded have a ref for debug_variables; refs last until the target runs.`,
		Annotations:  readOnly,
		OutputSchema: valueSchema(map[string]any{"value": map[string]any{"$ref": "#/$defs/Value"}}, "value"),
	}, s.debugEvaluate)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_variables",
		Title:       "Variables",
		Description: `List a frame's variables (scope: locals by default; the result names the frame's scopes), or the children of a ref from debug_evaluate or debug_variables. Values read as Go; depth expands children.`,
		Annotations: readOnly,
		OutputSchema: valueSchema(map[string]any{
			"scope":     map[string]any{"type": "string"},
			"scopes":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "the frame's scopes"},
			"variables": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/Value"}},
			"more":      map[string]any{"type": "integer", "description": "variables not listed"},
		}, "variables"),
	}, s.debugVariables)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "debug_goroutines",
		Title: "Goroutines",
		Description: `List the goroutines of the stopped target: id, state, function and location, the core running it, and stack size, use and peak (the deepest the stack has been). frames adds that many stack frames to each.
Use a goroutine's threadId as the thread argument of debug_evaluate, debug_variables and debug_set_variable to look at its frames.`,
		Annotations: readOnly,
	}, s.debugGoroutines)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "heap_stats",
		Title:       "Heap use",
		Description: `The stopped target's heap: its region, total size, bytes used and free, and how fragmented the free space is (free blocks).`,
		Annotations: readOnly,
	}, s.heapStats)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "peripherals_read",
		Title: "Read peripheral registers",
		Description: `Read a peripheral's registers from the stopped target and decode their fields and enumerated values, from the chip's register definitions. Without peripheral, list the chip's peripherals (filter by name).
Each register is read on its own at its width. Registers with read-to-clear fields (status flags, FIFOs) change when read: they are skipped unless named in registers.`,
		Annotations: readOnly,
	}, s.peripheralsRead)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_memory",
		Title:       "Read memory",
		Description: `Read memory of the stopped target at an address or a symbol (a global variable or function: "main.counter", "pkg/path.table"), as hex bytes or 32-bit words, 16 bytes a row. length defaults to the symbol's size, else 64; at most 4096.`,
		Annotations: readOnly,
	}, s.debugMemory)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_fault",
		Title:       "Explain the fault",
		Description: `Decode the exception the target is stopped at (debug_state's reason "exception"): a panic's value and the code that panicked, or a hard fault's cause from the CPU's fault registers (Cortex-M CFSR/HFSR/MMFAR/BFAR, RISC-V mcause/mtval, Xtensa EXCCAUSE/EXCVADDR), the faulting address, the faulting instruction's source and its caller, and the exception frame's registers.`,
		Annotations: readOnly,
	}, s.debugFault)
}

// valueSchema is an output schema with Value, which the SDK can't infer:
// it is recursive.
func valueSchema(properties map[string]any, required ...string) map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": properties,
		"required":   required,
		"$defs": map[string]any{"Value": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name":     map[string]any{"type": "string"},
				"value":    map[string]any{"type": "string"},
				"type":     map[string]any{"type": "string"},
				"ref":      map[string]any{"type": "string", "description": "names unexpanded children for debug_variables, until the target runs"},
				"children": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/Value"}},
				"more":     map[string]any{"type": "integer", "description": "children not listed"},
			},
			"required": []string{"value"},
		}},
	}
}

func (s *Server) inspectCtx(ctx context.Context, id int) (*Session, context.Context, context.CancelFunc, error) {
	sess, err := s.activeSession(id)
	if err != nil {
		return nil, nil, nil, err
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	return sess, ctx, cancel, nil
}

// --- debug_evaluate ---

type debugEvaluateIn struct {
	sessionArg
	Expression  string `json:"expression" jsonschema:"Go expression"`
	Frame       int    `json:"frame,omitempty" jsonschema:"stack frame, 0 (default) is innermost"`
	Thread      int    `json:"thread,omitempty" jsonschema:"goroutine's thread id (default: the stopped one; see debug_goroutines)"`
	Depth       *int   `json:"depth,omitempty" jsonschema:"levels of children to expand (default 2, at most 6)"`
	MaxChildren int    `json:"max_children,omitempty" jsonschema:"children listed per value (default 20)"`
}

type debugEvaluateOut struct {
	Value Value `json:"value"`
}

func (s *Server) debugEvaluate(ctx context.Context, _ *mcp.CallToolRequest, in debugEvaluateIn) (*mcp.CallToolResult, debugEvaluateOut, error) {
	if strings.TrimSpace(in.Expression) == "" {
		return nil, debugEvaluateOut{}, errors.New("expression is empty")
	}
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, debugEvaluateOut{}, err
	}
	defer cancel()
	depth := 2
	if in.Depth != nil {
		depth = *in.Depth
	}
	v, err := sess.Evaluate(ctx, in.Expression, in.Thread, in.Frame, depth, in.MaxChildren)
	if err != nil {
		return nil, debugEvaluateOut{}, err
	}
	return nil, debugEvaluateOut{Value: v}, nil
}

// --- debug_variables ---

type debugVariablesIn struct {
	sessionArg
	Ref    string `json:"ref,omitempty" jsonschema:"list this ref's children instead of a scope"`
	Scope  string `json:"scope,omitempty" jsonschema:"scope name: Locals (default) or Registers"`
	Frame  int    `json:"frame,omitempty" jsonschema:"stack frame, 0 (default) is innermost"`
	Thread int    `json:"thread,omitempty" jsonschema:"goroutine's thread id (default: the stopped one)"`
	Depth  int    `json:"depth,omitempty" jsonschema:"levels of children to expand (default 0)"`
	Max    int    `json:"max,omitempty" jsonschema:"variables to list (default 50)"`
}

func (s *Server) debugVariables(ctx context.Context, _ *mcp.CallToolRequest, in debugVariablesIn) (*mcp.CallToolResult, VariablesResult, error) {
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, VariablesResult{}, err
	}
	defer cancel()
	out, err := sess.Variables(ctx, in.Ref, in.Scope, in.Thread, in.Frame, in.Depth, in.Max)
	if err != nil {
		return nil, VariablesResult{}, err
	}
	return nil, out, nil
}

// --- debug_goroutines ---

type debugGoroutinesIn struct {
	sessionArg
	Max    int `json:"max,omitempty" jsonschema:"goroutines to list (default 50)"`
	Frames int `json:"frames,omitempty" jsonschema:"stack frames to add to each goroutine (default 0, at most 20)"`
}

type debugGoroutinesOut struct {
	Goroutines []Goroutine `json:"goroutines"`
	More       int         `json:"more,omitempty"`
	Message    string      `json:"message,omitempty"`
}

func (s *Server) debugGoroutines(ctx context.Context, _ *mcp.CallToolRequest, in debugGoroutinesIn) (*mcp.CallToolResult, debugGoroutinesOut, error) {
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, debugGoroutinesOut{}, err
	}
	defer cancel()
	max := in.Max
	if max <= 0 {
		max = 50
	}
	gs, more, msg, err := sess.Goroutines(ctx, max, min(in.Frames, 20))
	if err != nil {
		return nil, debugGoroutinesOut{}, err
	}
	if gs == nil {
		gs = []Goroutine{}
	}
	return nil, debugGoroutinesOut{Goroutines: gs, More: more, Message: msg}, nil
}

// --- heap_stats ---

type heapStatsIn struct {
	sessionArg
}

func (s *Server) heapStats(ctx context.Context, _ *mcp.CallToolRequest, in heapStatsIn) (*mcp.CallToolResult, map[string]any, error) {
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, nil, err
	}
	defer cancel()
	out, err := sess.raw(ctx, "sigo/heap", nil)
	if err != nil {
		return nil, nil, err
	}
	return nil, out, nil
}

// --- peripherals_read ---

type peripheralsReadIn struct {
	sessionArg
	Peripheral string   `json:"peripheral,omitempty" jsonschema:"peripheral to read, such as GPIOA or SCB; omit to list peripherals"`
	Registers  []string `json:"registers,omitempty" jsonschema:"registers to read (default: all readable ones, without read-to-clear ones)"`
	Filter     string   `json:"filter,omitempty" jsonschema:"when listing, only peripherals whose name or type contains this"`
	Fields     *bool    `json:"fields,omitempty" jsonschema:"decode fields (default true)"`
}

// PeripheralEntry is a peripheral in a listing.
type PeripheralEntry struct {
	Name        string `json:"name"`
	Type        string `json:"type,omitempty"`
	Base        string `json:"base"`
	Registers   int    `json:"registers"`
	Description string `json:"description,omitempty"`
	Core        bool   `json:"core,omitempty" jsonschema:"one of the CPU's own peripherals"`
}

// RegisterValue is a register read.
type RegisterValue struct {
	Name    string `json:"name"`
	Address string `json:"address"`
	Value   string `json:"value,omitempty"`
	Error   string `json:"error,omitempty"`
	// Fields are NAME[high:low]=value, with the value's enum name in
	// parentheses: "MODE0[1:0]=1 (Output)". Fields 8 bits or wider are in
	// hex.
	Fields []string `json:"fields,omitempty" jsonschema:"each field as its name, bit range, value and enum name: MODE0[1:0]=1 (Output)"`
}

// fieldText formats a field's value.
func fieldText(name string, offset, width int, value uint64, enum string) string {
	bits := strconv.Itoa(offset + width - 1)
	if width > 1 {
		bits += ":" + strconv.Itoa(offset)
	}
	v := strconv.FormatUint(value, 10)
	if width >= 8 {
		v = fmt.Sprintf("%#x", value)
	}
	text := name + "[" + bits + "]=" + v
	if enum != "" {
		text += " (" + enum + ")"
	}
	return text
}

type peripheralsReadOut struct {
	CPU         string            `json:"cpu,omitempty"`
	Peripherals []PeripheralEntry `json:"peripherals,omitempty"`
	More        int               `json:"more,omitempty"`
	Peripheral  string            `json:"peripheral,omitempty"`
	Registers   []RegisterValue   `json:"registers,omitempty"`
	// Skipped are registers not read: write-only, or with read-to-clear
	// fields (name them to read them).
	Skipped []string `json:"skipped,omitempty"`
}

func readClears(access string) bool {
	return access == "RC" || access == "R1C"
}

func firstSentence(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if i := strings.Index(s, ". "); i > 0 {
		s = s[:i]
	}
	if len(s) > n {
		s = s[:n] + "…"
	}
	return s
}

func (s *Server) peripheralsRead(ctx context.Context, _ *mcp.CallToolRequest, in peripheralsReadIn) (*mcp.CallToolResult, peripheralsReadOut, error) {
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, peripheralsReadOut{}, err
	}
	defer cancel()
	pm, err := sess.peripherals(ctx)
	if err != nil {
		return nil, peripheralsReadOut{}, err
	}
	out := peripheralsReadOut{CPU: pm.CPU}
	if in.Peripheral == "" {
		f := strings.ToLower(in.Filter)
		for _, p := range pm.Peripherals {
			if f != "" && !strings.Contains(strings.ToLower(p.Name), f) && !strings.Contains(strings.ToLower(p.Type), f) {
				continue
			}
			if len(out.Peripherals) == 200 {
				out.More++
				continue
			}
			e := PeripheralEntry{Name: p.Name, Base: fmt.Sprintf("%#x", p.Base), Registers: len(p.Registers),
				Description: firstSentence(p.Description, 80), Core: p.Core}
			if p.Type != p.Name {
				e.Type = p.Type
			}
			out.Peripherals = append(out.Peripherals, e)
		}
		return nil, out, nil
	}
	pi := -1
	for i, p := range pm.Peripherals {
		if strings.EqualFold(p.Name, in.Peripheral) {
			pi = i
			break
		}
	}
	if pi < 0 {
		return nil, out, fmt.Errorf("no peripheral %q on %s: list them with peripherals_read and no peripheral", in.Peripheral, pm.CPU)
	}
	p := pm.Peripherals[pi]
	out.Peripheral = p.Name
	named := map[string]bool{}
	unmatched := map[string]string{}
	for _, r := range in.Registers {
		named[strings.ToLower(r)] = true
		unmatched[strings.ToLower(r)] = r
	}
	var picks []int
	for i, r := range p.Registers {
		explicit := named[strings.ToLower(r.Name)]
		if len(named) > 0 && !explicit {
			continue
		}
		if r.Access == "W" {
			out.Skipped = append(out.Skipped, r.Name+" (write-only)")
			continue
		}
		if !explicit {
			clears := false
			for _, f := range r.Fields {
				clears = clears || readClears(f.Access)
			}
			if clears {
				out.Skipped = append(out.Skipped, r.Name+" (reading clears it)")
				continue
			}
		}
		picks = append(picks, i)
		delete(unmatched, strings.ToLower(r.Name))
	}
	for _, name := range unmatched {
		return nil, out, fmt.Errorf("%s has no register %q", p.Name, name)
	}
	if len(picks) > 128 {
		return nil, out, fmt.Errorf("%s has %d registers: name the ones to read", p.Name, len(picks))
	}
	refs := make([]map[string]any, len(picks))
	for k, i := range picks {
		refs[k] = map[string]any{"address": p.Registers[i].Address, "size": p.Registers[i].Size}
	}
	vals, errs, err := sess.readRegisters(ctx, refs)
	if err != nil {
		return nil, out, err
	}
	decode := in.Fields == nil || *in.Fields
	for k, i := range picks {
		r := p.Registers[i]
		rv := RegisterValue{Name: r.Name, Address: fmt.Sprintf("%#x", r.Address), Error: errs[k]}
		if v := vals[k]; v != nil {
			rv.Value = fmt.Sprintf("0x%0*x", r.Size/4, *v)
			if decode {
				rv.Fields = decodeFields(&r, *v)
			}
		}
		out.Registers = append(out.Registers, rv)
	}
	return nil, out, nil
}

// decodeFields formats r's fields in value.
func decodeFields(r *registerEntry, v uint64) []string {
	var out []string
	for _, f := range r.Fields {
		if f.Width <= 0 || f.Offset < 0 || f.Offset+f.Width > 64 {
			continue // a broken definition
		}
		value := (v >> f.Offset) & (1<<f.Width - 1)
		enum := ""
		for _, e := range f.Enums {
			if uint64(e.Value) == value {
				enum = e.Name
				break
			}
		}
		out = append(out, fieldText(f.Name, f.Offset, f.Width, value, enum))
	}
	return out
}

// --- debug_memory ---

type debugMemoryIn struct {
	sessionArg
	Address string `json:"address,omitempty" jsonschema:"address, such as 0x20000000"`
	Symbol  string `json:"symbol,omitempty" jsonschema:"global variable or function name, instead of address"`
	Length  int    `json:"length,omitempty" jsonschema:"bytes to read (default: the symbol's size, else 64; at most 4096)"`
	Format  string `json:"format,omitempty" jsonschema:"hex (default: bytes and ASCII) or words (32-bit little-endian)"`
}

type debugMemoryOut struct {
	Address string   `json:"address"`
	Symbol  string   `json:"symbol,omitempty"`
	Length  int      `json:"length"`
	Rows    []string `json:"rows"`
}

func (s *Server) debugMemory(ctx context.Context, _ *mcp.CallToolRequest, in debugMemoryIn) (*mcp.CallToolResult, debugMemoryOut, error) {
	if (in.Address == "") == (in.Symbol == "") {
		return nil, debugMemoryOut{}, errors.New("give address or symbol")
	}
	if in.Format != "" && in.Format != "hex" && in.Format != "words" {
		return nil, debugMemoryOut{}, fmt.Errorf("format %q: want hex or words", in.Format)
	}
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, debugMemoryOut{}, err
	}
	defer cancel()
	var out debugMemoryOut
	var addr, size uint64
	if in.Symbol != "" {
		out.Symbol, addr, size, err = sess.symbol(ctx, in.Symbol)
		if err != nil {
			return nil, out, err
		}
	} else if addr, err = strconv.ParseUint(in.Address, 0, 64); err != nil {
		return nil, out, fmt.Errorf("address %q: %v", in.Address, err)
	}
	n := in.Length
	if n <= 0 {
		n = 64
		if size > 0 {
			n = int(size)
		}
	}
	n = min(n, maxMemoryRead)
	data, err := sess.readMemory(ctx, addr, n)
	if err != nil {
		return nil, out, err
	}
	out.Address, out.Length = fmt.Sprintf("%#x", addr), len(data)
	out.Rows = memoryRows(addr, data, in.Format == "words")
	return nil, out, nil
}

func memoryRows(addr uint64, data []byte, words bool) []string {
	rows := []string{}
	for off := 0; off < len(data); off += 16 {
		chunk := data[off:min(off+16, len(data))]
		var b strings.Builder
		fmt.Fprintf(&b, "0x%08x:", addr+uint64(off))
		if words {
			for i := 0; i+4 <= len(chunk); i += 4 {
				fmt.Fprintf(&b, " 0x%08x", uint32(chunk[i])|uint32(chunk[i+1])<<8|uint32(chunk[i+2])<<16|uint32(chunk[i+3])<<24)
			}
			for i := len(chunk) &^ 3; i < len(chunk); i++ {
				fmt.Fprintf(&b, " %02x", chunk[i])
			}
		} else {
			for i := 0; i < 16; i++ {
				if i < len(chunk) {
					fmt.Fprintf(&b, " %02x", chunk[i])
				} else {
					b.WriteString("   ")
				}
			}
			b.WriteString("  |")
			for _, c := range chunk {
				if c >= 0x20 && c < 0x7f {
					b.WriteByte(c)
				} else {
					b.WriteByte('.')
				}
			}
			b.WriteByte('|')
		}
		rows = append(rows, b.String())
	}
	return rows
}

// --- debug_fault ---

type debugFaultIn struct {
	sessionArg
	Registers *bool `json:"registers,omitempty" jsonschema:"include the fault and exception frame registers (default true)"`
}

type debugFaultOut struct {
	Fault   *dap.Fault  `json:"fault"`
	Session SessionInfo `json:"session"`
}

func (s *Server) debugFault(ctx context.Context, _ *mcp.CallToolRequest, in debugFaultIn) (*mcp.CallToolResult, debugFaultOut, error) {
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, debugFaultOut{}, err
	}
	defer cancel()
	f, err := sess.fault(ctx)
	if err != nil {
		return nil, debugFaultOut{}, err
	}
	if in.Registers != nil && !*in.Registers {
		f.Registers = nil
	}
	return nil, debugFaultOut{Fault: f, Session: sess.Describe(ctx)}, nil
}
