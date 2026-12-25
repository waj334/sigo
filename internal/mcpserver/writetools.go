package mcpserver

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// Target writes (plan section 7): peripheral registers, variables and raw
// memory. All of them are refused unless the person who configured the
// server started it with --allow-writes; raw memory writes go only to the
// target's RAM. Flash and option bytes are only written by flash.

var errWritesDisabled = errors.New("writing target memory is disabled for agents: the user can allow it with sigoc mcp --allow-writes, or in the IDE's SiGo settings")

const maxMemoryWrite = 4096

func (s *Server) addWriteTools(server *mcp.Server) {
	mcp.AddTool(server, &mcp.Tool{
		Name:        "peripherals_write",
		Title:       "Write a peripheral register",
		Description: `Write a peripheral register while the target is stopped: set fields by name (the other fields keep their values; bits that clear or set on writing are left alone) or the whole value. Returns the register read back. Needs the server started with --allow-writes.`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.peripheralsWrite)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_set_variable",
		Title:       "Set a variable",
		Description: `Assign a value to a variable or other assignable Go expression in a frame while the target is stopped (x, s.count, buf[3]). Returns the new value. Needs the server started with --allow-writes.`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.debugSetVariable)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_memory_write",
		Title:       "Write memory",
		Description: `Write bytes to the target's RAM while it is stopped, at an address or a symbol (plus offset). Only RAM regions of the target's memory map are writable: flash goes through flash. Needs the server started with --allow-writes.`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.debugMemoryWrite)
}

// --- peripherals_write ---

type peripheralsWriteIn struct {
	sessionArg
	Peripheral string            `json:"peripheral" jsonschema:"peripheral name, as peripherals_read lists it"`
	Register   string            `json:"register" jsonschema:"register name"`
	Fields     map[string]uint64 `json:"fields,omitempty" jsonschema:"fields to set, by name, to values (or use value)"`
	Value      string            `json:"value,omitempty" jsonschema:"the whole register's value, such as 0x1f (instead of fields)"`
}

type peripheralsWriteOut struct {
	Written  string         `json:"written" jsonschema:"the value written"`
	Register *RegisterValue `json:"register,omitempty" jsonschema:"the register read back (absent for a write-only register)"`
}

// writeNeutral returns the bits of fields that a write must not touch,
// with the value that leaves them alone: 0 for write-one-to-clear, set
// or toggle and write-only fields, 1 for write-zero-to-clear.
func writeNeutral(access string) (keep bool, one bool) {
	switch {
	case strings.Contains(access, "0C"):
		return true, true
	case strings.Contains(access, "1C"), strings.Contains(access, "1S"), strings.Contains(access, "1T"), access == "W":
		return true, false
	}
	return false, false
}

func (s *Server) peripheralsWrite(ctx context.Context, _ *mcp.CallToolRequest, in peripheralsWriteIn) (*mcp.CallToolResult, peripheralsWriteOut, error) {
	var out peripheralsWriteOut
	if !s.allowWrites() {
		return nil, out, errWritesDisabled
	}
	if (len(in.Fields) == 0) == (in.Value == "") {
		return nil, out, errors.New("give fields or value")
	}
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, out, err
	}
	defer cancel()
	if _, err := sess.stoppedGeneration(); err != nil {
		return nil, out, err
	}
	pm, err := sess.peripherals(ctx)
	if err != nil {
		return nil, out, err
	}
	pi := slices.IndexFunc(pm.Peripherals, func(p peripheralEntry) bool { return strings.EqualFold(p.Name, in.Peripheral) })
	if pi < 0 {
		return nil, out, fmt.Errorf("no peripheral %q: peripherals_read lists them", in.Peripheral)
	}
	p := &pm.Peripherals[pi]
	ri := slices.IndexFunc(p.Registers, func(r registerEntry) bool { return strings.EqualFold(r.Name, in.Register) })
	if ri < 0 {
		return nil, out, fmt.Errorf("%s has no register %q", p.Name, in.Register)
	}
	r := &p.Registers[ri]
	if r.Access == "R" {
		return nil, out, fmt.Errorf("%s.%s is read-only", p.Name, r.Name)
	}
	if r.Size <= 0 || r.Size > 64 {
		return nil, out, fmt.Errorf("%s.%s: size %d", p.Name, r.Name, r.Size)
	}
	regMask := uint64(1)<<r.Size - 1
	if r.Size == 64 {
		regMask = ^uint64(0)
	}
	ref := map[string]any{"address": r.Address, "size": r.Size}

	var value uint64
	if in.Value != "" {
		v, err := strconv.ParseUint(in.Value, 0, 64)
		if err != nil {
			return nil, out, fmt.Errorf("value %q: %v", in.Value, err)
		}
		if v&^regMask != 0 {
			return nil, out, fmt.Errorf("value %#x doesn't fit %s.%s's %d bits", v, p.Name, r.Name, r.Size)
		}
		value = v
	} else {
		// Read, change the named fields, write back the rest unchanged
		// (except bits that act on writing).
		if r.Access != "W" {
			vals, errs, err := sess.readRegisters(ctx, []map[string]any{ref})
			if err != nil {
				return nil, out, err
			}
			if vals[0] == nil {
				return nil, out, fmt.Errorf("reading %s.%s: %s", p.Name, r.Name, errs[0])
			}
			value = *vals[0]
		}
		names := make([]string, 0, len(in.Fields))
		for n := range in.Fields {
			names = append(names, n)
		}
		sort.Strings(names)
		set := map[int]bool{}
		for _, n := range names {
			fi := slices.IndexFunc(r.Fields, func(f fieldEntry) bool { return strings.EqualFold(f.Name, n) })
			if fi < 0 {
				return nil, out, fmt.Errorf("%s.%s has no field %q", p.Name, r.Name, n)
			}
			f := r.Fields[fi]
			if f.Access == "R" || f.Access == "RC" {
				return nil, out, fmt.Errorf("%s.%s.%s is read-only", p.Name, r.Name, f.Name)
			}
			if f.Width <= 0 || f.Offset < 0 || f.Offset+f.Width > r.Size {
				return nil, out, fmt.Errorf("%s.%s.%s has a broken definition", p.Name, r.Name, f.Name)
			}
			mask := uint64(1)<<f.Width - 1
			v := in.Fields[n]
			if v&^mask != 0 {
				return nil, out, fmt.Errorf("%s.%s.%s is %d bits: %d doesn't fit", p.Name, r.Name, f.Name, f.Width, v)
			}
			value = value&^(mask<<f.Offset) | v<<f.Offset
			set[fi] = true
		}
		for i, f := range r.Fields {
			if set[i] || f.Width <= 0 || f.Offset < 0 || f.Offset+f.Width > r.Size {
				continue
			}
			if keep, one := writeNeutral(f.Access); keep {
				mask := (uint64(1)<<f.Width - 1) << f.Offset
				value &^= mask
				if one {
					value |= mask
				}
			}
		}
	}
	out.Written = fmt.Sprintf("0x%0*x", (r.Size+3)/4, value)
	if err := sess.conn.call(ctx, "sigo/writeRegister", map[string]any{"address": r.Address, "size": r.Size, "value": value}, nil); err != nil {
		return nil, out, fmt.Errorf("writing %s.%s: %w", p.Name, r.Name, err)
	}
	if r.Access == "W" {
		return nil, out, nil
	}
	vals, errs, err := sess.readRegisters(ctx, []map[string]any{ref})
	if err != nil {
		return nil, out, err
	}
	rv := RegisterValue{Name: r.Name, Address: fmt.Sprintf("%#x", r.Address)}
	if vals[0] == nil {
		rv.Error = errs[0]
	} else {
		rv.Value = fmt.Sprintf("0x%0*x", (r.Size+3)/4, *vals[0])
		rv.Fields = decodeFields(r, *vals[0])
	}
	out.Register = &rv
	return nil, out, nil
}

// --- debug_set_variable ---

type debugSetVariableIn struct {
	sessionArg
	Expression string `json:"expression" jsonschema:"what to assign: a variable or other assignable Go expression"`
	Value      string `json:"value" jsonschema:"the new value, as a Go expression"`
	Frame      int    `json:"frame,omitempty" jsonschema:"stack frame, 0 (default) is innermost"`
	Thread     int    `json:"thread,omitempty" jsonschema:"goroutine's thread id (default: the stopped one)"`
}

type debugSetVariableOut struct {
	Expression string `json:"expression"`
	Value      string `json:"value" jsonschema:"the expression's new value"`
	Type       string `json:"type,omitempty"`
}

func (s *Server) debugSetVariable(ctx context.Context, _ *mcp.CallToolRequest, in debugSetVariableIn) (*mcp.CallToolResult, debugSetVariableOut, error) {
	var out debugSetVariableOut
	if !s.allowWrites() {
		return nil, out, errWritesDisabled
	}
	if strings.TrimSpace(in.Expression) == "" || strings.TrimSpace(in.Value) == "" {
		return nil, out, errors.New("give expression and value")
	}
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, out, err
	}
	defer cancel()
	if _, err := sess.stoppedGeneration(); err != nil {
		return nil, out, err
	}
	frame, err := sess.frameID(ctx, in.Thread, in.Frame)
	if err != nil {
		return nil, out, err
	}
	var body struct {
		Value string `json:"value"`
		Type  string `json:"type"`
	}
	if err := sess.conn.call(ctx, "setExpression", map[string]any{"expression": in.Expression, "value": in.Value, "frameId": frame}, &body); err != nil {
		var re *requestError
		if errors.As(err, &re) {
			return nil, out, fmt.Errorf("setting %s: %s", in.Expression, re.message)
		}
		return nil, out, err
	}
	out = debugSetVariableOut{Expression: in.Expression, Value: body.Value, Type: body.Type}
	return nil, out, nil
}

// --- debug_memory_write ---

type debugMemoryWriteIn struct {
	sessionArg
	Address string `json:"address,omitempty" jsonschema:"start address, such as 0x20000100"`
	Symbol  string `json:"symbol,omitempty" jsonschema:"a variable's symbol, instead of address: main.buf"`
	Offset  int    `json:"offset,omitempty" jsonschema:"bytes after address or symbol to start at"`
	Hex     string `json:"hex" jsonschema:"bytes to write, in hex: 01ff20 (spaces allowed)"`
}

type debugMemoryWriteOut struct {
	Address string `json:"address"`
	Length  int    `json:"length"`
	Region  string `json:"region" jsonschema:"the RAM region written"`
}

// memRegion is a target memory region.
type memRegion struct {
	Name        string `json:"name"`
	Origin      uint64 `json:"origin"`
	Size        uint64 `json:"size"`
	NonVolatile bool   `json:"nonVolatile"`
}

// ramRegions returns the target's volatile memory regions, from the
// firmware's memory map (sigo/sizes).
func (s *Session) ramRegions(ctx context.Context) ([]memRegion, error) {
	var body struct {
		Combined *struct {
			Regions []memRegion `json:"regions"`
		} `json:"combined"`
		Images []struct {
			Primary bool `json:"primary"`
			Report  *struct {
				Regions []memRegion `json:"regions"`
			} `json:"report"`
		} `json:"images"`
	}
	if err := s.conn.call(ctx, "sigo/sizes", nil, &body); err != nil {
		return nil, err
	}
	var all []memRegion
	if body.Combined != nil {
		all = body.Combined.Regions
	}
	for _, img := range body.Images {
		if img.Report != nil {
			all = append(all, img.Report.Regions...)
		}
	}
	var ram []memRegion
	for _, r := range all {
		if !r.NonVolatile && r.Size > 0 {
			ram = append(ram, r)
		}
	}
	return ram, nil
}

func (s *Server) debugMemoryWrite(ctx context.Context, _ *mcp.CallToolRequest, in debugMemoryWriteIn) (*mcp.CallToolResult, debugMemoryWriteOut, error) {
	var out debugMemoryWriteOut
	if !s.allowWrites() {
		return nil, out, errWritesDisabled
	}
	if (in.Address == "") == (in.Symbol == "") {
		return nil, out, errors.New("give address or symbol")
	}
	if in.Offset < 0 {
		return nil, out, fmt.Errorf("offset %d", in.Offset)
	}
	data, err := hex.DecodeString(strings.Join(strings.Fields(strings.TrimPrefix(in.Hex, "0x")), ""))
	if err != nil {
		return nil, out, fmt.Errorf("hex: %v", err)
	}
	if len(data) == 0 || len(data) > maxMemoryWrite {
		return nil, out, fmt.Errorf("%d bytes: write 1 to %d", len(data), maxMemoryWrite)
	}
	sess, ctx, cancel, err := s.inspectCtx(ctx, in.Session)
	if err != nil {
		return nil, out, err
	}
	defer cancel()
	if _, err := sess.stoppedGeneration(); err != nil {
		return nil, out, err
	}
	var addr uint64
	if in.Symbol != "" {
		name, a, size, err := sess.symbol(ctx, in.Symbol)
		if err != nil {
			return nil, out, err
		}
		if size > 0 && uint64(in.Offset+len(data)) > size {
			return nil, out, fmt.Errorf("%s is %d bytes: writing %d at offset %d would go past it", name, size, len(data), in.Offset)
		}
		addr = a
	} else {
		addr, err = strconv.ParseUint(in.Address, 0, 64)
		if err != nil {
			return nil, out, fmt.Errorf("address %q: %v", in.Address, err)
		}
	}
	addr += uint64(in.Offset)
	end := addr + uint64(len(data))
	ram, err := sess.ramRegions(ctx)
	if err != nil {
		return nil, out, fmt.Errorf("the target's memory map: %w", err)
	}
	var region *memRegion
	for i := range ram {
		r := &ram[i]
		if addr >= r.Origin && end <= r.Origin+r.Size && end > addr {
			region = r
			break
		}
	}
	if region == nil {
		var names []string
		for _, r := range ram {
			names = append(names, fmt.Sprintf("%s 0x%08x-0x%08x", r.Name, r.Origin, r.Origin+r.Size))
		}
		return nil, out, fmt.Errorf("0x%08x-0x%08x isn't in one RAM region (%s): only RAM is writable", addr, end, strings.Join(names, ", "))
	}
	if err := sess.conn.call(ctx, "writeMemory", map[string]any{
		"memoryReference": fmt.Sprintf("%#x", addr),
		"data":            base64.StdEncoding.EncodeToString(data),
	}, nil); err != nil {
		return nil, out, fmt.Errorf("writing 0x%08x: %w", addr, err)
	}
	out = debugMemoryWriteOut{Address: fmt.Sprintf("0x%08x", addr), Length: len(data), Region: region.Name}
	return nil, out, nil
}
