package mcpserver

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// Inspection (plan Phase 3): values, goroutines, heap, peripherals,
// memory and faults, through the session's adapter. All of them need the
// target stopped.

// stoppedGeneration returns the session's stop count, or an error unless
// it is stopped.
func (s *Session) stoppedGeneration() (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch s.state {
	case stateStopped:
		return s.stops, nil
	case stateEnded:
		return 0, errEnded
	case stateLaunching:
		return 0, errLaunching
	}
	return 0, errNotStopped
}

// frameID returns the DAP frame id of frame index (0 is innermost) on
// thread (0: the stopped thread).
func (s *Session) frameID(ctx context.Context, thread, index int) (int, error) {
	if thread == 0 {
		s.mu.Lock()
		thread = s.stop.threadID
		s.mu.Unlock()
	}
	frames, err := s.stack(ctx, thread, index+1)
	if err != nil {
		return 0, err
	}
	if index >= len(frames) {
		return 0, fmt.Errorf("frame %d: the stack has %d frames", index, len(frames))
	}
	return frames[index].ID, nil
}

// Value is a Go value, with its children to a depth.
type Value struct {
	Name  string `json:"name,omitempty"`
	Value string `json:"value"`
	Type  string `json:"type,omitempty"`
	// Ref names the value's unexpanded children for debug_variables; it
	// lasts until the target runs.
	Ref      string  `json:"ref,omitempty"`
	Children []Value `json:"children,omitempty"`
	// More is how many children weren't listed.
	More int `json:"more,omitempty"`
}

type dapVariable struct {
	Name     string `json:"name"`
	Value    string `json:"value"`
	Result   string `json:"result"`
	Type     string `json:"type"`
	Ref      int    `json:"variablesReference"`
	Indexed  int    `json:"indexedVariables"`
	Named    int    `json:"namedVariables"`
	MemoryRf string `json:"memoryReference"`
}

// valueLimits bound a value tree.
type valueLimits struct {
	depth    int // levels of children to expand
	children int // children listed per value
	budget   int // values in the whole tree
}

func (l *valueLimits) normalize(depth, children int) {
	l.depth = min(max(depth, 0), 6)
	if children <= 0 {
		children = 20
	}
	l.children = min(children, 200)
	l.budget = 300
}

// refText encodes a variables reference with the session and stop it
// belongs to.
func (s *Session) refText(gen, ref int) string {
	if ref == 0 {
		return ""
	}
	return fmt.Sprintf("%d.%d.%d", s.ID, gen, ref)
}

// parseRef decodes refText; a ref from another session or stop is stale.
func (s *Session) parseRef(text string, gen int) (int, error) {
	parts := strings.Split(text, ".")
	if len(parts) != 3 {
		return 0, fmt.Errorf("ref %q: not a ref from debug_evaluate or debug_variables", text)
	}
	var n [3]int
	for i, p := range parts {
		v, err := strconv.Atoi(p)
		if err != nil {
			return 0, fmt.Errorf("ref %q: not a ref from debug_evaluate or debug_variables", text)
		}
		n[i] = v
	}
	if n[0] != s.ID || n[1] != gen {
		return 0, fmt.Errorf("ref %q is stale: the target has run since; evaluate again", text)
	}
	return n[2], nil
}

// children lists a variables reference's children, expanding each to the
// remaining depth.
func (s *Session) children(ctx context.Context, gen, ref int, lim *valueLimits, depth int, indexed int) ([]Value, int, error) {
	args := map[string]any{"variablesReference": ref}
	if indexed > 0 {
		args["filter"] = "indexed"
		args["start"] = 0
		args["count"] = min(indexed, lim.children)
	}
	var body struct {
		Variables []dapVariable `json:"variables"`
	}
	if err := s.conn.call(ctx, "variables", args, &body); err != nil {
		return nil, 0, err
	}
	vars := body.Variables
	more := 0
	if indexed > len(vars) {
		more = indexed - len(vars)
	}
	if len(vars) > lim.children {
		more += len(vars) - lim.children
		vars = vars[:lim.children]
	}
	out := make([]Value, 0, len(vars))
	for _, v := range vars {
		if lim.budget <= 0 {
			more += len(vars) - len(out)
			break
		}
		lim.budget--
		out = append(out, s.value(ctx, gen, v, v.Value, lim, depth))
	}
	return out, more, nil
}

// value converts a DAP variable, expanding its children to depth.
func (s *Session) value(ctx context.Context, gen int, v dapVariable, text string, lim *valueLimits, depth int) Value {
	val := Value{Name: v.Name, Value: text, Type: v.Type}
	if v.Ref == 0 {
		return val
	}
	if depth <= 0 || lim.budget <= 0 {
		val.Ref = s.refText(gen, v.Ref)
		return val
	}
	kids, more, err := s.children(ctx, gen, v.Ref, lim, depth-1, v.Indexed)
	if err != nil {
		val.Ref = s.refText(gen, v.Ref)
		return val
	}
	val.Children, val.More = kids, more
	if more > 0 {
		val.Ref = s.refText(gen, v.Ref)
	}
	return val
}

// Evaluate evaluates a Go expression in a frame.
func (s *Session) Evaluate(ctx context.Context, expr string, thread, frame, depth, children int) (Value, error) {
	gen, err := s.stoppedGeneration()
	if err != nil {
		return Value{}, err
	}
	id, err := s.frameID(ctx, thread, frame)
	if err != nil {
		return Value{}, err
	}
	var v dapVariable
	if err := s.conn.call(ctx, "evaluate", map[string]any{"expression": expr, "frameId": id, "context": "watch"}, &v); err != nil {
		var re *requestError
		if errors.As(err, &re) {
			return Value{}, fmt.Errorf("%s: %s", expr, re.message)
		}
		return Value{}, err
	}
	var lim valueLimits
	lim.normalize(depth, children)
	return s.value(ctx, gen, v, v.Result, &lim, lim.depth), nil
}

// VariablesResult is a scope's or value's variables.
type VariablesResult struct {
	Scope     string   `json:"scope,omitempty"`
	Scopes    []string `json:"scopes,omitempty" jsonschema:"the frame's scopes"`
	Variables []Value  `json:"variables"`
	More      int      `json:"more,omitempty"`
}

// Variables lists a frame's scope, or a ref's children.
func (s *Session) Variables(ctx context.Context, ref string, scope string, thread, frame, depth, max int) (VariablesResult, error) {
	gen, err := s.stoppedGeneration()
	if err != nil {
		return VariablesResult{}, err
	}
	var lim valueLimits
	lim.normalize(depth, max)
	if max <= 0 {
		lim.children = 50
	}
	if ref != "" {
		n, err := s.parseRef(ref, gen)
		if err != nil {
			return VariablesResult{}, err
		}
		vars, more, err := s.children(ctx, gen, n, &lim, lim.depth, 0)
		return VariablesResult{Variables: vars, More: more}, err
	}
	id, err := s.frameID(ctx, thread, frame)
	if err != nil {
		return VariablesResult{}, err
	}
	var body struct {
		Scopes []struct {
			Name string `json:"name"`
			Ref  int    `json:"variablesReference"`
			Hint string `json:"presentationHint"`
		} `json:"scopes"`
	}
	if err := s.conn.call(ctx, "scopes", map[string]any{"frameId": id}, &body); err != nil {
		return VariablesResult{}, err
	}
	out := VariablesResult{}
	for _, sc := range body.Scopes {
		out.Scopes = append(out.Scopes, sc.Name)
	}
	pick := -1
	want := strings.ToLower(scope)
	for i, sc := range body.Scopes {
		name := strings.ToLower(sc.Name)
		switch {
		case want == "" && (sc.Hint == "locals" || name == "locals"):
			pick = i
		case want != "" && (name == want || strings.HasPrefix(name, want) ||
			(want == "args" && (strings.HasPrefix(name, "arg") || strings.HasPrefix(name, "param")))):
			pick = i
		}
		if pick >= 0 {
			break
		}
	}
	if pick < 0 && want == "" {
		// No locals in this frame: nothing to list (Registers isn't a
		// default).
		out.Variables = []Value{}
		return out, nil
	}
	if pick < 0 {
		return out, fmt.Errorf("scope %q: the frame has %s", scope, strings.Join(out.Scopes, ", "))
	}
	out.Scope = body.Scopes[pick].Name
	vars, more, err := s.children(ctx, gen, body.Scopes[pick].Ref, &lim, lim.depth, 0)
	out.Variables, out.More = vars, more
	if out.Variables == nil {
		out.Variables = []Value{}
	}
	return out, err
}

// Goroutine is a goroutine as the runtime middleware reports it.
type Goroutine struct {
	ID        int     `json:"id"`
	ThreadID  int     `json:"threadId,omitempty" jsonschema:"thread id for the thread argument of other debug tools"`
	Function  string  `json:"function,omitempty"`
	State     string  `json:"state,omitempty"`
	Location  string  `json:"location,omitempty"`
	Current   bool    `json:"current,omitempty"`
	Idle      bool    `json:"idle,omitempty"`
	Core      *int    `json:"core,omitempty"`
	StackSize *uint64 `json:"stackSize,omitempty"`
	StackUsed *uint64 `json:"stackUsed,omitempty"`
	StackPeak *uint64 `json:"stackPeak,omitempty"`
	Stack     []Frame `json:"stack,omitempty"`
}

// Goroutines lists the goroutines, with frames of stack each.
func (s *Session) Goroutines(ctx context.Context, max, frames int) ([]Goroutine, int, string, error) {
	if _, err := s.stoppedGeneration(); err != nil {
		return nil, 0, "", err
	}
	var body struct {
		Goroutines []Goroutine `json:"goroutines"`
		Message    string      `json:"message"`
	}
	if err := s.conn.call(ctx, "sigo/goroutines", nil, &body); err != nil {
		return nil, 0, "", err
	}
	gs := body.Goroutines
	more := 0
	if len(gs) > max {
		more = len(gs) - max
		gs = gs[:max]
	}
	if frames > 0 {
		for i := range gs {
			if gs[i].ThreadID == 0 {
				continue
			}
			if st, err := s.stack(ctx, gs[i].ThreadID, frames); err == nil {
				gs[i].Stack = st
			}
		}
	}
	return gs, more, body.Message, nil
}

// raw sends a request and returns its body as JSON.
func (s *Session) raw(ctx context.Context, command string, args any) (map[string]any, error) {
	if _, err := s.stoppedGeneration(); err != nil {
		return nil, err
	}
	var body map[string]any
	err := s.conn.call(ctx, command, args, &body)
	return body, err
}

// --- peripherals ---

// peripheralMap mirrors builder.PeripheralMap (sigo/peripherals).
type peripheralMap struct {
	CPU         string            `json:"cpu"`
	Peripherals []peripheralEntry `json:"peripherals"`
}

type peripheralEntry struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Type        string          `json:"type"`
	Base        uint64          `json:"base"`
	Core        bool            `json:"core"`
	Registers   []registerEntry `json:"registers"`
}

type registerEntry struct {
	Name        string       `json:"name"`
	Description string       `json:"description"`
	Address     uint64       `json:"address"`
	Size        int          `json:"size"`
	Access      string       `json:"access"`
	Fields      []fieldEntry `json:"fields"`
}

type fieldEntry struct {
	Name   string `json:"name"`
	Offset int    `json:"offset"`
	Width  int    `json:"width"`
	Access string `json:"access"`
	Enums  []struct {
		Name  string `json:"name"`
		Value int64  `json:"value"`
	} `json:"enums"`
}

// peripheralCache is the session's peripheral map, kept once loaded.
type peripheralCache struct {
	mu sync.Mutex
	m  *peripheralMap
}

func (s *Session) peripherals(ctx context.Context) (*peripheralMap, error) {
	s.periphs.mu.Lock()
	defer s.periphs.mu.Unlock()
	if s.periphs.m != nil {
		return s.periphs.m, nil
	}
	var m peripheralMap
	if err := s.conn.call(ctx, "sigo/peripherals", nil, &m); err != nil {
		var re *requestError
		if errors.As(err, &re) {
			return nil, errors.New(re.message)
		}
		return nil, err
	}
	s.periphs.m = &m
	return &m, nil
}

// --- symbols ---

type symbolEntry struct {
	Name    string `json:"name"`
	Address uint64 `json:"address"`
	Size    uint64 `json:"size"`
	Kind    string `json:"kind"`
}

// symbolCache is the firmware's symbols, kept once loaded.
type symbolCache struct {
	mu   sync.Mutex
	list []symbolEntry
}

// symbol finds a symbol by name: exact, or a unique match of name's
// package-relative form ("main.counter", "counter").
func (s *Session) symbol(ctx context.Context, name string) (string, uint64, uint64, error) {
	s.syms.mu.Lock()
	defer s.syms.mu.Unlock()
	if s.syms.list == nil {
		var body struct {
			Symbols []symbolEntry `json:"symbols"`
		}
		if err := s.conn.call(ctx, "sigo/symbols", nil, &body); err != nil {
			return "", 0, 0, err
		}
		s.syms.list = body.Symbols
		if s.syms.list == nil {
			s.syms.list = []symbolEntry{}
		}
	}
	var matches []int
	short := strings.TrimPrefix(name, "main.")
	for i, sym := range s.syms.list {
		if sym.Name == name {
			return sym.Name, sym.Address, sym.Size, nil
		}
		if strings.HasSuffix(sym.Name, "."+short) || strings.HasSuffix(sym.Name, "/"+name) {
			matches = append(matches, i)
		}
	}
	switch len(matches) {
	case 0:
		return "", 0, 0, fmt.Errorf("no symbol %q", name)
	case 1:
		sym := s.syms.list[matches[0]]
		return sym.Name, sym.Address, sym.Size, nil
	}
	var names []string
	for _, i := range matches[:min(len(matches), 8)] {
		names = append(names, s.syms.list[i].Name)
	}
	sort.Strings(names)
	return "", 0, 0, fmt.Errorf("symbol %q is ambiguous: %s", name, strings.Join(names, ", "))
}

// readMemory reads n bytes at addr.
func (s *Session) readMemory(ctx context.Context, addr uint64, n int) ([]byte, error) {
	if _, err := s.stoppedGeneration(); err != nil {
		return nil, err
	}
	var body struct {
		Data           string `json:"data"`
		UnreadableByte int    `json:"unreadableBytes"`
	}
	if err := s.conn.call(ctx, "readMemory", map[string]any{"memoryReference": fmt.Sprintf("%#x", addr), "count": n}, &body); err != nil {
		return nil, err
	}
	return base64.StdEncoding.DecodeString(body.Data)
}

// readRegisters reads registers (address, size in bits) one at a time.
func (s *Session) readRegisters(ctx context.Context, regs []map[string]any) ([]*uint64, []string, error) {
	var body struct {
		Values []struct {
			Value *uint64 `json:"value"`
			Error string  `json:"error"`
		} `json:"values"`
	}
	if err := s.conn.call(ctx, "sigo/readRegisters", map[string]any{"registers": regs}, &body); err != nil {
		return nil, nil, err
	}
	vals := make([]*uint64, len(regs))
	errs := make([]string, len(regs))
	for i := range regs {
		if i < len(body.Values) {
			vals[i], errs[i] = body.Values[i].Value, body.Values[i].Error
		}
	}
	return vals, errs, nil
}

// fault returns the decoded exception the target is stopped at.
func (s *Session) fault(ctx context.Context) (*dap.Fault, error) {
	if _, err := s.stoppedGeneration(); err != nil {
		return nil, err
	}
	var f dap.Fault
	if err := s.conn.call(ctx, "sigo/fault", nil, &f); err != nil {
		var re *requestError
		if errors.As(err, &re) {
			return nil, errors.New(re.message)
		}
		return nil, err
	}
	return &f, nil
}
