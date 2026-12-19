package dap

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Go values for the IDE.
//
// GDB debugs SiGo programs in its C mode. The compiler names DWARF types as
// Go spells them ("string", "[]uint8", "map[string]int", "error"), but GDB
// shows a string, slice, interface, map or channel as the runtime struct
// behind it. The proxy rewrites the variables and evaluate results GDB
// sends the IDE so that they read as Go:
//
//   - a string is its text, read by its length;
//   - a slice is its length and capacity (a []byte also previews its text),
//     and its children are its elements;
//   - an interface is nil, or its dynamic type and value, which is its child;
//   - a map is its length, and its children are its entries, by key;
//   - a channel is its length, capacity and whether it is closed;
//   - an int8 or uint8 is a number, without C's character;
//   - a nil pointer is nil;
//   - types are spelled in Go: *T and [N]T, not "T *" and "T [N]".
//
// Children the proxy makes up (a slice's elements, a map's entries, an
// interface's value) have references of its own, from virtualRefBase up;
// they last until the target runs, like GDB's.

const (
	// virtualRefBase is the first variables reference the proxy hands out;
	// GDB's count up from 1.
	virtualRefBase = 1 << 28
	// maxElements is the most elements or entries a slice or map shows.
	maxElements = 10000
	// maxStringBytes is the most of a string shown; maxBytePreview the most
	// of a []byte previewed as text.
	maxStringBytes = 1024
	maxBytePreview = 64
	// maxConcurrentRenders bounds the GDB requests one response makes at once.
	maxConcurrentRenders = 8
)

// variable is a DAP Variable (or an evaluate response body), as GDB sent it.
type variable = map[string]any

// virtualNode is a variable reference of the proxy's own.
type virtualNode struct {
	// children returns count children from start (count 0: all of them).
	children func(start, count int) ([]variable, error)
}

type values struct {
	p *Proxy

	typesOnce sync.Once
	types     *goTypes
	typesErr  error

	mu    sync.Mutex
	nodes map[int]*virtualNode
	next  int
	// descs caches type descriptors read from the target, by address.
	descs map[uint64]*typeDesc
}

func newValues(p *Proxy) *values {
	return &values{p: p, nodes: map[int]*virtualNode{}, descs: map[uint64]*typeDesc{}}
}

// reset forgets the proxy's references: the target is about to run.
func (v *values) reset() {
	v.mu.Lock()
	v.nodes = map[int]*virtualNode{}
	v.next = 0
	v.descs = map[uint64]*typeDesc{}
	v.mu.Unlock()
}

func (v *values) addNode(n *virtualNode) int {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.next++
	ref := virtualRefBase + v.next
	v.nodes[ref] = n
	return ref
}

func (v *values) node(ref int) *virtualNode {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.nodes[ref]
}

func (v *values) goTypes() (*goTypes, error) {
	v.typesOnce.Do(func() {
		v.p.mu.Lock()
		backend := v.p.backend
		v.p.mu.Unlock()
		if backend == nil || backend.ELF == "" {
			v.typesErr = errors.New("no ELF image")
			return
		}
		v.types, v.typesErr = loadGoTypes(backend.ELF)
	})
	return v.types, v.typesErr
}

// handleValueRequest serves variables and (non-REPL) evaluate requests,
// rendering GDB's results as Go; it reports whether m was one of them.
func (p *Proxy) handleValueRequest(m *Message) bool {
	switch m.Command {
	case "variables":
		go p.values.variables(m)
		return true
	case "evaluate":
		var args struct {
			Context    string `json:"context"`
			Expression string `json:"expression"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		if args.Context == "repl" {
			// The console's GDB commands go to GDB as they are; a Go
			// expression with builtins or indexing is translated first.
			if _, _, ok := replExpression(args.Expression); !ok {
				return false
			}
			go p.values.evaluateREPL(m)
			return true
		}
		go p.values.evaluate(m)
		return true
	}
	return false
}

// evaluateREPL runs a console command printing a Go expression that calls
// builtins or indexes.
func (v *values) evaluateREPL(m *Message) {
	var args map[string]any
	_ = json.Unmarshal(m.Arguments, &args)
	cmd, _ := args["expression"].(string)
	prefix, expr, _ := replExpression(cmd)
	out, err := v.translate(expr, args["frameId"])
	if err != nil {
		v.p.respond(m, false, err.Error(), nil)
		return
	}
	args["expression"] = prefix + out
	raw, _ := json.Marshal(args)
	r := v.p.call("evaluate", v.p.rewriteExpression(raw), 30*time.Second)
	if r == nil {
		v.p.respond(m, false, "GDB didn't answer", nil)
		return
	}
	if r.Success == nil || !*r.Success {
		v.p.respond(m, false, r.Message, nil)
		return
	}
	v.p.respond(m, true, "", r.Body)
}

func (v *values) variables(m *Message) {
	var args struct {
		Ref   int `json:"variablesReference"`
		Start int `json:"start"`
		Count int `json:"count"`
	}
	_ = json.Unmarshal(m.Arguments, &args)
	if args.Ref >= virtualRefBase {
		n := v.node(args.Ref)
		if n == nil {
			v.p.respond(m, false, "the value is gone: the program ran since", nil)
			return
		}
		vars, err := n.children(args.Start, args.Count)
		if err != nil {
			v.p.respond(m, false, err.Error(), nil)
			return
		}
		v.p.respond(m, true, "", map[string]any{"variables": vars})
		return
	}
	vars, err := v.gdbVariables(m.Arguments)
	if err != nil {
		v.p.respond(m, false, err.Error(), nil)
		return
	}
	v.renderAll(vars)
	v.p.respond(m, true, "", map[string]any{"variables": vars})
}

func (v *values) evaluate(m *Message) {
	var args map[string]any
	_ = json.Unmarshal(m.Arguments, &args)
	expr, _ := args["expression"].(string)
	out, err := v.translate(expr, args["frameId"])
	if err != nil {
		v.p.respond(m, false, err.Error(), nil)
		return
	}
	args["expression"] = out
	raw, _ := json.Marshal(args)
	r := v.p.call("evaluate", v.p.rewriteExpression(raw), 30*time.Second)
	if r == nil {
		v.p.respond(m, false, "GDB didn't answer", nil)
		return
	}
	if r.Success == nil || !*r.Success {
		v.p.respond(m, false, r.Message, nil)
		return
	}
	var body variable
	if json.Unmarshal(r.Body, &body) != nil {
		v.p.respond(m, false, "GDB's answer didn't parse", nil)
		return
	}
	if isBoolExpr(expr) {
		// C's 0 or 1.
		switch body["result"] {
		case "0":
			body["result"], body["type"] = "false", "bool"
		case "1":
			body["result"], body["type"] = "true", "bool"
		}
	}
	v.render(body, "result")
	v.p.respond(m, true, "", body)
}

// gdbVariables asks GDB for a reference's variables.
func (v *values) gdbVariables(args any) ([]variable, error) {
	raw, ok := args.(json.RawMessage)
	if !ok {
		raw, _ = json.Marshal(args)
	}
	r := v.p.call("variables", raw, 30*time.Second)
	if r == nil {
		return nil, errors.New("GDB didn't answer")
	}
	if r.Success == nil || !*r.Success {
		return nil, errors.New(r.Message)
	}
	var body struct {
		Variables []variable `json:"variables"`
	}
	if err := json.Unmarshal(r.Body, &body); err != nil {
		return nil, err
	}
	return body.Variables, nil
}

// gdbEvaluate has GDB evaluate a C expression; the result is a variable
// named name.
func (v *values) gdbEvaluate(name, expr string) (variable, error) {
	args, _ := json.Marshal(map[string]any{"expression": expr, "context": "watch"})
	r := v.p.call("evaluate", args, 30*time.Second)
	if r == nil {
		return nil, errors.New("GDB didn't answer")
	}
	if r.Success == nil || !*r.Success {
		return nil, errors.New(r.Message)
	}
	var body variable
	if err := json.Unmarshal(r.Body, &body); err != nil {
		return nil, err
	}
	out := variable{"name": name, "value": body["result"], "variablesReference": body["variablesReference"]}
	for _, k := range []string{"type", "indexedVariables", "namedVariables", "memoryReference"} {
		if x, ok := body[k]; ok {
			out[k] = x
		}
	}
	v.render(out, "value")
	return out, nil
}

// members returns the values of a struct variable's members, by name. A
// pointer's value is its address: GDB prints a uint8 pointer as the text it
// points at, and gives the address as its memory reference.
func (v *values) members(ref int) (map[string]string, error) {
	vars, err := v.gdbVariables(map[string]any{"variablesReference": ref})
	if err != nil {
		return nil, err
	}
	out := make(map[string]string, len(vars))
	for _, m := range vars {
		name, _ := m["name"].(string)
		value, _ := m["value"].(string)
		if mem, ok := m["memoryReference"].(string); ok && mem != "" {
			value = mem
		}
		out[name] = value
	}
	return out, nil
}

func (v *values) readMemory(addr uint64, n int) ([]byte, error) {
	if n <= 0 {
		return nil, nil
	}
	args, _ := json.Marshal(map[string]any{"memoryReference": fmt.Sprintf("0x%x", addr), "count": n})
	r := v.p.call("readMemory", args, 30*time.Second)
	if r == nil {
		return nil, errors.New("GDB didn't answer")
	}
	if r.Success == nil || !*r.Success {
		return nil, fmt.Errorf("reading 0x%x: %s", addr, r.Message)
	}
	var body struct {
		Data string `json:"data"`
	}
	if err := json.Unmarshal(r.Body, &body); err != nil {
		return nil, err
	}
	b, err := base64.StdEncoding.DecodeString(body.Data)
	if err != nil {
		return nil, err
	}
	if len(b) < n {
		return b, fmt.Errorf("0x%x is unreadable", addr+uint64(len(b)))
	}
	return b, nil
}

// renderAll renders variables in place, several at once.
func (v *values) renderAll(vars []variable) {
	sem := make(chan struct{}, maxConcurrentRenders)
	var wg sync.WaitGroup
	for _, m := range vars {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer func() { <-sem; wg.Done() }()
			v.render(m, "value")
		}()
	}
	wg.Wait()
}

// render rewrites a GDB variable (valueKey "value") or evaluate result
// ("result") as Go.
func (v *values) render(m variable, valueKey string) {
	ctype, _ := m["type"].(string)
	if ctype == "" {
		return
	}
	goType := cTypeToGo(ctype)
	m["type"] = goType
	types, err := v.goTypes()
	if err != nil {
		return
	}
	under := types.underlying(goType)
	ref := intValue(m["variablesReference"])
	value, _ := m[valueKey].(string)

	setValue := func(text string, children int, count int) {
		m[valueKey] = text
		m["variablesReference"] = children
		delete(m, "namedVariables")
		delete(m, "indexedVariables")
		if children != 0 && count > 0 {
			m["indexedVariables"] = count
		}
	}

	switch {
	case strings.HasPrefix(goType, "*") && strings.HasPrefix(value, "0x0") && parseAddr(value) == 0:
		// A nil pointer, which GDB names after whatever is at address 0.
		setValue("nil", 0, 0)
	case under == "int8" || under == "uint8":
		// GDB shows a byte as a number and a character: -3 '\375'.
		if i := strings.Index(value, " '"); i > 0 {
			m[valueKey] = value[:i]
		}
	case under == "string":
		if ref == 0 {
			return
		}
		f, err := v.members(ref)
		if err != nil {
			return
		}
		text, err := v.readString(parseAddr(f["array"]), parseInt(f["len"]))
		if err != nil {
			text = "<" + err.Error() + ">"
		}
		setValue(text, 0, 0)
	case strings.HasPrefix(under, "[]"):
		if ref == 0 {
			return
		}
		v.renderSlice(setValue, ref, under[2:], types)
	case strings.HasPrefix(under, "map["):
		if ref == 0 {
			return
		}
		v.renderMap(setValue, ref, under, types)
	case strings.HasPrefix(under, "chan ") || strings.HasPrefix(under, "<-chan ") || strings.HasPrefix(under, "chan<- "):
		if ref == 0 {
			return
		}
		v.renderChan(setValue, ref, types)
	case strings.HasPrefix(under, "interface {"):
		if ref == 0 {
			return
		}
		v.renderInterface(setValue, ref, types)
	}
}

func (v *values) readString(addr uint64, n int64) (string, error) {
	if n == 0 {
		return `""`, nil
	}
	if addr == 0 || n < 0 {
		return "", fmt.Errorf("bad string: array 0x%x, len %d", addr, n)
	}
	b, err := v.readMemory(addr, int(min(n, maxStringBytes)))
	if err != nil {
		return "", err
	}
	text := strconv.Quote(string(b))
	if n > maxStringBytes {
		text += fmt.Sprintf("... (len %d)", n)
	}
	return text, nil
}

func (v *values) renderSlice(setValue func(string, int, int), ref int, elem string, types *goTypes) {
	f, err := v.members(ref)
	if err != nil {
		return
	}
	addr, n, c := parseAddr(f["array"]), parseInt(f["len"]), parseInt(f["cap"])
	text := fmt.Sprintf("len: %d, cap: %d", n, c)
	if addr == 0 && n == 0 {
		text = "nil"
	}
	if types.underlying(elem) == "uint8" && n > 0 {
		if b, err := v.readMemory(addr, int(min(n, maxBytePreview))); err == nil {
			preview := strconv.Quote(string(b))
			if n > maxBytePreview {
				preview += "..."
			}
			text += ", " + preview
		}
	}
	if n <= 0 || addr == 0 {
		setValue(text, 0, 0)
		return
	}
	count := int(min(n, maxElements))
	var arrayRef int
	var once sync.Once
	var onceErr error
	children := v.addNode(&virtualNode{children: func(start, want int) ([]variable, error) {
		// GDB lists the elements of the slice's array, cast to their type.
		once.Do(func() {
			expr := fmt.Sprintf("*(%s)0x%x", cDecl(elem, fmt.Sprintf("(*)[%d]", count)), addr)
			args, _ := json.Marshal(map[string]any{"expression": expr, "context": "watch"})
			r := v.p.call("evaluate", args, 30*time.Second)
			switch {
			case r == nil:
				onceErr = errors.New("GDB didn't answer")
			case r.Success == nil || !*r.Success:
				onceErr = fmt.Errorf("the elements of %s: %s", "[]"+elem, r.Message)
			default:
				var body struct {
					Ref int `json:"variablesReference"`
				}
				_ = json.Unmarshal(r.Body, &body)
				arrayRef = body.Ref
			}
		})
		if onceErr != nil {
			return nil, onceErr
		}
		args := map[string]any{"variablesReference": arrayRef}
		if want > 0 {
			args["start"], args["count"] = start, want
		}
		vars, err := v.gdbVariables(args)
		if err != nil {
			return nil, err
		}
		for _, e := range vars {
			if name, ok := e["name"].(string); ok && !strings.HasPrefix(name, "[") {
				e["name"] = "[" + name + "]"
			}
		}
		v.renderAll(vars)
		return vars, nil
	}})
	setValue(text, children, count)
}

func (v *values) renderChan(setValue func(string, int, int), ref int, types *goTypes) {
	f, err := v.members(ref)
	if err != nil {
		return
	}
	state, capacity := parseAddr(f["state"]), parseInt(f["capacity"])
	if state == 0 {
		setValue("nil", 0, 0)
		return
	}
	layout, ok := types.layout("runtime._chanState")
	if !ok {
		return
	}
	b, err := v.readMemory(state, int(layout.size))
	if err != nil {
		setValue("<"+err.Error()+">", 0, 0)
		return
	}
	text := fmt.Sprintf("len: %d, cap: %d", types.int(b, layout.offset("count"), types.ptrSize), capacity)
	if off := layout.offset("closed"); off >= 0 && int(off) < len(b) && b[off] != 0 {
		text += ", closed"
	}
	setValue(text, 0, 0)
}

func (v *values) renderInterface(setValue func(string, int, int), ref int, types *goTypes) {
	f, err := v.members(ref)
	if err != nil {
		return
	}
	data, typ := parseAddr(f["value"]), parseAddr(f["valueT"])
	if typ == 0 {
		setValue("nil", 0, 0)
		return
	}
	d, err := v.typeDesc(typ, types)
	if err != nil {
		setValue("<"+err.Error()+">", 0, 0)
		return
	}
	name := v.typeName(d, types, 0)
	if summary, ok := v.basicValue(d, data, types); ok {
		setValue(fmt.Sprintf("%s(%s)", name, summary), 0, 0)
		return
	}
	expr := fmt.Sprintf("*(%s)0x%x", cDecl(name, "*"), data)
	text := name
	if d.kind == kindPointer || d.kind == kindUnsafePointer {
		expr = fmt.Sprintf("(%s)0x%x", cDecl(name, ""), data)
		text = fmt.Sprintf("%s(0x%x)", name, data)
		if data == 0 {
			setValue(name+"(nil)", 0, 0)
			return
		}
	}
	children := v.addNode(&virtualNode{children: func(start, count int) ([]variable, error) {
		child, err := v.gdbEvaluate(name, expr)
		if err != nil {
			return []variable{{"name": name, "value": "<" + err.Error() + ">", "variablesReference": 0}}, nil
		}
		return []variable{child}, nil
	}})
	setValue(text, children, 0)
}

func (v *values) renderMap(setValue func(string, int, int), ref int, mapType string, types *goTypes) {
	f, err := v.members(ref)
	if err != nil {
		return
	}
	state, keyT := parseAddr(f["state"]), parseAddr(f["keyType"])
	if state == 0 {
		setValue("nil", 0, 0)
		return
	}
	stateLayout, ok1 := types.layout("runtime.mapState")
	entryLayout, ok2 := types.layout("runtime.mapEntry")
	if !ok1 || !ok2 {
		return
	}
	b, err := v.readMemory(state, int(stateLayout.size))
	if err != nil {
		setValue("<"+err.Error()+">", 0, 0)
		return
	}
	size := types.int(b, stateLayout.offset("size"), types.ptrSize)
	keyType, valueType, ok := splitMapType(mapType)
	if size <= 0 || !ok {
		setValue(fmt.Sprintf("len: %d", size), 0, 0)
		return
	}
	bucketsOff := stateLayout.offset("data")
	buckets := types.uint(b, bucketsOff, types.ptrSize)
	nBuckets := types.int(b, bucketsOff+int64(types.ptrSize), types.ptrSize)

	type entry struct{ key, value uint64 }
	var entries []entry
	var once sync.Once
	var onceErr error
	collect := func() {
		raw, err := v.readMemory(buckets, int(nBuckets)*types.ptrSize)
		if err != nil {
			onceErr = err
			return
		}
		for i := int64(0); i < nBuckets && len(entries) < maxElements; i++ {
			for e := types.uint(raw, i*int64(types.ptrSize), types.ptrSize); e != 0 && len(entries) < maxElements; {
				eb, err := v.readMemory(e, int(entryLayout.size))
				if err != nil {
					onceErr = err
					return
				}
				if del := entryLayout.offset("deleted"); del < 0 || eb[del] == 0 {
					entries = append(entries, entry{
						key:   types.uint(eb, entryLayout.offset("key"), types.ptrSize),
						value: types.uint(eb, entryLayout.offset("value"), types.ptrSize),
					})
				}
				e = types.uint(eb, entryLayout.offset("next"), types.ptrSize)
			}
		}
	}
	keyDesc, _ := v.typeDesc(keyT, types)
	children := v.addNode(&virtualNode{children: func(start, count int) ([]variable, error) {
		once.Do(collect)
		if onceErr != nil {
			return nil, onceErr
		}
		end := len(entries)
		if count > 0 {
			end = min(start+count, end)
		}
		start = min(start, end)
		out := make([]variable, end-start)
		var wg sync.WaitGroup
		for i := start; i < end; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				e := entries[i]
				valueExpr := fmt.Sprintf("*(%s)0x%x", cDecl(valueType, "*"), e.value)
				name := fmt.Sprintf("[%d]", i)
				simpleKey := false
				if keyDesc != nil {
					if k, ok := v.basicValue(keyDesc, e.key, types); ok {
						name, simpleKey = k, true
					}
				}
				if simpleKey {
					child, err := v.gdbEvaluate(name, valueExpr)
					if err != nil {
						child = variable{"name": name, "value": "<" + err.Error() + ">", "variablesReference": 0}
					}
					out[i-start] = child
					return
				}
				// A key that isn't a number or string: the entry has the key
				// and the value as children.
				keyExpr := fmt.Sprintf("*(%s)0x%x", cDecl(keyType, "*"), e.key)
				ref := v.addNode(&virtualNode{children: func(int, int) ([]variable, error) {
					var kv []variable
					for _, x := range [][2]string{{"key", keyExpr}, {"value", valueExpr}} {
						child, err := v.gdbEvaluate(x[0], x[1])
						if err != nil {
							child = variable{"name": x[0], "value": "<" + err.Error() + ">", "variablesReference": 0}
						}
						kv = append(kv, child)
					}
					return kv, nil
				}})
				out[i-start] = variable{"name": name, "value": "{key, value}", "variablesReference": ref}
			}()
		}
		wg.Wait()
		return out, nil
	}})
	setValue(fmt.Sprintf("len: %d", size), children, int(min(size, maxElements)))
}

// --- type descriptors (runtime._type) ---

// The runtime's type kinds (runtime.kind, goir's GoTypeId).
const (
	kindBool = iota + 1
	kindInt
	kindInt8
	kindInt16
	kindInt32
	kindInt64
	kindUint
	kindUint8
	kindUint16
	kindUint32
	kindUint64
	kindUintptr
	kindFloat32
	kindFloat64
	kindComplex64
	kindComplex128
	kindArray
	kindChan
	kindFunc
	kindInterface
	kindMap
	kindPointer
	kindSlice
	kindString
	kindStruct
	kindUnsafePointer
)

var kindNames = map[uint8]string{
	kindBool: "bool", kindInt: "int", kindInt8: "int8", kindInt16: "int16", kindInt32: "int32",
	kindInt64: "int64", kindUint: "uint", kindUint8: "uint8", kindUint16: "uint16",
	kindUint32: "uint32", kindUint64: "uint64", kindUintptr: "uintptr", kindFloat32: "float32",
	kindFloat64: "float64", kindComplex64: "complex64", kindComplex128: "complex128",
	kindString: "string", kindUnsafePointer: "unsafe.Pointer",
}

// typeDesc is a runtime._type read from the target.
type typeDesc struct {
	size uint64
	data uint64
	name string
	kind uint8
}

func (v *values) typeDesc(addr uint64, types *goTypes) (*typeDesc, error) {
	v.mu.Lock()
	d := v.descs[addr]
	v.mu.Unlock()
	if d != nil {
		return d, nil
	}
	layout, ok := types.layout("runtime._type")
	if !ok {
		return nil, errors.New("no runtime._type in the debug info")
	}
	b, err := v.readMemory(addr, int(layout.size))
	if err != nil {
		return nil, err
	}
	ps := types.ptrSize
	d = &typeDesc{
		size: types.uint(b, layout.offset("size"), ps),
		data: types.uint(b, layout.offset("data"), ps),
		kind: b[layout.offset("kind")],
	}
	// The name is a pointer and a 16-bit length (nameData, nameLen), or in
	// older runtimes a string (name).
	var nameAddr uint64
	var nameLen int64
	if off := layout.offset("nameData"); off >= 0 {
		nameAddr = types.uint(b, off, ps)
		if lenOff := layout.offset("nameLen"); lenOff >= 0 {
			nameLen = int64(types.uint(b, lenOff, 2))
		}
	} else if off := layout.offset("name"); off >= 0 {
		nameAddr = types.uint(b, off, ps)
		nameLen = types.int(b, off+int64(ps), ps)
	}
	if nameLen > 0 && nameLen < 4096 {
		if nb, err := v.readMemory(nameAddr, int(nameLen)); err == nil {
			d.name = string(nb)
		}
	}
	v.mu.Lock()
	v.descs[addr] = d
	v.mu.Unlock()
	return d, nil
}

// typeName spells a descriptor's type in Go. Only named types carry a name;
// others are spelled from their kind and their elements' descriptors.
func (v *values) typeName(d *typeDesc, types *goTypes, depth int) string {
	if d.name != "" {
		return d.name
	}
	if name, ok := kindNames[d.kind]; ok {
		return name
	}
	if depth > 8 || d.data == 0 {
		return "?"
	}
	elem := func(addr uint64) string {
		e, err := v.typeDesc(addr, types)
		if err != nil {
			return "?"
		}
		return v.typeName(e, types, depth+1)
	}
	ps := types.ptrSize
	switch d.kind {
	case kindPointer:
		return "*" + elem(d.data)
	case kindSlice:
		return "[]" + elem(d.data)
	case kindArray:
		b, err := v.readMemory(d.data, 2*ps)
		if err != nil {
			return "[?]?"
		}
		return fmt.Sprintf("[%d]%s", types.uint(b, 0, ps), elem(types.uint(b, int64(ps), ps)))
	case kindMap:
		b, err := v.readMemory(d.data, 2*ps)
		if err != nil {
			return "map[?]?"
		}
		return fmt.Sprintf("map[%s]%s", elem(types.uint(b, 0, ps)), elem(types.uint(b, int64(ps), ps)))
	case kindChan:
		b, err := v.readMemory(d.data, ps+1)
		if err != nil {
			return "chan ?"
		}
		prefix := "chan "
		switch b[ps] {
		case 1:
			prefix = "chan<- "
		case 2:
			prefix = "<-chan "
		}
		return prefix + elem(types.uint(b, 0, ps))
	}
	return "?"
}

// basicValue formats a value of a number, bool or string type stored at
// addr; ok is false for other types.
func (v *values) basicValue(d *typeDesc, addr uint64, types *goTypes) (string, bool) {
	if d.kind == kindString {
		b, err := v.readMemory(addr, 2*types.ptrSize)
		if err != nil {
			return "<" + err.Error() + ">", true
		}
		text, err := v.readString(types.uint(b, 0, types.ptrSize), types.int(b, int64(types.ptrSize), types.ptrSize))
		if err != nil {
			return "<" + err.Error() + ">", true
		}
		return text, true
	}
	if d.kind < kindBool || d.kind > kindComplex128 || d.size == 0 || d.size > 16 {
		return "", false
	}
	b, err := v.readMemory(addr, int(d.size))
	if err != nil {
		return "<" + err.Error() + ">", true
	}
	return formatBasic(d.kind, b, types.order), true
}

func formatBasic(kind uint8, b []byte, order binary.ByteOrder) string {
	u := func() uint64 {
		var x uint64
		for i := len(b) - 1; i >= 0; i-- {
			if order == binary.LittleEndian {
				x = x<<8 | uint64(b[i])
			} else {
				x = x<<8 | uint64(b[len(b)-1-i])
			}
		}
		return x
	}
	signed := func() int64 {
		x := u()
		shift := 64 - 8*uint(len(b))
		return int64(x<<shift) >> shift
	}
	switch kind {
	case kindBool:
		return strconv.FormatBool(b[0] != 0)
	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		return strconv.FormatInt(signed(), 10)
	case kindFloat32:
		return strconv.FormatFloat(float64(math.Float32frombits(uint32(u()))), 'g', -1, 32)
	case kindFloat64:
		return strconv.FormatFloat(math.Float64frombits(u()), 'g', -1, 64)
	case kindComplex64:
		re := math.Float32frombits(order.Uint32(b[0:4]))
		im := math.Float32frombits(order.Uint32(b[4:8]))
		return strconv.FormatComplex(complex(float64(re), float64(im)), 'g', -1, 64)
	case kindComplex128:
		re := math.Float64frombits(order.Uint64(b[0:8]))
		im := math.Float64frombits(order.Uint64(b[8:16]))
		return strconv.FormatComplex(complex(re, im), 'g', -1, 128)
	}
	return strconv.FormatUint(u(), 10)
}

// --- type spelling ---

var cArraySuffix = regexp.MustCompile(`^(.*\S)\s+((?:\[\d+\])+)$`)
var cArrayDim = regexp.MustCompile(`\[(\d+)\]`)

// cTypeToGo respells a type GDB prints in C ("main.node *", "uint16 [3]")
// as Go ("*main.node", "[3]uint16"). Go names, which the compiler gives
// every named, string, slice, map, channel and interface type, pass through.
func cTypeToGo(c string) string {
	c = strings.TrimSpace(c)
	if strings.HasSuffix(c, "*") && !strings.HasSuffix(c, "(*)") {
		inner := strings.TrimSpace(strings.TrimSuffix(c, "*"))
		if inner == "void" {
			return "unsafe.Pointer"
		}
		if inner == "" || strings.HasSuffix(inner, ")") {
			return c
		}
		return "*" + cTypeToGo(inner)
	}
	if m := cArraySuffix.FindStringSubmatch(c); m != nil {
		var dims strings.Builder
		for _, d := range cArrayDim.FindAllString(m[2], -1) {
			dims.WriteString(d)
		}
		return dims.String() + cTypeToGo(m[1])
	}
	return c
}

var cIdent = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// cDecl declares inner (an abstract declarator such as "*" or "(*)[4]") with
// Go type t, as a C type GDB parses: a name that isn't a C identifier is
// quoted ('main.node', '[]uint8').
func cDecl(t, inner string) string {
	switch {
	case strings.HasPrefix(t, "*"):
		return cDecl(t[1:], "*"+inner)
	case strings.HasPrefix(t, "["):
		if end := strings.IndexByte(t, ']'); end > 1 {
			if _, err := strconv.Atoi(t[1:end]); err == nil {
				if strings.HasPrefix(inner, "*") {
					inner = "(" + inner + ")"
				}
				return cDecl(t[end+1:], inner+t[:end+1])
			}
		}
	case t == "unsafe.Pointer":
		return strings.TrimSpace("void *" + inner)
	}
	name := t
	if !cIdent.MatchString(t) {
		name = "'" + t + "'"
	}
	return strings.TrimSpace(name + " " + inner)
}

// splitMapType splits "map[K]V" into K and V.
func splitMapType(t string) (key, value string, ok bool) {
	if !strings.HasPrefix(t, "map[") {
		return "", "", false
	}
	depth := 0
	for i := len("map["); i < len(t); i++ {
		switch t[i] {
		case '[', '(', '{':
			depth++
		case ')', '}':
			depth--
		case ']':
			if depth == 0 {
				return t[len("map["):i], t[i+1:], true
			}
			depth--
		}
	}
	return "", "", false
}

// --- GDB's value text ---

var gdbAddr = regexp.MustCompile(`^(?:\([^)]*\)\s*)?0x([0-9a-fA-F]+)`)

// parseAddr reads the address GDB prints a pointer as: "0x60102c90",
// "0x13410 <type_11>", `(uint8 *) 0x601029d0 "bytes"`.
func parseAddr(s string) uint64 {
	m := gdbAddr.FindStringSubmatch(strings.TrimSpace(s))
	if m == nil {
		return 0
	}
	x, err := strconv.ParseUint(m[1], 16, 64)
	if err != nil {
		return 0
	}
	return x
}

func parseInt(s string) int64 {
	f := strings.Fields(s)
	if len(f) == 0 {
		return 0
	}
	x, _ := strconv.ParseInt(f[0], 0, 64)
	return x
}

func intValue(x any) int {
	switch n := x.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case json.Number:
		i, _ := n.Int64()
		return int(i)
	}
	return 0
}
