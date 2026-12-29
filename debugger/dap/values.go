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
	// exprs holds, by GDB variables reference, how to name the value whose
	// members the reference lists.
	exprs map[int]exprInfo
}

// exprInfo is how to name the value a GDB variables reference lists the
// members of: a scope, or a C expression evaluated in frame. With it each
// member gets an evaluateName, and the client and the proxy can find any
// variable's address.
type exprInfo struct {
	scope bool
	expr  string
	ctype string
	frame any
}

func newValues(p *Proxy) *values {
	return &values{p: p, nodes: map[int]*virtualNode{}, descs: map[uint64]*typeDesc{}, exprs: map[int]exprInfo{}}
}

// reset forgets the proxy's references: the target is about to run.
func (v *values) reset() {
	v.mu.Lock()
	v.nodes = map[int]*virtualNode{}
	v.next = 0
	v.descs = map[uint64]*typeDesc{}
	v.exprs = map[int]exprInfo{}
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

func (v *values) setExpr(ref int, info exprInfo) {
	if ref <= 0 || ref >= virtualRefBase {
		return
	}
	v.mu.Lock()
	v.exprs[ref] = info
	v.mu.Unlock()
}

func (v *values) exprOf(ref int) (exprInfo, bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	info, ok := v.exprs[ref]
	return info, ok
}

// annotate names GDB's variables, listed under parent, with evaluateName
// and remembers how to name their members in turn. It returns the frame
// they are evaluated in. Call it before render, which rewrites types as Go.
func (v *values) annotate(parent int, vars []variable) any {
	info, ok := v.exprOf(parent)
	if !ok {
		return nil
	}
	for _, m := range vars {
		name, _ := m["name"].(string)
		expr := childExpr(info, name)
		if expr == "" {
			continue
		}
		m["evaluateName"] = expr
		ctype, _ := m["type"].(string)
		v.setExpr(intValue(m["variablesReference"]), exprInfo{expr: expr, ctype: ctype, frame: info.frame})
	}
	return info.frame
}

// childExpr is a C expression for the member called name of the value
// info names, or "" when there is none (a shadowed local, say).
func childExpr(info exprInfo, name string) string {
	switch {
	case name == "":
		return ""
	case info.scope:
		if cIdent.MatchString(name) {
			return name
		}
		if strings.ContainsAny(name, " '#") {
			return ""
		}
		// A global: pkg.name.
		return "'" + name + "'"
	case info.expr == "":
		return ""
	case strings.HasPrefix(cTypeToGo(info.ctype), "*") && name == "value":
		// GDB lists what a pointer points at as its one member, value.
		return "*(" + info.expr + ")"
	case isIndex(name):
		return "(" + info.expr + ")[" + strings.Trim(name, "[]") + "]"
	case cIdent.MatchString(name):
		return "(" + info.expr + ")." + name
	}
	return ""
}

func isIndex(name string) bool {
	name = strings.TrimSuffix(strings.TrimPrefix(name, "["), "]")
	_, err := strconv.Atoi(name)
	return err == nil
}

// scopes passes a scopes request to GDB, noting each scope but the
// registers so its variables get evaluateNames.
func (v *values) scopes(m *Message) {
	var args struct {
		Frame any `json:"frameId"`
	}
	_ = json.Unmarshal(m.Arguments, &args)
	r := v.p.call("scopes", m.Arguments, 30*time.Second)
	if r == nil {
		v.p.respond(m, false, "GDB didn't answer", nil)
		return
	}
	if r.Success == nil || !*r.Success {
		v.p.respond(m, false, r.Message, nil)
		return
	}
	var body struct {
		Scopes []variable `json:"scopes"`
	}
	if json.Unmarshal(r.Body, &body) == nil {
		for _, sc := range body.Scopes {
			name, _ := sc["name"].(string)
			hint, _ := sc["presentationHint"].(string)
			if hint == "registers" || name == "Registers" {
				continue
			}
			v.setExpr(intValue(sc["variablesReference"]), exprInfo{scope: true, frame: args.Frame})
		}
	}
	v.p.respond(m, true, "", r.Body)
}

// addressOf has GDB evaluate the address of a C expression in frame.
func (v *values) addressOf(expr string, frame any) (uint64, error) {
	args := map[string]any{"expression": "(void *)&(" + expr + ")", "context": "watch"}
	if frame != nil {
		args["frameId"] = frame
	}
	raw, _ := json.Marshal(args)
	r := v.p.call("evaluate", raw, 30*time.Second)
	if r == nil {
		return 0, errors.New("GDB didn't answer")
	}
	if r.Success == nil || !*r.Success {
		return 0, errors.New(r.Message)
	}
	var body struct {
		Result string `json:"result"`
	}
	_ = json.Unmarshal(r.Body, &body)
	addr := parseAddr(body.Result)
	if addr == 0 {
		return 0, fmt.Errorf("no address: %s", body.Result)
	}
	return addr, nil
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
	case "scopes":
		go p.values.scopes(m)
		return true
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
	v.renderAll(vars, v.annotate(args.Ref, vars))
	v.p.respond(m, true, "", map[string]any{"variables": vars})
}

func (v *values) evaluate(m *Message) {
	var args map[string]any
	_ = json.Unmarshal(m.Arguments, &args)
	body, err := v.evaluateArgs(args)
	if err != nil {
		v.p.respond(m, false, err.Error(), nil)
		return
	}
	v.p.respond(m, true, "", body)
}

// evaluateRendered evaluates a Go expression in a frame and returns its
// value as the IDE shows it.
func (v *values) evaluateRendered(expr string, frameID int) (string, error) {
	body, err := v.evaluateArgs(map[string]any{"expression": expr, "frameId": frameID, "context": "watch"})
	if err != nil {
		return "", err
	}
	s, _ := body["result"].(string)
	return s, nil
}

// evaluateArgs serves an evaluate request's arguments: the expression in
// Go, translated for GDB, and its result rendered as Go.
func (v *values) evaluateArgs(args map[string]any) (variable, error) {
	expr, _ := args["expression"].(string)
	out, err := v.translate(expr, args["frameId"])
	if err != nil {
		return nil, err
	}
	args["expression"] = out
	raw, _ := json.Marshal(args)
	r := v.p.call("evaluate", v.p.rewriteExpression(raw), 30*time.Second)
	if r == nil {
		return nil, errors.New("GDB didn't answer")
	}
	if r.Success == nil || !*r.Success {
		return nil, errors.New(r.Message)
	}
	var body variable
	if json.Unmarshal(r.Body, &body) != nil {
		return nil, errors.New("GDB's answer didn't parse")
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
	body["evaluateName"] = out
	ctype, _ := body["type"].(string)
	v.setExpr(intValue(body["variablesReference"]), exprInfo{expr: out, ctype: ctype, frame: args["frameId"]})
	v.render(body, "result", args["frameId"])
	return body, nil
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
	v.render(out, "value", nil)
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
func (v *values) renderAll(vars []variable, frame any) {
	sem := make(chan struct{}, maxConcurrentRenders)
	var wg sync.WaitGroup
	for _, m := range vars {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer func() { <-sem; wg.Done() }()
			v.render(m, "value", frame)
		}()
	}
	wg.Wait()
}

// render rewrites a GDB variable (valueKey "value") or evaluate result
// ("result") as Go; its evaluateName, if any, is evaluated in frame.
func (v *values) render(m variable, valueKey string, frame any) {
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
		addr, n := parseAddr(f["array"]), parseInt(f["len"])
		text, err := v.readString(addr, n)
		if err != nil {
			text = "<" + err.Error() + ">"
		}
		// Expanded: its length and its bytes.
		setValue(text, v.addNode(&virtualNode{children: func(int, int) ([]variable, error) {
			return []variable{
				intMember("len", n),
				v.dataMember(addr, n, "uint8", types),
			}, nil
		}}), 0)
	case strings.HasPrefix(under, "[]"):
		if ref == 0 {
			return
		}
		v.renderSlice(setValue, ref, under[2:], types)
	case strings.HasPrefix(under, "[") && ref == 0:
		// GDB takes an array of bytes for a string and lists no elements:
		// the proxy reads them, at the address of the variable's name.
		end := strings.IndexByte(under, ']')
		n, err := strconv.Atoi(under[1:max(end, 1)])
		elem := under[end+1:]
		if eu := types.underlying(elem); err != nil || n <= 0 || (eu != "uint8" && eu != "int8") {
			return
		}
		expr, _ := m["evaluateName"].(string)
		if expr == "" {
			return
		}
		addr, err := v.addressOf(expr, frame)
		if err != nil {
			return
		}
		count := min(n, maxElements)
		text := value
		if b, err := v.readMemory(addr, min(n, maxBytePreview)); err == nil {
			text = strconv.Quote(string(b))
			if n > maxBytePreview {
				text += "..."
			}
		}
		setValue(text, v.addNode(&virtualNode{children: func(start, want int) ([]variable, error) {
			return v.byteElements(addr, count, start, want, elem, types.underlying(elem) == "int8")
		}}), count)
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
		v.renderInterface(setValue, ref, under, types)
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
	if addr == 0 && n == 0 {
		setValue(text, 0, 0)
		return
	}
	// Expanded: its length, capacity and array, which expands into the
	// elements.
	setValue(text, v.addNode(&virtualNode{children: func(int, int) ([]variable, error) {
		return []variable{
			intMember("len", n),
			intMember("cap", c),
			v.dataMember(addr, n, elem, types),
		}, nil
	}}), 0)
}

func intMember(name string, n int64) variable {
	return variable{"name": name, "value": strconv.FormatInt(n, 10), "type": "int", "variablesReference": 0}
}

// dataMember is a slice's or string's array: n elements of type elem at
// addr. Its evaluateName names the array itself, so its address is addr.
func (v *values) dataMember(addr uint64, n int64, elem string, types *goTypes) variable {
	m := variable{
		"name":               "data",
		"value":              fmt.Sprintf("0x%x", addr),
		"type":               "*" + elem,
		"variablesReference": 0,
	}
	if addr == 0 {
		m["value"] = "nil"
		return m
	}
	count := int(min(n, maxElements))
	array := fmt.Sprintf("*(%s)0x%x", cDecl(elem, fmt.Sprintf("(*)[%d]", max(count, 1))), addr)
	m["evaluateName"] = array
	m["memoryReference"] = fmt.Sprintf("0x%x", addr)
	if count <= 0 {
		return m
	}
	if under := types.underlying(elem); under == "uint8" || under == "int8" {
		m["variablesReference"] = v.addNode(&virtualNode{children: func(start, want int) ([]variable, error) {
			return v.byteElements(addr, count, start, want, elem, under == "int8")
		}})
		m["indexedVariables"] = count
		return m
	}
	var arrayRef int
	var once sync.Once
	var onceErr error
	m["variablesReference"] = v.addNode(&virtualNode{children: func(start, want int) ([]variable, error) {
		// GDB lists the elements of the slice's array, cast to their type.
		once.Do(func() {
			args, _ := json.Marshal(map[string]any{"expression": array, "context": "watch"})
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
				v.setExpr(arrayRef, exprInfo{expr: array})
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
		v.renderAll(vars, v.annotate(arrayRef, vars))
		return vars, nil
	}})
	m["indexedVariables"] = count
	return m
}

// byteElements lists elements start to start+want of a byte array of
// count elements at addr, read from the target. GDB's DAP can't: it takes
// an array of bytes for a string and gives it no children.
func (v *values) byteElements(addr uint64, count, start, want int, elem string, signed bool) ([]variable, error) {
	start = max(0, min(start, count))
	if want <= 0 || start+want > count {
		want = count - start
	}
	b, err := v.readMemory(addr+uint64(start), want)
	if err != nil {
		return nil, err
	}
	vars := make([]variable, len(b))
	for i, x := range b {
		value := strconv.Itoa(int(x))
		if signed {
			value = strconv.Itoa(int(int8(x)))
		}
		vars[i] = variable{
			"name":               fmt.Sprintf("[%d]", start+i),
			"value":              value,
			"type":               elem,
			"variablesReference": 0,
			"memoryReference":    fmt.Sprintf("0x%x", addr+uint64(start+i)),
			"evaluateName":       fmt.Sprintf("*(%s)0x%x", cDecl(elem, "*"), addr+uint64(start+i)),
		}
	}
	return vars, nil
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
	qcount := types.uint(b, layout.offset("qcount"), 4)
	text := fmt.Sprintf("len: %d, cap: %d", qcount, capacity)
	if off := layout.offset("closed"); off >= 0 && int(off) < len(b) && b[off] != 0 {
		text += ", closed"
	}
	setValue(text, 0, 0)
}

func (v *values) renderInterface(setValue func(string, int, int), ref int, under string, types *goTypes) {
	f, err := v.members(ref)
	if err != nil {
		return
	}
	data, typ := parseAddr(f["value"]), parseAddr(f["valueT"])
	if typ == 0 {
		setValue("nil", 0, 0)
		return
	}
	// Non-empty interfaces store *_itab {inter, typ, fun...} in slot 1; read tab.typ.
	if strings.TrimSpace(under) != "interface {}" {
		ps := types.ptrSize
		if tb, err := v.readMemory(typ+uint64(ps), ps); err == nil {
			typ = types.uint(tb, 0, ps)
		}
	}
	d, err := v.typeDesc(typ, types)
	if err != nil {
		setValue("<"+err.Error()+">", 0, 0)
		return
	}
	name := v.typeName(d, types, 0)
	if strings.Contains(name, "?") {
		setValue(fmt.Sprintf("<invalid type 0x%x>", typ), 0, 0)
		return
	}
	if d.flags&typeFlagDirectIface != 0 && d.kind != kindPointer && d.kind != kindUnsafePointer {
		if summary, ok := v.directBasicValue(d, data, types); ok {
			setValue(fmt.Sprintf("%s(%s)", name, summary), 0, 0)
			return
		}
	}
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
	hdrLayout, ok2 := types.layout("runtime.mapBucketHdr")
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
	buckets := types.uint(b, stateLayout.offset("buckets"), types.ptrSize)
	nBuckets := types.uint(b, stateLayout.offset("numBuckets"), 4)
	bucketSize := types.uint(b, stateLayout.offset("bucketSize"), types.ptrSize)
	keyOff := types.uint(b, stateLayout.offset("keyOff"), types.ptrSize)
	valOff := types.uint(b, stateLayout.offset("valOff"), types.ptrSize)
	keyStride := types.uint(b, stateLayout.offset("keyStride"), types.ptrSize)
	valStride := types.uint(b, stateLayout.offset("valStride"), types.ptrSize)
	tophashOff := hdrLayout.offset("tophash")
	overflowOff := hdrLayout.offset("overflow")

	const mapBucketSlots = 8
	const mapTopMin = 2

	type entry struct{ key, value uint64 }
	var entries []entry
	var once sync.Once
	var onceErr error
	collect := func() {
		if buckets == 0 || nBuckets == 0 || bucketSize < uint64(hdrLayout.size) {
			return
		}
		for i := uint64(0); i < nBuckets && len(entries) < maxElements; i++ {
			for bkt := buckets + i*bucketSize; bkt != 0 && len(entries) < maxElements; {
				hb, err := v.readMemory(bkt, int(hdrLayout.size))
				if err != nil {
					onceErr = err
					return
				}
				for s := uint64(0); s < mapBucketSlots && len(entries) < maxElements; s++ {
					if int(tophashOff+int64(s)) < len(hb) && hb[tophashOff+int64(s)] >= mapTopMin {
						entries = append(entries, entry{
							key:   bkt + keyOff + s*keyStride,
							value: bkt + valOff + s*valStride,
						})
					}
				}
				bkt = types.uint(hb, overflowOff, types.ptrSize)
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

const typeFlagDirectIface uint8 = 1 << 0

// typeDesc is a runtime._type read from the target.
type typeDesc struct {
	size  uint64
	data  uint64
	name  string
	kind  uint8
	flags uint8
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
	// A descriptor is aligned and in the image: anything else is the
	// garbage of a variable not yet set.
	if addr%uint64(types.ptrSize) != 0 || !types.inImage(addr, uint64(layout.size)) {
		return nil, fmt.Errorf("invalid type 0x%x", addr)
	}
	b, err := v.readMemory(addr, int(layout.size))
	if err != nil {
		return nil, err
	}
	ps := types.ptrSize
	var flags uint8
	if off := layout.offset("flags"); off >= 0 && int(off) < len(b) {
		flags = b[off]
	}
	d = &typeDesc{
		size:  types.uint(b, layout.offset("size"), ps),
		data:  types.uint(b, layout.offset("data"), ps),
		kind:  b[layout.offset("kind")],
		flags: flags,
	}
	if d.kind < kindBool || d.kind > kindUnsafePointer {
		return nil, fmt.Errorf("invalid type 0x%x", addr)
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

// directBasicValue formats a direct-in-word scalar stored directly in data.
func (v *values) directBasicValue(d *typeDesc, data uint64, types *goTypes) (string, bool) {
	if d.kind < kindBool || d.kind > kindFloat64 || d.size == 0 || d.size > uint64(types.ptrSize) {
		return "", false
	}
	var raw [8]byte
	if types.ptrSize == 4 {
		types.order.PutUint32(raw[:4], uint32(data))
	} else {
		types.order.PutUint64(raw[:], data)
	}
	var b []byte
	if types.order == binary.BigEndian {
		b = raw[types.ptrSize-int(d.size) : types.ptrSize]
	} else {
		b = raw[:d.size]
	}
	return formatBasic(d.kind, b, types.order), true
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
	if m := cArrayPointer.FindStringSubmatch(c); m != nil {
		// A pointer to an array: uint8 (*)[4].
		return "*" + cTypeToGo(m[1]+" "+m[2])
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

var cArrayPointer = regexp.MustCompile(`^(.*\S)\s*\(\*\)((?:\[\d+\])+)$`)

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
