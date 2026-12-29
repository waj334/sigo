package dap

import (
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Go's builtin functions in expressions.
//
// GDB evaluates expressions in C, which has no len or cap. Before an
// expression goes to GDB, the proxy rewrites the builtins that only read a
// value as the C GDB understands, from the type of their argument (which it
// asks GDB for):
//
//   - len of a string or slice is its len member, of a map its state's size
//     and of a channel its state's count (0 when nil), of an array or a
//     pointer to one its length;
//   - cap of a slice is its cap member, of a channel its capacity;
//   - real and imag are GDB's $_creal and $_cimag;
//   - min and max compare their arguments.
//
// It also indexes slices and strings, which are structs to GDB: s[i] reads
// element i of s's array.
//
// The builtins that allocate, change memory or the program's flow (append,
// make, new, copy, delete, clear, close, panic, ...) are refused: the
// debugger doesn't run code on the target.

// builtinNames are Go's builtin functions.
var builtinNames = map[string]bool{
	"append": true, "cap": true, "clear": true, "close": true, "complex": true,
	"copy": true, "delete": true, "imag": true, "len": true, "make": true,
	"max": true, "min": true, "new": true, "panic": true, "print": true,
	"println": true, "real": true, "recover": true,
}

// isBuiltinCall reports whether n calls a builtin.
func isBuiltinCall(n ast.Node) bool {
	if c, ok := n.(*ast.CallExpr); ok {
		if id, ok := c.Fun.(*ast.Ident); ok && builtinNames[id.Name] {
			return true
		}
	}
	return false
}

// needsTranslation reports whether expr is a Go expression calling a
// builtin or indexing (what may be a slice or string).
func needsTranslation(expr string) bool {
	if !strings.ContainsAny(expr, "([") {
		return false
	}
	e, err := parser.ParseExpr(expr)
	if err != nil {
		return false
	}
	found := false
	ast.Inspect(e, func(n ast.Node) bool {
		if _, ok := n.(*ast.IndexExpr); ok || isBuiltinCall(n) {
			found = true
		}
		return !found
	})
	return found
}

var cPtrToArray = regexp.MustCompile(`\(\*\)\s*\[(\d+)\]`)

// translateBuiltins rewrites the builtin calls in the Go expression expr as
// C. typeOf returns the Go type (as the proxy spells it, see cTypeToGo) of a
// C expression, and underlying the type behind a named one. An expression
// that doesn't parse as Go, or calls no builtin, is returned as it is.
func translateBuiltins(expr string, typeOf func(string) (string, error), underlying func(string) string) (string, error) {
	e, err := parser.ParseExpr(expr)
	if err != nil {
		return expr, nil
	}
	// The outermost builtin calls and index expressions; their operands are
	// translated first, by recursion.
	var nodes []ast.Expr
	ast.Inspect(e, func(n ast.Node) bool {
		if _, ok := n.(*ast.IndexExpr); ok || isBuiltinCall(n) {
			nodes = append(nodes, n.(ast.Expr))
			return false
		}
		return true
	})
	if len(nodes) == 0 {
		return expr, nil
	}
	// ParseExpr positions count from 1.
	text := func(n ast.Node) string { return expr[n.Pos()-1 : n.End()-1] }
	sub := func(n ast.Node) (string, error) { return translateBuiltins(text(n), typeOf, underlying) }
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].Pos() > nodes[j].Pos() })
	out := expr
	for _, n := range nodes {
		var repl string
		switch n := n.(type) {
		case *ast.IndexExpr:
			x, err := sub(n.X)
			if err != nil {
				return "", err
			}
			index, err := sub(n.Index)
			if err != nil {
				return "", err
			}
			repl = x + "[" + index + "]"
			t, err := typeOf(x)
			if err != nil {
				return "", err
			}
			if u := underlying(t); u == "string" || strings.HasPrefix(u, "[]") {
				repl = "(" + x + ").array[" + index + "]"
			}
		case *ast.CallExpr:
			args := make([]string, len(n.Args))
			for i, a := range n.Args {
				t, err := sub(a)
				if err != nil {
					return "", err
				}
				args[i] = t
			}
			var err error
			repl, err = translateBuiltin(n.Fun.(*ast.Ident).Name, n, args, typeOf, underlying)
			if err != nil {
				return "", err
			}
		}
		out = out[:n.Pos()-1] + repl + out[n.End()-1:]
	}
	return out, nil
}

func translateBuiltin(name string, c *ast.CallExpr, args []string, typeOf func(string) (string, error), underlying func(string) string) (string, error) {
	one := func() error {
		if len(args) != 1 || c.Ellipsis.IsValid() {
			return fmt.Errorf("%s takes one argument", name)
		}
		return nil
	}
	switch name {
	case "len", "cap":
		if err := one(); err != nil {
			return "", err
		}
		if lit, ok := c.Args[0].(*ast.BasicLit); ok && lit.Kind == token.STRING && name == "len" {
			s, err := strconv.Unquote(lit.Value)
			if err != nil {
				return "", err
			}
			return strconv.Itoa(len(s)), nil
		}
		a := "(" + args[0] + ")"
		t, err := typeOf(args[0])
		if err != nil {
			return "", err
		}
		if m := cPtrToArray.FindStringSubmatch(t); m != nil {
			return m[1], nil
		}
		u := underlying(t)
		if strings.HasPrefix(u, "*") {
			u = underlying(u[1:])
			if !strings.HasPrefix(u, "[") || strings.HasPrefix(u, "[]") {
				return "", fmt.Errorf("invalid argument: %s (%s) for %s", args[0], t, name)
			}
		}
		switch {
		case strings.HasPrefix(u, "[]"):
			return a + "." + name, nil
		case strings.HasPrefix(u, "["):
			if end := strings.IndexByte(u, ']'); end > 1 {
				return u[1:end], nil
			}
		case u == "string" && name == "len":
			return a + ".len", nil
		case strings.HasPrefix(u, "map[") && name == "len":
			return fmt.Sprintf("(%s.state == 0 ? 0 : %s.state->size)", a, a), nil
		case strings.HasPrefix(u, "chan ") || strings.HasPrefix(u, "<-chan ") || strings.HasPrefix(u, "chan<- "):
			if name == "cap" {
				return a + ".capacity", nil
			}
			return fmt.Sprintf("(%s.state == 0 ? 0 : %s.state->qcount)", a, a), nil
		}
		return "", fmt.Errorf("invalid argument: %s (%s) for %s", args[0], t, name)
	case "real", "imag":
		if err := one(); err != nil {
			return "", err
		}
		fn := "$_creal"
		if name == "imag" {
			fn = "$_cimag"
		}
		return fn + "(" + args[0] + ")", nil
	case "min", "max":
		if len(args) == 0 {
			return "", fmt.Errorf("%s needs an argument", name)
		}
		op := "<"
		if name == "max" {
			op = ">"
		}
		acc := "(" + args[0] + ")"
		for _, a := range args[1:] {
			b := "(" + a + ")"
			acc = fmt.Sprintf("(%s %s %s ? %s : %s)", acc, op, b, acc, b)
		}
		return acc, nil
	}
	return "", fmt.Errorf("%s can't be evaluated: the debugger doesn't run code on the target", name)
}

// translate rewrites the builtin calls and indexing in the Go expression
// expr, asking GDB for its operands' types in frame (nil: the current one).
func (v *values) translate(expr string, frame any) (string, error) {
	if !needsTranslation(expr) {
		return expr, nil
	}
	typeOf := func(e string) (string, error) {
		req := map[string]any{"expression": MainName(e, v.p.mainPrefix(), true), "context": "watch"}
		if frame != nil {
			req["frameId"] = frame
		}
		b, _ := json.Marshal(req)
		r := v.p.call("evaluate", b, 30*time.Second)
		if r == nil {
			return "", errors.New("GDB didn't answer")
		}
		if r.Success == nil || !*r.Success {
			return "", errors.New(r.Message)
		}
		var body struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(r.Body, &body)
		if body.Type == "" {
			return "", fmt.Errorf("the type of %s is unknown", e)
		}
		return cTypeToGo(body.Type), nil
	}
	underlying := func(t string) string { return t }
	if types, err := v.goTypes(); err == nil {
		underlying = types.underlying
	}
	return translateBuiltins(expr, typeOf, underlying)
}

// isBoolExpr reports whether the Go expression expr is a comparison or
// logical operation, which C (and so GDB) evaluates to 0 or 1.
func isBoolExpr(expr string) bool {
	e, err := parser.ParseExpr(expr)
	if err != nil {
		return false
	}
	for {
		p, ok := e.(*ast.ParenExpr)
		if !ok {
			break
		}
		e = p.X
	}
	switch e := e.(type) {
	case *ast.BinaryExpr:
		switch e.Op {
		case token.EQL, token.NEQ, token.LSS, token.LEQ, token.GTR, token.GEQ, token.LAND, token.LOR:
			return true
		}
	case *ast.UnaryExpr:
		return e.Op == token.NOT
	}
	return false
}

var replPrint = regexp.MustCompile(`^\s*((?:p|print|output|call)(?:/\w+)?\s+)(.*)$`)

// replExpression splits a console command into a print command and the Go
// expression it prints, when the expression calls builtins or indexes: a
// bare expression is printed. ok is false for other commands, which go to
// GDB as they are.
func replExpression(cmd string) (prefix, expr string, ok bool) {
	if m := replPrint.FindStringSubmatch(cmd); m != nil {
		if needsTranslation(m[2]) {
			return m[1], m[2], true
		}
		return "", "", false
	}
	if needsTranslation(cmd) {
		return "print ", strings.TrimSpace(cmd), true
	}
	return "", "", false
}
