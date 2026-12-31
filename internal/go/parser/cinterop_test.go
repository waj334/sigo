package parser_test

import (
	"fmt"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/format"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
)

var allGoKeywords = []string{
	"break", "case", "chan", "const", "continue",
	"default", "defer", "else", "fallthrough", "for",
	"func", "go", "goto", "if", "import",
	"interface", "map", "package", "range", "return",
	"select", "struct", "switch", "type", "var",
}

func TestCInteropKeywordSelectorsAndTypesAndLitKeys(t *testing.T) {
	if len(allGoKeywords) != 25 {
		t.Fatalf("expected 25 Go keywords, got %d", len(allGoKeywords))
	}

	for _, kw := range allGoKeywords {
		t.Run(kw, func(t *testing.T) {
			src := fmt.Sprintf(`package p

import "c/demo"

var (
	v1 demo.%s
	v2 *demo.%s
	v3 []demo.%s
)

type wrapped struct {
	demo.%s
}

func use(a demo.%s) demo.%s {
	_ = demo.%s(a)
	_ = a.%s
	x := demo.pkt{%s: 1}
	_ = x.%s
	return a
}
`, kw, kw, kw, kw, kw, kw, kw, kw, kw, kw)

			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, "test.go", src, parser.ParseComments)
			if err != nil {
				t.Fatalf("ParseFile failed for keyword %q: %v", kw, err)
			}

			// Verify formatting round-trip via internal/go/format preserves
			// all keyword accessors cleanly.
			formatted, err := format.Source([]byte(src))
			if err != nil {
				t.Fatalf("format.Source failed for keyword %q: %v", kw, err)
			}
			if _, err := parser.ParseFile(token.NewFileSet(), "fmt.go", formatted, parser.ParseComments); err != nil {
				t.Fatalf("re-parse after format.Source failed for keyword %q: %v\n%s", kw, err, formatted)
			}
			if !strings.Contains(string(formatted), "demo."+kw) {
				t.Fatalf("formatted output missing demo.%s:\n%s", kw, formatted)
			}
			if !strings.Contains(string(formatted), kw+": 1") {
				t.Fatalf("formatted output missing %s: 1:\n%s", kw, formatted)
			}
			_ = f
		})
	}
}

func TestCInteropCompositeLitKeywordExpressionsUnaffected(t *testing.T) {
	// Keywords that can legally begin a value expression in Go composite
	// literals (func, struct, interface, map) must keep parsing as expressions
	// when not followed by ':'.
	src := `package p

var (
	a = []func(){func() {}}
	b = []struct{ x int }{struct{ x int }{x: 1}}
	c = []interface{}{interface{}(nil)}
	d = []map[int]int{map[int]int{1: 2}}
)

func typeSwitch(v any) int {
	switch v.(type) {
	case int:
		return 1
	default:
		return 0
	}
}
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "expr.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile failed: %v", err)
	}

	// Ensure v.(type) still produced a TypeAssertExpr with nil Type.
	var foundTypeAssert bool
	ast.Inspect(f, func(n ast.Node) bool {
		if ta, ok := n.(*ast.TypeAssertExpr); ok && ta.Type == nil {
			foundTypeAssert = true
		}
		return true
	})
	if !foundTypeAssert {
		t.Fatal("expected TypeAssertExpr{Type: nil} for v.(type)")
	}
}

func TestCInteropNewlineAfterDotStillErrors(t *testing.T) {
	// Incomplete code with a keyword on the next line after '.' must still
	// produce a syntax error rather than swallowing the next statement keyword.
	src := `package p

func f(x int) int {
	x.
	return 1
}
`
	_, err := parser.ParseFile(token.NewFileSet(), "bad.go", src, 0)
	if err == nil {
		t.Fatal("expected parse error for newline between '.' and 'return', got nil")
	}
}
