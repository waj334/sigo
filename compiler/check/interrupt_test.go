package check

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"
	"testing"
)

func checkSource(t *testing.T, src string) error {
	t.Helper()
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "test.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}
	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	conf := types.Config{}
	pkg, err := conf.Check("test", fset, []*ast.File{file}, info)
	if err != nil {
		t.Fatalf("typecheck failed: %v", err)
	}
	return CheckAST(fset, pkg, file, info)
}

func TestInterruptSelectAllowed(t *testing.T) {
	src := `package test

var ch1 chan int
var ch2 chan int

//sigo:interrupt TIM2_IRQHandler
func onTimer() {
	select {
	case ch1 <- 1:
	default:
	}

	select {
	case ch1 <- 2:
	case v := <-ch2:
		_ = v
	case v, ok := <-ch1:
		_, _ = v, ok
	case <-ch2:
	default:
	}

	select {
	default:
	}
}

//go:interrupt EXTI0_IRQHandler
func onGPIO() {
	select {
	case ch1 <- 42:
	default:
	}
}

// Normal non-interrupt functions can still block on channels freely.
func normalFunc() {
	ch1 <- 1
	_ = <-ch2
	for v := range ch1 {
		_ = v
	}
	select {
	case ch1 <- 1:
	case <-ch2:
	}
}
`
	if err := checkSource(t, src); err != nil {
		t.Fatalf("expected valid ISR select code to pass, got error: %v", err)
	}
}

func TestInterruptChannelErrors(t *testing.T) {
	cases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{
			name: "bare_send_sigo_interrupt",
			src: `package test
var ch chan int
//sigo:interrupt TIM2_IRQHandler
func isr() {
	ch <- 1
}
`,
			wantSub: "channel send in interrupt handler must be inside a select statement with a default case",
		},
		{
			name: "bare_send_old_style",
			src: `package test
var ch chan int
//sigo:interrupt isr TIM2_IRQHandler
func isr() {
	ch <- 1
}
`,
			wantSub: "channel send in interrupt handler must be inside a select statement with a default case",
		},
		{
			name: "bare_recv_go_interrupt",
			src: `package test
var ch chan int
//go:interrupt TIM2_IRQHandler
func isr() {
	_ = <-ch
}
`,
			wantSub: "channel receive in interrupt handler must be inside a select statement with a default case",
		},
		{
			name: "range_over_chan",
			src: `package test
var ch chan int
//sigo:interrupt TIM2_IRQHandler
func isr() {
	for v := range ch {
		_ = v
	}
}
`,
			wantSub: "cannot range over channel in interrupt handler",
		},
		{
			name: "select_without_default",
			src: `package test
var ch1, ch2 chan int
//sigo:interrupt TIM2_IRQHandler
func isr() {
	select {
	case ch1 <- 1:
	case <-ch2:
	}
}
`,
			wantSub: "select statement in interrupt handler must have a default case",
		},
		{
			name: "empty_select",
			src: `package test
//sigo:interrupt TIM2_IRQHandler
func isr() {
	select {}
}
`,
			wantSub: "select statement in interrupt handler must have a default case",
		},
		{
			name: "nested_recv_in_select_send_value",
			src: `package test
var ch1, ch2 chan int
//sigo:interrupt TIM2_IRQHandler
func isr() {
	select {
	case ch1 <- <-ch2:
	default:
	}
}
`,
			wantSub: "channel receive in interrupt handler must be inside a select statement with a default case",
		},
		{
			name: "bare_send_inside_select_case_body",
			src: `package test
var ch1, ch2 chan int
//sigo:interrupt TIM2_IRQHandler
func isr() {
	select {
	case <-ch1:
		ch2 <- 1
	default:
	}
}
`,
			wantSub: "channel send in interrupt handler must be inside a select statement with a default case",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := checkSource(t, tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got: %v", tc.wantSub, err)
			}
		})
	}
}
