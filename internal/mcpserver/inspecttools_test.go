package mcpserver

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// stoppedFake starts a fake session stopped at entry.
func stoppedFake(t *testing.T) *fakeEnv {
	t.Helper()
	f := newFake(t, "", true)
	if e := call(t, f.session, "debug_start", map[string]any{"stop_on_entry": true}, nil); e != "" {
		t.Fatal(e)
	}
	return f
}

func TestEvaluateTree(t *testing.T) {
	f := stoppedFake(t)
	var out debugEvaluateOut
	if e := call(t, f.session, "debug_evaluate", map[string]any{"expression": "p"}, &out); e != "" {
		t.Fatal(e)
	}
	v := out.Value
	if v.Value != "main.point{...}" || len(v.Children) != 3 || v.Ref != "" {
		t.Fatalf("p = %+v", v)
	}
	next := v.Children[2]
	// depth 2: next's children are listed, its own next has a ref.
	if len(next.Children) != 2 || next.Children[0].Value != "3" || next.Children[1].Ref == "" || next.Children[1].Children != nil {
		t.Fatalf("p.next = %+v", next)
	}

	// The ref lists the deeper children.
	var vars VariablesResult
	if e := call(t, f.session, "debug_variables", map[string]any{"ref": next.Children[1].Ref}, &vars); e != "" {
		t.Fatal(e)
	}
	if len(vars.Variables) != 0 {
		t.Errorf("p.next.next children %+v", vars)
	}

	// Elements past max_children: counted, and a ref to page through.
	if e := call(t, f.session, "debug_evaluate", map[string]any{"expression": "nums", "max_children": 5}, &out); e != "" {
		t.Fatal(e)
	}
	if len(out.Value.Children) != 5 || out.Value.More != 25 || out.Value.Ref == "" || out.Value.Children[4].Value != "16" {
		t.Errorf("nums = %+v", out.Value)
	}

	// depth 0: the value only, with a ref.
	out = debugEvaluateOut{}
	if e := call(t, f.session, "debug_evaluate", map[string]any{"expression": "p", "depth": 0}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Value.Children != nil || out.Value.Ref == "" {
		t.Errorf("p at depth 0 = %+v", out.Value)
	}
	stale := out.Value.Ref

	if e := call(t, f.session, "debug_evaluate", map[string]any{"expression": "nosuch"}, nil); !strings.Contains(e, `No symbol "nosuch"`) {
		t.Errorf("unknown name: %q", e)
	}

	// After the target runs, old refs are refused.
	call(t, f.session, "debug_step", nil, nil)
	if e := call(t, f.session, "debug_variables", map[string]any{"ref": stale}, nil); !strings.Contains(e, "stale") {
		t.Errorf("stale ref: %q", e)
	}
	if e := call(t, f.session, "debug_variables", map[string]any{"ref": "junk"}, nil); !strings.Contains(e, "not a ref") {
		t.Errorf("bad ref: %q", e)
	}
}

func TestVariablesScopes(t *testing.T) {
	f := stoppedFake(t)
	var vars VariablesResult
	if e := call(t, f.session, "debug_variables", nil, &vars); e != "" {
		t.Fatal(e)
	}
	if vars.Scope != "Locals" || !slices.Equal(vars.Scopes, []string{"Locals", "Registers"}) || len(vars.Variables) != 2 || vars.Variables[1].Ref == "" {
		t.Errorf("locals %+v", vars)
	}
	if e := call(t, f.session, "debug_variables", map[string]any{"depth": 1}, &vars); e != "" {
		t.Fatal(e)
	}
	if len(vars.Variables[1].Children) != 3 {
		t.Errorf("locals at depth 1 %+v", vars.Variables)
	}
	if e := call(t, f.session, "debug_variables", map[string]any{"scope": "registers"}, &vars); e != "" || vars.Scope != "Registers" {
		t.Errorf("registers %+v %s", vars, e)
	}
	if fieldText("PARTNO", 4, 12, 0xc27, "") != "PARTNO[15:4]=0xc27" || fieldText("EN", 3, 1, 1, "On") != "EN[3]=1 (On)" {
		t.Error(fieldText("PARTNO", 4, 12, 0xc27, ""), fieldText("EN", 3, 1, 1, "On"))
	}
	if e := call(t, f.session, "debug_variables", map[string]any{"scope": "globals"}, nil); !strings.Contains(e, "Locals, Registers") {
		t.Errorf("missing scope: %q", e)
	}
}

func TestGoroutinesAndHeap(t *testing.T) {
	f := stoppedFake(t)
	var g debugGoroutinesOut
	if e := call(t, f.session, "debug_goroutines", map[string]any{"frames": 2}, &g); e != "" {
		t.Fatal(e)
	}
	if len(g.Goroutines) != 2 || g.Goroutines[0].StackPeak == nil || *g.Goroutines[0].StackPeak != 512 || len(g.Goroutines[1].Stack) != 2 {
		t.Errorf("goroutines %+v", g)
	}
	if e := call(t, f.session, "debug_goroutines", map[string]any{"max": 1}, &g); e != "" || g.More != 1 || len(g.Goroutines) != 1 {
		t.Errorf("goroutines max 1: %+v %s", g, e)
	}
	var h map[string]any
	if e := call(t, f.session, "heap_stats", nil, &h); e != "" || h["freeBlocks"] != float64(2) {
		t.Errorf("heap %v %s", h, e)
	}
}

func TestPeripheralsRead(t *testing.T) {
	f := stoppedFake(t)
	var out peripheralsReadOut
	if e := call(t, f.session, "peripherals_read", nil, &out); e != "" {
		t.Fatal(e)
	}
	if len(out.Peripherals) != 2 || out.Peripherals[0].Description != "General-purpose I/O" || out.Peripherals[0].Type != "GPIO" || !out.Peripherals[1].Core {
		t.Errorf("list %+v", out.Peripherals)
	}
	if e := call(t, f.session, "peripherals_read", map[string]any{"filter": "gpio"}, &out); e != "" || len(out.Peripherals) != 1 {
		t.Errorf("filtered %+v %s", out.Peripherals, e)
	}

	out = peripheralsReadOut{}
	if e := call(t, f.session, "peripherals_read", map[string]any{"peripheral": "gpioa"}, &out); e != "" {
		t.Fatal(e)
	}
	if len(out.Registers) != 2 || out.Registers[0].Name != "MODER" || out.Registers[0].Value != "0x00000001" {
		t.Fatalf("registers %+v", out.Registers)
	}
	if fl := out.Registers[0].Fields; !slices.Equal(fl, []string{"MODE0[1:0]=1 (Output)", "MODE1[3:2]=0"}) {
		t.Errorf("MODER fields %+v", fl)
	}
	if !slices.Equal(out.Skipped, []string{"ISR (reading clears it)", "BSRR (write-only)"}) {
		t.Errorf("skipped %v", out.Skipped)
	}
	for _, r := range f.dapRequests("sigo/readRegisters") {
		if strings.Contains(string(r), "1073741832") {
			t.Error("ISR was read without being named")
		}
	}
	// Named, a read-to-clear register is read.
	out = peripheralsReadOut{}
	if e := call(t, f.session, "peripherals_read", map[string]any{"peripheral": "GPIOA", "registers": []string{"moder"}}, &out); e != "" || len(out.Registers) != 1 || out.Registers[0].Name != "MODER" {
		t.Errorf("MODER by name: %+v %s", out.Registers, e)
	}
	out = peripheralsReadOut{}
	if e := call(t, f.session, "peripherals_read", map[string]any{"peripheral": "GPIOA", "registers": []string{"isr"}}, &out); e != "" || len(out.Registers) != 1 || out.Registers[0].Name != "ISR" {
		t.Errorf("ISR by name: %+v %s", out.Registers, e)
	}
	if e := call(t, f.session, "peripherals_read", map[string]any{"peripheral": "GPIOZ"}, nil); !strings.Contains(e, "no peripheral") {
		t.Errorf("missing peripheral: %q", e)
	}
	if e := call(t, f.session, "peripherals_read", map[string]any{"peripheral": "GPIOA", "registers": []string{"NOPE"}}, nil); !strings.Contains(e, "no register") {
		t.Errorf("missing register: %q", e)
	}
}

func TestDebugMemory(t *testing.T) {
	f := stoppedFake(t)
	var out debugMemoryOut
	if e := call(t, f.session, "debug_memory", map[string]any{"symbol": "main.counter"}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Symbol != "example.com/app.counter" || out.Length != 8 || len(out.Rows) != 1 ||
		out.Rows[0] != "0x20000010: 01 42 43 44 45 46 47 48                          |.BCDEFGH|" {
		t.Errorf("counter %+v", out)
	}
	if e := call(t, f.session, "debug_memory", map[string]any{"address": "0x20000000", "length": 20, "format": "words"}, &out); e != "" {
		t.Fatal(e)
	}
	if len(out.Rows) != 2 || out.Rows[0] != "0x20000000: 0x44434201 0x48474645 0x4c4b4a49 0x504f4e4d" || out.Rows[1] != "0x20000010: 0x54535251" {
		t.Errorf("words %q", out.Rows)
	}
	if e := call(t, f.session, "debug_memory", map[string]any{"symbol": "table"}, nil); !strings.Contains(e, "ambiguous") {
		t.Errorf("ambiguous symbol: %q", e)
	}
	if e := call(t, f.session, "debug_memory", map[string]any{"symbol": "nope"}, nil); !strings.Contains(e, "no symbol") {
		t.Errorf("missing symbol: %q", e)
	}
	if e := call(t, f.session, "debug_memory", map[string]any{"address": "0x10", "symbol": "x"}, nil); !strings.Contains(e, "address or symbol") {
		t.Errorf("both: %q", e)
	}
}

func TestDebugFaultTool(t *testing.T) {
	f := stoppedFake(t)
	var out debugFaultOut
	if e := call(t, f.session, "debug_fault", nil, &out); e != "" {
		t.Fatal(e)
	}
	if out.Fault == nil || out.Fault.Kind != "busfault" || out.Fault.Location.Line != 11 || out.Fault.Registers["CFSR"] == "" {
		t.Errorf("fault %+v", out.Fault)
	}
	raw, _ := json.Marshal(out)
	out = debugFaultOut{}
	if e := call(t, f.session, "debug_fault", map[string]any{"registers": false}, &out); e != "" || out.Fault.Registers != nil {
		t.Errorf("without registers %s (%s)", e, raw)
	}
}

func TestInspectNeedsStopped(t *testing.T) {
	f := newFake(t, "", true)
	if e := call(t, f.session, "debug_evaluate", map[string]any{"expression": "n"}, nil); !strings.Contains(e, "no debug session") {
		t.Errorf("without a session: %q", e)
	}
	call(t, f.session, "debug_start", nil, nil) // running
	for _, tool := range []string{"debug_variables", "debug_goroutines", "heap_stats", "debug_fault"} {
		if e := call(t, f.session, tool, nil, nil); !strings.Contains(e, "running") {
			t.Errorf("%s while running: %q", tool, e)
		}
	}
}
