package mcpserver

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestWritesGated(t *testing.T) {
	f := stoppedFake(t)
	for name, args := range map[string]map[string]any{
		"peripherals_write":  {"peripheral": "GPIOA", "register": "MODER", "value": "0x1"},
		"debug_set_variable": {"expression": "n", "value": "3"},
		"debug_memory_write": {"address": "0x20000000", "hex": "00"},
	} {
		if e := call(t, f.session, name, args, nil); !strings.Contains(e, "--allow-writes") {
			t.Errorf("%s without --allow-writes: %q", name, e)
		}
	}
	for _, c := range f.calls() {
		if c.DAP == "sigo/writeRegister" || c.DAP == "setExpression" || c.DAP == "writeMemory" {
			t.Errorf("%s sent without --allow-writes", c.DAP)
		}
	}
}

func writableFake(t *testing.T) *fakeEnv {
	t.Helper()
	f := newFakeWith(t, "", func(o *Options) { o.AllowFlash, o.AllowWrites = true, true })
	if e := call(t, f.session, "debug_start", map[string]any{"stop_on_entry": true}, nil); e != "" {
		t.Fatal(e)
	}
	return f
}

func (f *fakeEnv) lastWrite() map[string]any {
	reqs := f.dapRequests("sigo/writeRegister")
	if len(reqs) == 0 {
		return nil
	}
	var m map[string]any
	_ = json.Unmarshal(reqs[len(reqs)-1], &m)
	return m
}

func TestPeripheralsWrite(t *testing.T) {
	f := writableFake(t)
	cs := f.session
	// SR reads 0x11: EN=1, OVR=1 (write one to clear), CLR=0 (write zero
	// to clear). Setting PRESC must clear neither flag.
	var out peripheralsWriteOut
	if e := call(t, cs, "peripherals_write", map[string]any{"peripheral": "gpioa", "register": "sr", "fields": map[string]any{"PRESC": 5}}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Written != "0x0000010b" || f.lastWrite()["value"] != float64(0x10b) {
		t.Errorf("wrote %s (%v): want 0x0000010b", out.Written, f.lastWrite())
	}
	if out.Register == nil || out.Register.Value != "0x00000011" || len(out.Register.Fields) != 4 {
		t.Errorf("read back %+v", out.Register)
	}
	out = peripheralsWriteOut{}
	if e := call(t, cs, "peripherals_write", map[string]any{"peripheral": "GPIOA", "register": "BSRR", "value": "0x10001"}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Written != "0x00010001" || out.Register != nil {
		t.Errorf("write-only register %+v", out)
	}
	for _, c := range []struct {
		args map[string]any
		want string
	}{
		{map[string]any{"peripheral": "GPIOA", "register": "IDR", "value": "1"}, "read-only"},
		{map[string]any{"peripheral": "GPIOA", "register": "MODER", "fields": map[string]any{"MODE0": 4}}, "2 bits"},
		{map[string]any{"peripheral": "GPIOA", "register": "MODER", "fields": map[string]any{"MODE9": 1}}, "no field"},
		{map[string]any{"peripheral": "GPIOA", "register": "MODER"}, "fields or value"},
		{map[string]any{"peripheral": "GPIOA", "register": "MODER", "value": "zz"}, "value"},
		{map[string]any{"peripheral": "UART9", "register": "DR", "value": "1"}, "no peripheral"},
	} {
		if e := call(t, cs, "peripherals_write", c.args, nil); !strings.Contains(e, c.want) {
			t.Errorf("%v: %q, want %q", c.args, e, c.want)
		}
	}
}

func TestSetVariable(t *testing.T) {
	f := writableFake(t)
	var out debugSetVariableOut
	if e := call(t, f.session, "debug_set_variable", map[string]any{"expression": "n", "value": "42"}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Value != "42" || out.Expression != "n" || out.Type != "int" {
		t.Errorf("set %+v", out)
	}
	if e := call(t, f.session, "debug_set_variable", map[string]any{"expression": "c", "value": "1"}, nil); !strings.Contains(e, "cannot assign") {
		t.Errorf("assigning a constant: %q", e)
	}
}

func TestMemoryWrite(t *testing.T) {
	f := writableFake(t)
	var out debugMemoryWriteOut
	if e := call(t, f.session, "debug_memory_write", map[string]any{"symbol": "app.table", "offset": 4, "hex": "de ad be ef"}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Address != "0x20000104" || out.Length != 4 || out.Region != "RAM" {
		t.Errorf("wrote %+v", out)
	}
	for _, c := range []struct {
		args map[string]any
		want string
	}{
		{map[string]any{"address": "0x08000000", "hex": "00"}, "only RAM is writable"},
		{map[string]any{"address": "0x20001fff", "hex": "0000"}, "only RAM"},
		{map[string]any{"symbol": "app.counter", "hex": "000000000000000000"}, "past it"},
		{map[string]any{"address": "0x20000000", "hex": "xyz"}, "hex"},
		{map[string]any{"address": "0x20000000", "hex": ""}, "bytes"},
		{map[string]any{"hex": "00"}, "address or symbol"},
	} {
		if e := call(t, f.session, "debug_memory_write", c.args, nil); !strings.Contains(e, c.want) {
			t.Errorf("%v: %q, want %q", c.args, e, c.want)
		}
	}
	if n := len(f.dapRequests("writeMemory")); n != 1 {
		t.Errorf("%d writeMemory requests, want 1", n)
	}
}
