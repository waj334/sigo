package dap

import (
	"strings"
	"testing"
)

func TestDecodeCortexM(t *testing.T) {
	for _, c := range []struct {
		name                    string
		cfsr, hfsr, mmfar, bfar uint32
		kind, summary, address  string
		causes                  int
	}{
		{"precise bus fault, escalated", 1<<9 | cfsrBFARVALID, hfsrFORCED, 0, 0xf0000000,
			"busfault", "precise data bus error at 0xf0000000", "0xf0000000", 2},
		{"data access violation", 1<<1 | cfsrMMARVALID, 0, 0x20, 0,
			"memmanage", "data access violation at 0x20", "0x20", 1},
		{"bus fault without a valid address", 1 << 9, 0, 0, 0xdead,
			"busfault", "precise data bus error", "", 1},
		{"thumb bit", 1 << 17, hfsrFORCED, 0, 0,
			"usagefault", "invalid state: a branch to an address without the Thumb bit (a bad function pointer?)", "", 2},
		{"divide by zero and unaligned", 1<<24 | 1<<25, 0, 0, 0,
			"usagefault", "unaligned access", "", 2},
		{"vector table", 0, hfsrVECTTBL, 0, 0, "hardfault", "vector table read fault", "", 1},
		{"ARMv6-M", 0, 0, 0, 0, "hardfault", "hard fault with no cause recorded (ARMv6-M has no fault status registers)", "", 0},
	} {
		var f Fault
		decodeCortexM(&f, c.cfsr, c.hfsr, c.mmfar, c.bfar)
		if f.Kind != c.kind || f.Summary != c.summary || f.Address != c.address || len(f.Causes) != c.causes {
			t.Errorf("%s: %+v", c.name, f)
		}
	}
}

func TestDecodeRISCV(t *testing.T) {
	tval := uint64(0x4)
	var f Fault
	decodeRISCV(&f, 7, &tval)
	if f.Summary != "store access fault at 0x4" || f.Address != "0x4" || f.Kind != "store_access_fault" {
		t.Errorf("store fault: %+v", f)
	}
	f = Fault{}
	insn := uint64(0xffff)
	decodeRISCV(&f, 2, &insn)
	if f.Summary != "illegal instruction (instruction bits 0xffff)" || f.Address != "" {
		t.Errorf("illegal instruction: %+v", f)
	}
	f = Fault{}
	decodeRISCV(&f, 5, nil)
	if f.Summary != "load access fault" {
		t.Errorf("without mtval: %+v", f)
	}
	f = Fault{}
	decodeRISCV(&f, 1<<31|7, nil)
	if !strings.Contains(f.Summary, "interrupt 7") {
		t.Errorf("interrupt: %+v", f)
	}
}

func TestDecodeXtensa(t *testing.T) {
	var f Fault
	decodeXtensa(&f, 29, 0)
	if f.Summary != "store to a prohibited region (a nil or wild pointer?) at 0x0" || f.Address != "0x0" || f.Kind != "store_to_a_prohibited_region" {
		t.Errorf("store prohibited: %+v", f)
	}
	f = Fault{}
	decodeXtensa(&f, 6, 0x1234)
	if f.Summary != "integer divide by zero" || f.Address != "" {
		t.Errorf("divide by zero: %+v", f)
	}
	f = Fault{}
	decodeXtensa(&f, 34, 0)
	if f.Summary != "coprocessor 2 disabled" || f.Kind != "coprocessor_2_disabled" {
		t.Errorf("coprocessor: %+v", f)
	}
}

func TestNumberText(t *testing.T) {
	for in, want := range map[string]string{
		"536870912": "536870912", "0x20000000": "0x20000000", "-268435456": "-268435456", "(exceptionFrame *) 0x20001fe0": "0x20001fe0",
	} {
		m := numberText.FindStringSubmatch(in)
		if m == nil || m[1] != want {
			t.Errorf("%q: %v", in, m)
		}
	}
	for in, want := range map[string]uint64{"-268435456": 0xf0000000, "-1": 0xffffffff, "0x10": 16, "7": 7} {
		if got, err := parseNumber(in); err != nil || got != want {
			t.Errorf("parseNumber(%s) = %#x, %v; want %#x", in, got, err, want)
		}
	}
}

func TestPanicText(t *testing.T) {
	for in, want := range map[string]string{
		`string("too many widgets")`:  "too many widgets",
		`string("say \"hi\"")`:        `say "hi"`,
		`int(42)`:                     "int(42)",
		`*errors.errorString(0x2000)`: "*errors.errorString(0x2000)",
	} {
		if got := panicText(in); got != want {
			t.Errorf("panicText(%s) = %q, want %q", in, got, want)
		}
	}
}
