package builder

import (
	"os"
	"path/filepath"
	"testing"
)

// peripheralsTD is a self-contained platform.td with the classes of the
// chip repository's base.td that LoadPeripherals reads.
const peripheralsTD = `
class AccessMode<string Value> { string value = Value; }
def ReadOnly : AccessMode<"R">;
def WriteOnly : AccessMode<"W">;
def ReadWrite : AccessMode<"RW">;
def WriteOneToClear : AccessMode<"W1C">;

class Enum<string Name, int Val, string Description = ""> {
  string name = Name; string description = Description; int value = Val;
}
class Field<string Name, int Offset, int Width, AccessMode Access, string Description = "", list<Enum> Enums = []> {
  string name = Name; string description = Description;
  int offset = Offset; int width = Width; AccessMode access = Access; list<Enum> enums = Enums; int count = 1;
}
class Register<string Name, int Offset, int Width, list<Field> Fields = [], string Description = ""> {
  string name = Name; string description = Description;
  int offset = Offset; int width = Width; list<Field> fields = Fields; int count = 1;
}
class Object<string Name, string Description = ""> { string name = Name; string description = Description; }
class PeripheralSubgroup<string Name, int Offset, int Count, Object SubgroupType, int Stride = 0> : Object<Name> {
  int offset = Offset; int count = Count; int stride = Stride; Object type = SubgroupType;
}
class PeripheralType<string Name, string Description = ""> : Object<Name, Description> {
  list<Register> registers = []; list<PeripheralSubgroup> subgroups = [];
  int count = 1; int size = 0; string arrayLabel = "";
}
class PeripheralInstance<string Name, int Base, PeripheralType Type, string Description = ""> {
  string name = Name; string description = Description; int base = Base; PeripheralType type = Type;
}
class Architecture { string name = "test"; list<string> tags = []; }
def Arch : Architecture;
class Variant<string Name> { string name = Name; Architecture arch = Arch; }
class Series<string Name> { string name = Name; Architecture arch = Arch; list<Variant> variants = []; }

def CHANNEL : PeripheralType<"CHANNEL"> {
  let registers = [
    Register<"CFG", 0x0, 32, [Field<"EN", 0, 1, ReadWrite>]>,
    Register<"STAT", 0x4, 32, [Field<"BUSY", 0, 1, ReadOnly>]>,
  ];
}
def TIMER : PeripheralType<"TIMER", "A timer"> {
  let registers = [
    Register<"CTRL", 0x0, 32, [
      Field<"MODE", 4, 2, ReadWrite, "Mode", [Enum<"ONESHOT", 0>, Enum<"PERIODIC", 1, "Repeats">]>,
      Field<"START", 0, 1, WriteOnly>,
    ]>,
    Register<"FLAG", 0x4, 16, [Field<"DONE", 0, 1, WriteOneToClear>]>,
    Register<"LOAD", 0x8, 32>,
  ];
  let subgroups = [
    // Two channels 0x10 apart, then one without a stride: laid out by size.
    PeripheralSubgroup<"CH", 0x20, 2, CHANNEL, 0x10>,
    PeripheralSubgroup<"AUX", 0x40, 2, CHANNEL>,
  ];
}
def BANKED : PeripheralType<"BANKED"> {
  let count = 2;
  let size = 0x100;
  let arrayLabel = "Bank";
  let registers = [Register<"KEY", 0x4, 32, [Field<"KEY", 0, 32, WriteOnly>]>];
}
def TIMER0 : PeripheralInstance<"TIMER0", 0x40001000, TIMER>;
def FLASH : PeripheralInstance<"FLASH", 0x40000000, BANKED>;
def V1 : Variant<"chip1">;
def S : Series<"Test"> { let variants = [V1]; }
`

func TestLoadPeripherals(t *testing.T) {
	td := filepath.Join(t.TempDir(), "platform.td")
	if err := os.WriteFile(td, []byte(peripheralsTD), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadPeripherals(td, nil, "chip2"); err == nil {
		t.Error("loaded peripherals for a CPU the series doesn't define")
	}
	m, err := LoadPeripherals(td, nil, "CHIP1")
	if err != nil {
		t.Fatal(err)
	}
	if m.CPU != "chip1" || m.Series != "Test" || len(m.Peripherals) != 2 {
		t.Fatalf("got %s/%s with %d peripherals", m.Series, m.CPU, len(m.Peripherals))
	}
	// Ordered by base address.
	flash, timer := m.Peripherals[0], m.Peripherals[1]
	if flash.Name != "FLASH" || timer.Name != "TIMER0" || timer.Description != "A timer" || timer.Type != "TIMER" {
		t.Fatalf("got peripherals %+v and %+v", flash.Name, timer)
	}

	addrs := func(p Peripheral) map[string]uint64 {
		out := map[string]uint64{}
		for _, r := range p.Registers {
			out[r.Name] = r.Address
		}
		return out
	}
	for name, want := range map[string]uint64{
		"Bank[0].KEY": 0x40000004,
		"Bank[1].KEY": 0x40000104,
	} {
		if got, ok := addrs(flash)[name]; !ok || got != want {
			t.Errorf("FLASH %s at %#x (found %v), want %#x", name, got, ok, want)
		}
	}
	got := addrs(timer)
	for name, want := range map[string]uint64{
		"CTRL":        0x40001000,
		"FLAG":        0x40001004,
		"LOAD":        0x40001008,
		"CH[0].CFG":   0x40001020,
		"CH[1].STAT":  0x40001034,
		"AUX[0].CFG":  0x40001040,
		"AUX[1].STAT": 0x4000104c,
	} {
		if a, ok := got[name]; !ok || a != want {
			t.Errorf("TIMER0 %s at %#x (found %v), want %#x", name, a, ok, want)
		}
	}
	if len(timer.Registers) != 11 {
		t.Errorf("TIMER0 has %d registers, want 11", len(timer.Registers))
	}

	byName := map[string]Register{}
	for _, r := range timer.Registers {
		byName[r.Name] = r
	}
	ctrl := byName["CTRL"]
	if ctrl.Access != "RW" || ctrl.Size != 32 || len(ctrl.Fields) != 2 {
		t.Fatalf("CTRL: %+v", ctrl)
	}
	// Fields are ordered by bit offset.
	if f := ctrl.Fields[1]; f.Name != "MODE" || f.Offset != 4 || f.Width != 2 || f.Access != "RW" ||
		len(f.Enums) != 2 || f.Enums[1].Name != "PERIODIC" || f.Enums[1].Value != 1 || f.Enums[1].Description != "Repeats" {
		t.Errorf("MODE: %+v", f)
	}
	if r := byName["FLAG"]; r.Access != "W" || r.Size != 16 {
		t.Errorf("FLAG: access %s, size %d; want W, 16", r.Access, r.Size)
	}
	if r := byName["CH[0].STAT"]; r.Access != "R" {
		t.Errorf("CH[0].STAT access %s, want R", r.Access)
	}
	if r := byName["LOAD"]; r.Access != "RW" || len(r.Fields) != 0 {
		t.Errorf("LOAD (no fields): %+v", r)
	}
}

func TestRegisterAccess(t *testing.T) {
	for _, tc := range []struct {
		access []string
		want   string
	}{
		{nil, "RW"},
		{[]string{"R"}, "R"},
		{[]string{"R", "RC"}, "R"},
		{[]string{"W", "W1C"}, "W"},
		{[]string{"R", "W"}, "RW"},
		{[]string{"RW1C"}, "RW"},
	} {
		var fields []Field
		for _, a := range tc.access {
			fields = append(fields, Field{Access: a})
		}
		if got := registerAccess(fields); got != tc.want {
			t.Errorf("registerAccess(%v) = %s, want %s", tc.access, got, tc.want)
		}
	}
}

// TestLoadPeripheralsChip loads a real chip from the chip repository next to
// sigo, when it's there.
func TestLoadPeripheralsChip(t *testing.T) {
	chip := os.Getenv("SIGO_CHIP_DIR")
	if chip == "" {
		chip = filepath.Join("..", "..", "chip")
	}
	td := filepath.Join(chip, "arm", "cortexm", "platform", "st", "stm32h7x7", "cm7", "def", "platform.td")
	if _, err := os.Stat(td); err != nil {
		t.Skipf("chip repository not found at %s", chip)
	}
	m, err := LoadPeripherals(td, []string{chip, filepath.Dir(td)}, "stm32h747xi-cm7")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]map[string]uint64{
		"GPIOA": {"MODER": 0x58020000},
		"Flash": {"Bank[0].ACR": 0x52002000, "Bank[1].ACR": 0x52002100},
		"SCB":   {"VTOR": 0xe000ed08},
	}
	core := map[string]bool{}
	for _, p := range m.Peripherals {
		if p.Core {
			core[p.Name] = true
		}
		for _, r := range p.Registers {
			if a, ok := want[p.Name][r.Name]; ok {
				if r.Address != a {
					t.Errorf("%s.%s at %#x, want %#x", p.Name, r.Name, r.Address, a)
				}
				delete(want[p.Name], r.Name)
			}
		}
	}
	for p, regs := range want {
		for r := range regs {
			t.Errorf("%s.%s not found", p, r)
		}
	}
	// The Cortex-M7's core blocks, not the Armv8-M ones.
	if !core["SCB"] || !core["NVIC"] || !core["FPU"] || !core["CMO"] || core["SAU"] || core["PMU"] {
		t.Errorf("core peripherals: %v", core)
	}
}
