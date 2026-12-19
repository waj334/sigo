package builder

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// PeripheralMap is a chip's memory-mapped peripherals, from its platform.td:
// what a debugger needs to show their registers.
type PeripheralMap struct {
	CPU         string       `json:"cpu"`
	Series      string       `json:"series"`
	Peripherals []Peripheral `json:"peripherals"`
}

// Peripheral is one peripheral instance.
type Peripheral struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	// Type is the peripheral type's name, shared by instances of one design.
	Type string `json:"type"`
	Base uint64 `json:"base"`
	// Core marks the processor's own peripherals (Cortex-M SCB, NVIC,
	// SysTick, ...), defined once for every chip of the architecture. A
	// core may not implement all of them.
	Core      bool       `json:"core,omitempty"`
	Registers []Register `json:"registers"`
}

// Register is one register at its absolute address. Arrays of registers,
// of subgroups and of whole peripheral blocks are expanded, each element
// named with its index, such as Bank[1].CR or TIMER[2].LDVAL.
type Register struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Address     uint64 `json:"address"`
	// Size is the register's width in bits.
	Size int `json:"size"`
	// Access is R, W or RW: what its fields allow, together.
	Access string  `json:"access"`
	Fields []Field `json:"fields"`
}

// Field is a bit field of a register.
type Field struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Offset      int    `json:"offset"`
	Width       int    `json:"width"`
	// Access is the chip definition's access mode: R, W, RW, RW1C, W1C,
	// RW1S, W1S, RW1T, W1T, RW0C or RC.
	Access string `json:"access"`
	Enums  []Enum `json:"enums,omitempty"`
}

// Enum is a named value of a field.
type Enum struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Value       int64  `json:"value"`
}

// LoadPeripherals parses tdPath (a platform.td, with includes) and returns
// the peripherals of its series, ordered by base address. cpu names the
// variant; peripherals are shared by every variant of a series.
func LoadPeripherals(tdPath string, includes []string, cpu string) (*PeripheralMap, error) {
	rk := tablegen.NewRecordKeeper()
	defer rk.Dispose()
	if !tablegen.ParseTableGenFile(tdPath, rk, includes) {
		return nil, fmt.Errorf("parsing %s failed", tdPath)
	}
	allSeries := rk.GetDerivedRecords("Series")
	if len(allSeries) != 1 {
		return nil, fmt.Errorf("%s defines %d series, want 1", tdPath, len(allSeries))
	}
	series := allSeries[0]
	var variant *tablegen.Record
	for _, v := range series.GetValueAsListOfDefs("variants") {
		if strings.EqualFold(v.GetValueAsString("name"), cpu) {
			variant = v
			break
		}
	}
	if variant == nil {
		return nil, fmt.Errorf("%s doesn't define CPU %q", tdPath, cpu)
	}

	m := &PeripheralMap{
		CPU:         strings.ToLower(cpu),
		Series:      series.GetValueAsString("name"),
		Peripherals: []Peripheral{},
	}
	if err := addInstances(m, rk, false); err != nil {
		return nil, err
	}

	// A Cortex-M chip's platform.td has its own peripherals only; the
	// core's are in the architecture's.
	if arch := resolveVariantArch(series, variant); slices.Contains(arch.GetValueAsListOfStrings("tags"), "cortexm") {
		if coreTD := findInIncludes(includes, filepath.Join("arm", "cortexm", "def", "platform.td")); coreTD != "" {
			core := tablegen.NewRecordKeeper()
			defer core.Dispose()
			coreIncludes := append(slices.Clone(includes), filepath.Dir(coreTD))
			if !tablegen.ParseTableGenFile(coreTD, core, coreIncludes) {
				return nil, fmt.Errorf("parsing %s failed", coreTD)
			}
			if err := addInstances(m, core, true); err != nil {
				return nil, err
			}
			m.Peripherals = slices.DeleteFunc(m.Peripherals, func(p Peripheral) bool {
				return p.Core && !cortexMHas(arch, p.Type)
			})
		}
	}
	slices.SortStableFunc(m.Peripherals, func(a, b Peripheral) int {
		return cmp.Or(cmp.Compare(a.Base, b.Base), cmp.Compare(a.Name, b.Name))
	})
	return m, nil
}

// cortexMHas reports whether a core of arch has the core peripheral block of
// type typ, by its architecture version: the Armv8.1-M blocks and the SAU
// read as zeros on older cores, and would only clutter a debugger's list.
func cortexMHas(arch *tablegen.Record, typ string) bool {
	tags := arch.GetValueAsListOfStrings("tags")
	has := func(tag string) bool { return slices.Contains(tags, tag) }
	v81 := has("armv81m_main")
	v8 := v81 || has("armv8m_main") || has("armv8m_base")
	switch typ {
	case "SCB", "NVIC", "SYSTICK", "MPU":
		return true
	case "ICB":
		return v8 || has("armv7m")
	case "FPU":
		fpu := arch.GetValueAsDef("fpu")
		return fpu != nil && fpu.GetValueAsString("value") != "nofpu"
	case "SAU":
		return v8
	case "CMO":
		// Cache maintenance: the Cortex-M7's caches, and Armv8.1-M's.
		return v81 || has("cortexm7")
	default:
		// RAS, PMU, EWIC*, ERRBNK, DCA, PMC, PCI, TCM, MSC.
		return v81
	}
}

func findInIncludes(includes []string, rel string) string {
	for _, dir := range includes {
		path := filepath.Join(dir, rel)
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}
	return ""
}

// addInstances adds rk's peripheral instances to m.
func addInstances(m *PeripheralMap, rk *tablegen.RecordKeeper, core bool) error {
	for _, inst := range rk.GetDerivedRecords("PeripheralInstance") {
		typ := inst.GetValueAsDef("type")
		if typ == nil {
			continue
		}
		p := Peripheral{
			Name:        inst.GetValueAsString("name"),
			Description: inst.GetValueAsString("description"),
			Type:        typ.GetValueAsString("name"),
			Base:        uint64(inst.GetValueAsInt("base")),
			Core:        core,
			Registers:   []Register{},
		}
		if p.Description == "" {
			p.Description = typ.GetValueAsString("description")
		}
		if err := addPeripheralBlocks(&p, typ); err != nil {
			return fmt.Errorf("peripheral %s: %w", p.Name, err)
		}
		m.Peripherals = append(m.Peripherals, p)
	}
	return nil
}

// addPeripheralBlocks adds the registers of typ to p: count blocks of it for
// a repeating peripheral type, labeled with its arrayLabel.
func addPeripheralBlocks(p *Peripheral, typ *tablegen.Record) error {
	count := int(typ.GetValueAsInt("count"))
	if count <= 1 {
		return addRegisters(p, typ, p.Base, "", 0)
	}
	label := typ.GetValueAsString("arrayLabel")
	if label == "" {
		label = typ.GetValueAsString("name")
	}
	size := blockSize(typ)
	for i := range count {
		prefix := fmt.Sprintf("%s[%d].", label, i)
		if err := addRegisters(p, typ, p.Base+uint64(i)*size, prefix, 0); err != nil {
			return err
		}
	}
	return nil
}

// addRegisters adds the registers of typ, a peripheral or subgroup type at
// base, and those of its subgroups, their names prefixed.
func addRegisters(p *Peripheral, typ *tablegen.Record, base uint64, prefix string, depth int) error {
	if depth > 16 {
		return errors.New("subgroups nest too deeply")
	}
	type item struct {
		offset int64
		reg    *tablegen.Record
		sub    *tablegen.Record
	}
	var items []item
	for _, r := range typ.GetValueAsListOfDefs("registers") {
		items = append(items, item{offset: r.GetValueAsInt("offset"), reg: r})
	}
	if typ.HasValue("subgroups") {
		for _, sg := range typ.GetValueAsListOfDefs("subgroups") {
			items = append(items, item{offset: sg.GetValueAsInt("offset"), sub: sg})
		}
	}
	slices.SortStableFunc(items, func(a, b item) int { return cmp.Compare(a.offset, b.offset) })

	for _, it := range items {
		if it.reg != nil {
			r := it.reg
			width := int(r.GetValueAsInt("width"))
			count := int(r.GetValueAsInt("count"))
			fields := registerFields(r)
			for i := range max(count, 1) {
				name := prefix + r.GetValueAsString("name")
				if count > 1 {
					name = fmt.Sprintf("%s[%d]", name, i)
				}
				p.Registers = append(p.Registers, Register{
					Name:        name,
					Description: r.GetValueAsString("description"),
					Address:     base + uint64(it.offset) + uint64(i*width/8),
					Size:        width,
					Access:      registerAccess(fields),
					Fields:      fields,
				})
			}
			continue
		}
		sg := it.sub
		sgType := sg.GetValueAsDef("type")
		if sgType == nil {
			continue
		}
		name := sg.GetValueAsString("name")
		count := int(sg.GetValueAsInt("count"))
		stride := uint64(sg.GetValueAsInt("stride"))
		if stride == 0 {
			stride = blockSize(sgType)
		}
		for i := range max(count, 1) {
			subPrefix := prefix + name + "."
			if count > 1 {
				subPrefix = fmt.Sprintf("%s%s[%d].", prefix, name, i)
			}
			if err := addRegisters(p, sgType, base+uint64(it.offset)+uint64(i)*stride, subPrefix, depth+1); err != nil {
				return err
			}
		}
	}
	return nil
}

// blockSize is the size in bytes of one block of typ, as tablegen-csp lays
// it out: its declared size, else the end of its last register or subgroup.
func blockSize(typ *tablegen.Record) uint64 {
	end := int64(0)
	for _, r := range typ.GetValueAsListOfDefs("registers") {
		end = max(end, r.GetValueAsInt("offset")+(r.GetValueAsInt("width")/8)*max(r.GetValueAsInt("count"), 1))
	}
	if typ.HasValue("subgroups") {
		for _, sg := range typ.GetValueAsListOfDefs("subgroups") {
			stride := sg.GetValueAsInt("stride")
			if stride <= 0 {
				if t := sg.GetValueAsDef("type"); t != nil {
					stride = int64(blockSize(t))
				}
			}
			end = max(end, sg.GetValueAsInt("offset")+stride*max(sg.GetValueAsInt("count"), 1))
		}
	}
	if typ.HasValue("size") {
		end = max(end, typ.GetValueAsInt("size"))
	}
	return uint64(end)
}

func registerFields(r *tablegen.Record) []Field {
	fields := []Field{}
	for _, f := range r.GetValueAsListOfDefs("fields") {
		access := ""
		if a := f.GetValueAsDef("access"); a != nil {
			access = a.GetValueAsString("value")
		}
		base := Field{
			Name:        f.GetValueAsString("name"),
			Description: f.GetValueAsString("description"),
			Offset:      int(f.GetValueAsInt("offset")),
			Width:       int(f.GetValueAsInt("width")),
			Access:      access,
		}
		for _, e := range f.GetValueAsListOfDefs("enums") {
			base.Enums = append(base.Enums, Enum{
				Name:        e.GetValueAsString("name"),
				Description: e.GetValueAsString("description"),
				Value:       e.GetValueAsInt("value"),
			})
		}
		// A repeating field is count adjacent copies: NAME0, NAME1, ...
		count := int(f.GetValueAsInt("count"))
		if count <= 1 {
			fields = append(fields, base)
			continue
		}
		for i := range count {
			c := base
			c.Name = fmt.Sprintf("%s%d", base.Name, i)
			c.Offset = base.Offset + i*base.Width
			fields = append(fields, c)
		}
	}
	slices.SortStableFunc(fields, func(a, b Field) int { return cmp.Compare(a.Offset, b.Offset) })
	return fields
}

// registerAccess sums up its fields' access: R if none can be written, W if
// none can be read, else RW. A register without fields is RW.
func registerAccess(fields []Field) string {
	readable, writable := len(fields) == 0, len(fields) == 0
	for _, f := range fields {
		switch {
		case f.Access == "R" || f.Access == "RC":
			readable = true
		case strings.HasPrefix(f.Access, "W"):
			writable = true
		default:
			readable, writable = true, true
		}
	}
	switch {
	case readable && writable:
		return "RW"
	case readable:
		return "R"
	default:
		return "W"
	}
}
