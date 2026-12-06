package main

import (
	"fmt"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// Spec is one board, as defined by a Board record in
// <manufacturer>/<model>/board.td (classes in the board module's base.td).
type Spec struct {
	Package string
	Title   string
	Chip    string
	Family  string
	Tags    string
	Doc     []string
	Sources []string
	Header  []Pin
	Onboard []Pin
	UARTs   []UART
	SPIs    []SPI
	I2Cs    []I2C

	Components []Component
}

// Pin names an MCU pin, or another name of the same board.
type Pin struct {
	Name, Pin, Comment string
}

// The bus entries name board pins. Instance is -1 when unset.
type UART struct {
	Name, TX, RX string
	Instance     int
	Comment      string
}

type SPI struct {
	Name, SCK, SDO, SDI string
	Instance            int
	Comment             string
}

type I2C struct {
	Name, SDA, SCL string
	Instance       int
	Comment        string
}

const noInstance = -1

// loadSpec parses one board.td. Includes resolve against the board module
// root, where base.td lives.
func loadSpec(path, boardsRoot string) (*Spec, error) {
	rk := tablegen.NewRecordKeeper()
	defer rk.ReleaseAllRecords()
	if !tablegen.ParseTableGenFile(path, rk, []string{boardsRoot, filepath.Dir(path)}) {
		return nil, fmt.Errorf("%s: failed to parse", path)
	}
	boards := rk.GetDerivedRecords("Board")
	if len(boards) != 1 {
		return nil, fmt.Errorf("%s: defines %d boards, want 1", path, len(boards))
	}
	r := boards[0]
	s := &Spec{
		Package: r.GetValueAsString("package"),
		Title:   r.GetValueAsString("title"),
		Chip:    r.GetValueAsString("chip"),
		Family:  r.GetValueAsString("family"),
		Tags:    r.GetValueAsString("tags"),
		Doc:     r.GetValueAsListOfStrings("doc"),
		Sources: r.GetValueAsListOfStrings("sources"),
	}
	pins := func(field string) []Pin {
		var out []Pin
		for _, p := range r.GetValueAsListOfDefs(field) {
			out = append(out, Pin{p.GetValueAsString("name"), p.GetValueAsString("pin"), p.GetValueAsString("comment")})
		}
		return out
	}
	s.Header, s.Onboard = pins("header"), pins("onboard")
	for _, u := range r.GetValueAsListOfDefs("uarts") {
		s.UARTs = append(s.UARTs, UART{u.GetValueAsString("name"), u.GetValueAsString("tx"),
			u.GetValueAsString("rx"), int(u.GetValueAsInt("instance")), u.GetValueAsString("comment")})
	}
	for _, p := range r.GetValueAsListOfDefs("spis") {
		s.SPIs = append(s.SPIs, SPI{p.GetValueAsString("name"), p.GetValueAsString("sck"),
			p.GetValueAsString("sdo"), p.GetValueAsString("sdi"), int(p.GetValueAsInt("instance")),
			p.GetValueAsString("comment")})
	}
	for _, i := range r.GetValueAsListOfDefs("i2cs") {
		s.I2Cs = append(s.I2Cs, I2C{i.GetValueAsString("name"), i.GetValueAsString("sda"),
			i.GetValueAsString("scl"), int(i.GetValueAsInt("instance")), i.GetValueAsString("comment")})
	}

	for _, c := range r.GetValueAsListOfDefs("components") {
		comp, err := loadComponent(c)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		s.Components = append(s.Components, comp)
	}

	if s.Package != filepath.Base(filepath.Dir(path)) {
		return nil, fmt.Errorf("%s: package %q does not match its directory", path, s.Package)
	}
	if !token.IsIdentifier(s.Package) || s.Title == "" || s.Chip == "" {
		return nil, fmt.Errorf("%s: package, title and chip are required", path)
	}
	return s, nil
}

func (s *Spec) tags() string {
	if s.Tags != "" {
		return s.Tags
	}
	return strings.ToLower(s.Chip)
}

// writeSpec writes s as a board.td, one pin or bus entry per line.
func writeSpec(path string, s *Spec) error {
	var b strings.Builder
	b.WriteString("include \"base.td\"\n\n")
	fmt.Fprintf(&b, "def %s : Board<%s, %s, %s, %s> {\n", s.Package, tdString(s.Package), tdString(s.Title),
		tdString(s.Chip), tdString(s.Family))
	if s.Tags != "" {
		fmt.Fprintf(&b, "    let tags = %s;\n", tdString(s.Tags))
	}
	list := func(field string, items []string) {
		if len(items) == 0 {
			return
		}
		fmt.Fprintf(&b, "    let %s = [\n", field)
		for i, item := range items {
			sep := ","
			if i == len(items)-1 {
				sep = ""
			}
			fmt.Fprintf(&b, "        %s%s\n", item, sep)
		}
		b.WriteString("    ];\n")
	}
	var items []string
	for _, d := range s.Doc {
		items = append(items, tdParagraph(d))
	}
	list("doc", items)
	items = nil
	for _, src := range s.Sources {
		items = append(items, tdString(src))
	}
	list("sources", items)
	pins := func(ps []Pin) []string {
		var out []string
		for _, p := range ps {
			out = append(out, "BoardPin<"+tdArgs([]string{p.Name, p.Pin}, noInstance, p.Comment)+">")
		}
		return out
	}
	list("header", pins(s.Header))
	list("onboard", pins(s.Onboard))
	items = nil
	for _, u := range s.UARTs {
		items = append(items, "BoardUART<"+tdArgs([]string{u.Name, u.TX, u.RX}, u.Instance, u.Comment)+">")
	}
	list("uarts", items)
	items = nil
	for _, p := range s.SPIs {
		items = append(items, "BoardSPI<"+tdArgs([]string{p.Name, p.SCK, p.SDO, p.SDI}, p.Instance, p.Comment)+">")
	}
	list("spis", items)
	items = nil
	for _, i := range s.I2Cs {
		items = append(items, "BoardI2C<"+tdArgs([]string{i.Name, i.SDA, i.SCL}, i.Instance, i.Comment)+">")
	}
	list("i2cs", items)
	b.WriteString("}\n")
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

// tdArgs spells template arguments: the strings, then the instance and the
// comment where set (BoardPin has no instance: pass noInstance).
func tdArgs(fixed []string, instance int, comment string) string {
	args := make([]string, len(fixed))
	for i, f := range fixed {
		args[i] = tdString(f)
	}
	if instance != noInstance {
		args = append(args, strconv.Itoa(instance))
	} else if comment != "" && len(fixed) > 2 {
		args = append(args, strconv.Itoa(noInstance))
	}
	if comment != "" {
		args = append(args, tdString(comment))
	}
	return strings.Join(args, ", ")
}

func tdString(s string) string {
	return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(s) + `"`
}

// tdParagraph splits a long string into adjacent literals, which TableGen
// concatenates.
func tdParagraph(text string) string {
	var chunks []string
	cur := ""
	for _, w := range strings.Fields(text) {
		if cur != "" && len(cur)+1+len(w) > 76 {
			chunks = append(chunks, cur+" ")
			cur = w
		} else if cur == "" {
			cur = w
		} else {
			cur += " " + w
		}
	}
	chunks = append(chunks, cur)
	for i, c := range chunks {
		chunks[i] = tdString(c)
	}
	return strings.Join(chunks, "\n            ")
}
