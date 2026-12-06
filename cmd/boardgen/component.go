package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// Component is an on-board component (a radio, a sensor, a display),
// described by the Go declarations its driver is used with. See the
// Component class in the board module's base.td.
type Component struct {
	Name     string
	Families []string
	Imports  []GoPackage
	Doc      []string
	Decls    []Decl
}

// GoPackage is an import. HAL packages are paths below the chip HAL's hal/
// directory.
type GoPackage struct {
	Path, Name string
	HAL        bool
}

// Decl is one generated declaration. Name and every string in it may use
// ${}, the component's name.
type Decl struct {
	Kind string // type, const, var or func
	Name string
	Doc  []string

	Type      string   // type: the aliased type
	Value     *Value   // const, var
	Signature string   // func: parameters and results
	Body      []string // func: statements
}

// Value is a Go expression, built from its Kind.
type Value struct {
	Kind     string // expr, pin, pins, peripheral, composite or list
	Expr     string
	Pin      string
	Pins     []string
	Type     string
	Package  string
	Instance string
	Fields   []Field
	Elems    []*Value
}

type Field struct {
	Name  string
	Value *Value
}

func loadComponent(r *tablegen.Record) (Component, error) {
	c := Component{
		Name:     r.GetValueAsString("name"),
		Families: r.GetValueAsListOfStrings("families"),
		Doc:      r.GetValueAsListOfStrings("doc"),
	}
	for _, p := range r.GetValueAsListOfDefs("imports") {
		c.Imports = append(c.Imports, GoPackage{p.GetValueAsString("path"), p.GetValueAsString("name"), p.GetValueAsBit("hal")})
	}
	for _, d := range r.GetValueAsListOfDefs("decls") {
		decl := Decl{Kind: d.GetValueAsString("kind"), Name: d.GetValueAsString("name"), Doc: d.GetValueAsListOfStrings("doc")}
		switch decl.Kind {
		case "type":
			decl.Type = d.GetValueAsString("type")
		case "const", "var":
			v, err := loadValue(d.GetValueAsDef("value"))
			if err != nil {
				return c, fmt.Errorf("component %s: %s: %w", c.Name, decl.Name, err)
			}
			decl.Value = v
		case "func":
			decl.Signature = d.GetValueAsString("signature")
			decl.Body = d.GetValueAsListOfStrings("body")
		default:
			return c, fmt.Errorf("component %s: %s: unknown declaration kind %q", c.Name, decl.Name, decl.Kind)
		}
		c.Decls = append(c.Decls, decl)
	}
	return c, nil
}

func loadValue(r *tablegen.Record) (*Value, error) {
	v := &Value{Kind: r.GetValueAsString("kind")}
	switch v.Kind {
	case "expr":
		v.Expr = r.GetValueAsString("expr")
	case "pin":
		v.Pin = r.GetValueAsString("pin")
	case "pins":
		v.Type, v.Pins = r.GetValueAsString("type"), r.GetValueAsListOfStrings("pins")
	case "peripheral":
		v.Package, v.Instance = r.GetValueAsString("package"), r.GetValueAsString("instance")
	case "composite":
		v.Type = r.GetValueAsString("type")
		for _, f := range r.GetValueAsListOfDefs("fields") {
			fv, err := loadValue(f.GetValueAsDef("value"))
			if err != nil {
				return nil, err
			}
			v.Fields = append(v.Fields, Field{f.GetValueAsString("name"), fv})
		}
	case "list":
		v.Type = r.GetValueAsString("type")
		for _, e := range r.GetValueAsListOfDefs("elems") {
			ev, err := loadValue(e)
			if err != nil {
				return nil, err
			}
			v.Elems = append(v.Elems, ev)
		}
	default:
		return nil, fmt.Errorf("unknown value kind %q", v.Kind)
	}
	return v, nil
}

// componentOut is the Go source of one component's declarations.
type componentOut struct {
	doc                        []string
	types, consts, vars, funcs []string
}

// components resolves the board's components into Go declarations and the
// import paths they need.
func (b *board) components(taken map[string]bool) ([]componentOut, []string, error) {
	var outs []componentOut
	var imports []string
	addImport := func(p string) {
		if !slices.Contains(imports, p) {
			imports = append(imports, p)
		}
	}
	for _, c := range b.Components {
		if !token.IsIdentifier(c.Name) || !token.IsExported(c.Name) {
			return nil, nil, fmt.Errorf("component name %q is not an exported Go identifier", c.Name)
		}
		if len(c.Families) > 0 && !slices.Contains(c.Families, b.hal.name) {
			return nil, nil, fmt.Errorf("component %s supports %s, not %s", c.Name, strings.Join(c.Families, ", "), b.hal.name)
		}
		sub := func(s string) string { return strings.ReplaceAll(s, "${}", c.Name) }
		for _, p := range c.Imports {
			ip := p.Path
			if p.HAL {
				if _, err := b.hal.identifiers(p.Path); err != nil {
					return nil, nil, fmt.Errorf("component %s: %w", c.Name, err)
				}
				ip = b.hal.importPath(p.Path)
			}
			if p.Name != "" && p.Name != path.Base(ip) {
				ip = p.Name + " " + fmt.Sprintf("%q", ip)
			}
			addImport(ip)
		}

		out := componentOut{}
		for _, para := range c.Doc {
			out.doc = append(out.doc, sub(para))
		}
		for _, d := range c.Decls {
			name := sub(d.Name)
			if !token.IsIdentifier(name) || !token.IsExported(name) {
				return nil, nil, fmt.Errorf("component %s: %q is not an exported Go identifier", c.Name, name)
			}
			if _, dup := b.names[name]; dup || taken[name] {
				return nil, nil, fmt.Errorf("component %s: %s is declared twice", c.Name, name)
			}
			taken[name] = true

			var src strings.Builder
			for _, para := range d.Doc {
				if src.Len() > 0 {
					src.WriteString("\t//\n")
				}
				wrapIndent(&src, "\t", sub(para))
			}
			switch d.Kind {
			case "type":
				fmt.Fprintf(&src, "\t%s = %s\n", name, sub(d.Type))
				out.types = append(out.types, src.String())
			case "const", "var":
				v, err := b.goValue(d.Value, sub, addImport)
				if err != nil {
					return nil, nil, fmt.Errorf("component %s: %s: %w", c.Name, name, err)
				}
				fmt.Fprintf(&src, "\t%s = %s\n", name, v)
				if d.Kind == "const" {
					out.consts = append(out.consts, src.String())
				} else {
					out.vars = append(out.vars, src.String())
				}
			case "func":
				fn := strings.ReplaceAll(src.String(), "\t//", "//")
				fn += fmt.Sprintf("func %s%s {\n", name, sub(d.Signature))
				for _, stmt := range d.Body {
					fn += "\t" + sub(stmt) + "\n"
				}
				out.funcs = append(out.funcs, fn+"}\n")
			}
		}
		outs = append(outs, out)
	}
	return outs, imports, nil
}

// goValue spells v in Go, checking its pins and peripherals against the HAL.
func (b *board) goValue(v *Value, sub func(string) string, addImport func(string)) (string, error) {
	switch v.Kind {
	case "expr":
		return sub(v.Expr), nil
	case "pin":
		if _, err := b.mcu(v.Pin); err != nil {
			return "", err
		}
		return b.goPin(v.Pin), nil
	case "pins":
		ps := make([]string, len(v.Pins))
		for i, p := range v.Pins {
			if _, err := b.mcu(p); err != nil {
				return "", err
			}
			ps[i] = b.goPin(p)
		}
		return sub(v.Type) + "{" + strings.Join(ps, ", ") + "}", nil
	case "peripheral":
		ids, err := b.hal.identifiers(v.Package)
		if err != nil {
			return "", err
		}
		if !ids[v.Instance] {
			return "", fmt.Errorf("the %s HAL's %s package has no %s", b.hal.name, v.Package, v.Instance)
		}
		addImport(b.hal.importPath(v.Package))
		return path.Base(v.Package) + "." + v.Instance, nil
	case "composite":
		fs := make([]string, len(v.Fields))
		for i, f := range v.Fields {
			fv, err := b.goValue(f.Value, sub, addImport)
			if err != nil {
				return "", fmt.Errorf("%s: %w", f.Name, err)
			}
			fs[i] = f.Name + ": " + fv
		}
		return sub(v.Type) + "{" + strings.Join(fs, ", ") + "}", nil
	case "list":
		es := make([]string, len(v.Elems))
		for i, e := range v.Elems {
			ev, err := b.goValue(e, sub, addImport)
			if err != nil {
				return "", fmt.Errorf("element %d: %w", i, err)
			}
			es[i] = ev
		}
		return sub(v.Type) + "{" + strings.Join(es, ", ") + "}", nil
	}
	return "", fmt.Errorf("unknown value kind %q", v.Kind)
}

// identifiers returns the top-level names a HAL package declares, ignoring
// build constraints.
func (h *hal) identifiers(pkg string) (map[string]bool, error) {
	if ids, ok := h.idents[pkg]; ok {
		return ids, nil
	}
	dir := filepath.Join(h.chipRoot, "arm/cortexm/platform", h.halDir, "hal", pkg)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("the %s HAL has no %s package", h.name, pkg)
	}
	ids := map[string]bool{}
	fset := token.NewFileSet()
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, e.Name()), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if d.Recv == nil {
					ids[d.Name.Name] = true
				}
			case *ast.GenDecl:
				for _, s := range d.Specs {
					switch s := s.(type) {
					case *ast.ValueSpec:
						for _, n := range s.Names {
							ids[n.Name] = true
						}
					case *ast.TypeSpec:
						ids[s.Name.Name] = true
					}
				}
			}
		}
	}
	h.idents[pkg] = ids
	return ids, nil
}

// wrapIndent writes text as a // comment indented by prefix, filled to 77
// columns.
func wrapIndent(src *strings.Builder, prefix, text string) {
	line := prefix + "//"
	for _, w := range strings.Fields(text) {
		if len(line)+1+len(w) > 77 {
			src.WriteString(line + "\n")
			line = prefix + "//"
		}
		line += " " + w
	}
	src.WriteString(line + "\n")
}
