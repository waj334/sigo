package tdfmt

import "fmt"

// Parse parses a .td file, as described in the TableGen Programmer's
// Reference (https://llvm.org/docs/TableGen/ProgRef.html). Preprocessor
// directives are kept as statements where statements or body items may
// appear.
func Parse(src string) (f *File, err error) {
	all, err := Lex(src)
	if err != nil {
		return nil, err
	}
	p := &parser{}
	f = &File{}
	for _, t := range all {
		if t.Kind == Comment {
			f.Comments = append(f.Comments, t)
		} else {
			p.toks = append(p.toks, t)
		}
	}
	defer func() {
		if r := recover(); r != nil {
			e, ok := r.(*Error)
			if !ok {
				panic(r)
			}
			f, err = nil, e
		}
	}()
	for p.tok().Kind != EOF {
		f.Stmts = append(f.Stmts, p.stmt(false))
	}
	f.EOF = p.tok()
	return f, nil
}

type parser struct {
	toks []Token
	i    int
}

func (p *parser) tok() Token  { return p.toks[p.i] }
func (p *parser) peek() Token { return p.toks[min(p.i+1, len(p.toks)-1)] }
func (p *parser) prev() Token { return p.toks[max(p.i-1, 0)] }

func (p *parser) next() Token {
	t := p.toks[p.i]
	if t.Kind != EOF {
		p.i++
	}
	return t
}

func (p *parser) errorf(t Token, format string, args ...any) {
	panic(&Error{Line: t.Line, Col: t.Col, Msg: fmt.Sprintf(format, args...)})
}

func (p *parser) expect(text string) Token {
	t := p.tok()
	if !t.is(text) {
		p.errorf(t, "expected %q, found %s", text, t)
	}
	return p.next()
}

func (p *parser) ident() Token {
	t := p.tok()
	if t.Kind != Ident {
		p.errorf(t, "expected identifier, found %s", t)
	}
	return p.next()
}

func (p *parser) got(text string) bool {
	if p.tok().is(text) {
		p.next()
		return true
	}
	return false
}

// broke reports a line break between the previous token and the current one.
func (p *parser) broke() bool { return p.tok().Line > p.prev().EndLine }

func (p *parser) span(first int) Span { return Span{First: p.toks[first], Last: p.prev()} }

// stmt parses a statement; in a record body (body), a body item.
func (p *parser) stmt(body bool) Stmt {
	first := p.i
	t := p.tok()
	if t.Kind == PreLine {
		p.next()
		return &Directive{Span: p.span(first), Tok: t}
	}
	if t.Kind != Ident {
		p.errorf(t, "expected statement, found %s", t)
	}
	if body {
		switch t.Text {
		case "let":
			p.next()
			item := p.letItem()
			p.expect(";")
			return &BodyLet{Span: p.span(first), Item: item}
		case "defvar", "assert", "dump":
		default:
			d := &FieldDecl{}
			d.Field = p.got("field")
			d.Type = p.typ()
			d.Name = p.ident()
			if p.got("=") {
				d.Value = p.value(false)
			}
			p.expect(";")
			d.Span = p.span(first)
			return d
		}
	}
	switch t.Text {
	case "include":
		p.next()
		path := p.tok()
		if path.Kind != String {
			p.errorf(path, "expected file name string, found %s", path)
		}
		p.next()
		return &Include{Span: p.span(first), Path: path}
	case "class":
		p.next()
		c := &Class{Name: p.ident()}
		if p.tok().is("<") {
			c.Args = p.templateArgs()
		}
		c.Parents = p.parents()
		c.Body = p.body()
		c.Span = p.span(first)
		return c
	case "def":
		p.next()
		d := &Def{}
		if !p.tok().is(":") && !p.tok().is("{") && !p.tok().is(";") {
			d.Name = p.value(true)
		}
		d.Parents = p.parents()
		d.Body = p.body()
		d.Span = p.span(first)
		return d
	case "defm":
		p.next()
		d := &Defm{}
		if !p.tok().is(":") && !p.tok().is(";") {
			d.Name = p.value(true)
		}
		d.Parents = p.parents()
		p.expect(";")
		d.Span = p.span(first)
		return d
	case "multiclass":
		p.next()
		m := &MultiClass{Name: p.ident()}
		if p.tok().is("<") {
			m.Args = p.templateArgs()
		}
		m.Parents = p.parents()
		m.Body = p.braced()
		m.Span = p.span(first)
		return m
	case "defset":
		p.next()
		d := &Defset{Type: p.typ(), Name: p.ident()}
		p.expect("=")
		d.Body = p.braced()
		d.Span = p.span(first)
		return d
	case "deftype":
		p.next()
		d := &Deftype{Name: p.ident()}
		p.expect("=")
		d.Type = p.typ()
		p.expect(";")
		d.Span = p.span(first)
		return d
	case "defvar":
		p.next()
		d := &Defvar{Name: p.ident()}
		p.expect("=")
		d.Value = p.value(false)
		p.expect(";")
		d.Span = p.span(first)
		return d
	case "foreach":
		p.next()
		f := &Foreach{Var: p.ident()}
		p.expect("=")
		switch {
		case p.tok().is("{"):
			f.Iter.Ranges = p.rangeList()
		case p.tok().Kind == Int && (p.peek().is("...") || p.peek().is("-") ||
			(p.peek().Kind == Int && p.peek().Text[0] == '-' && p.peek().Line == p.tok().Line)):
			f.Iter.Piece = p.rangePiece()
		default:
			f.Iter.Value = p.value(false)
		}
		p.expect("in")
		f.Body = p.block()
		f.Span = p.span(first)
		return f
	case "if":
		p.next()
		s := &If{Cond: p.value(false)}
		p.expect("then")
		s.Then = p.block()
		if p.got("else") {
			s.Else = p.block()
		}
		s.Span = p.span(first)
		return s
	case "assert":
		p.next()
		a := &Assert{Cond: p.value(false)}
		p.expect(",")
		a.Message = p.value(false)
		p.expect(";")
		a.Span = p.span(first)
		return a
	case "dump":
		p.next()
		d := &Dump{Value: p.value(false)}
		p.expect(";")
		d.Span = p.span(first)
		return d
	case "let":
		p.next()
		l := &Let{Items: &LetList{}}
		for {
			l.Items.Breaks = append(l.Items.Breaks, p.broke())
			l.Items.Items = append(l.Items.Items, p.letItem())
			if !p.got(",") {
				break
			}
		}
		p.expect("in")
		l.Body = p.block()
		l.Span = p.span(first)
		return l
	}
	p.errorf(t, "expected statement, found %s", t)
	return nil
}

// block parses { Stmts } or a single statement.
func (p *parser) block() *Block {
	if p.tok().is("{") {
		return p.braced()
	}
	return &Block{Stmts: []Stmt{p.stmt(false)}}
}

func (p *parser) braced() *Block {
	b := &Block{Braced: true, Open: p.expect("{")}
	for !p.tok().is("}") {
		if p.tok().Kind == EOF {
			p.errorf(b.Open, "unclosed {")
		}
		b.Stmts = append(b.Stmts, p.stmt(false))
	}
	b.Close = p.next()
	return b
}

func (p *parser) body() *Body {
	if p.tok().is(";") {
		return &Body{Semicolon: true, Open: p.next()}
	}
	b := &Body{Open: p.expect("{")}
	for !p.tok().is("}") {
		if p.tok().Kind == EOF {
			p.errorf(b.Open, "unclosed {")
		}
		b.Items = append(b.Items, p.stmt(true))
	}
	b.Close = p.next()
	return b
}

func (p *parser) letItem() *LetItem {
	first := p.i
	it := &LetItem{}
	if (p.tok().Text == "append" || p.tok().Text == "prepend") && p.tok().Kind == Ident && p.peek().Kind == Ident {
		it.Mode = p.next()
	}
	it.Name = p.ident()
	if p.tok().is("{") {
		it.Bits = p.rangeList()
	}
	p.expect("=")
	it.Value = p.value(false)
	it.Span = p.span(first)
	return it
}

func (p *parser) templateArgs() *TemplateArgs {
	a := &TemplateArgs{Open: p.expect("<")}
	for {
		first := p.i
		a.Breaks = append(a.Breaks, p.broke())
		arg := &TemplateArg{Type: p.typ(), Name: p.ident()}
		if p.got("=") {
			arg.Default = p.value(false)
		}
		arg.Span = p.span(first)
		a.Args = append(a.Args, arg)
		if !p.got(",") {
			break
		}
	}
	a.Close = p.expect(">")
	return a
}

func (p *parser) parents() *ParentList {
	if !p.tok().is(":") {
		return nil
	}
	l := &ParentList{BreakBefore: p.broke(), Colon: p.next()}
	for {
		first := p.i
		l.Breaks = append(l.Breaks, p.broke())
		r := &ClassRef{Name: p.ident()}
		if p.tok().is("<") {
			r.Args = p.argList()
		}
		r.Span = p.span(first)
		l.Refs = append(l.Refs, r)
		if !p.got(",") {
			break
		}
	}
	return l
}

// argList parses <Positional, ..., Name = Value, ...>.
func (p *parser) argList() *ArgList {
	a := &ArgList{Open: p.expect("<")}
	for !p.tok().is(">") {
		first := p.i
		a.Breaks = append(a.Breaks, p.broke())
		arg := &Arg{Value: p.value(false)}
		if p.got("=") {
			arg.Name = arg.Value
			arg.Value = p.value(false)
		}
		arg.Span = p.span(first)
		a.Args = append(a.Args, arg)
		if !p.got(",") {
			break
		}
	}
	a.Close = p.expect(">")
	return a
}

func (p *parser) typ() *Type {
	first := p.i
	t := &Type{Name: p.ident()}
	switch t.Name.Text {
	case "bits":
		p.expect("<")
		t.Width = p.tok()
		if t.Width.Kind != Int {
			p.errorf(t.Width, "expected bit width, found %s", t.Width)
		}
		p.next()
		p.expect(">")
	case "list":
		p.expect("<")
		t.Elem = p.typ()
		p.expect(">")
	}
	t.Span = p.span(first)
	return t
}

func (p *parser) rangeList() *RangeList {
	r := &RangeList{Open: p.expect("{")}
	for {
		r.Pieces = append(r.Pieces, p.rangePiece())
		if !p.got(",") {
			break
		}
	}
	r.Close = p.expect("}")
	return r
}

func (p *parser) rangePiece() *RangePiece {
	lo := p.tok()
	if lo.Kind != Int {
		p.errorf(lo, "expected integer, found %s", lo)
	}
	p.next()
	r := &RangePiece{Lo: lo}
	switch {
	case p.tok().is("...") || p.tok().is("-"):
		r.Sep = p.next()
		r.Hi = p.tok()
		if r.Hi.Kind != Int {
			p.errorf(r.Hi, "expected integer, found %s", r.Hi)
		}
		p.next()
	case p.tok().Kind == Int && p.tok().Text[0] == '-':
		r.Hi = p.next()
	}
	return r
}

// startsValue reports whether t can start a value, for the optional right
// operand of #.
func startsValue(t Token, name bool) bool {
	switch t.Kind {
	case Int, String, Code, Bang:
		return true
	case Ident:
		switch t.Text {
		case "in", "then", "else":
			return false
		}
		return true
	case Punct:
		switch t.Text {
		case "?", "[", "(":
			return true
		case "{":
			return !name
		}
	}
	return false
}

// value parses a value. In a def or defm name (name), a { starts the body
// and is not a bit range.
func (p *parser) value(name bool) Value {
	first := p.i
	v := p.suffixed(name)
	for p.tok().is("#") {
		p.next()
		paste := &Paste{L: v}
		if startsValue(p.tok(), name) {
			paste.R = p.suffixed(name)
		}
		paste.Span = p.span(first)
		v = paste
	}
	return v
}

func (p *parser) suffixed(name bool) Value {
	first := p.i
	v := p.simple(name)
	for {
		s := &Suffixed{X: v}
		switch {
		case p.tok().is("{") && !name:
			s.Ranges = p.rangeList()
		case p.tok().is("["):
			p.next()
			for !p.tok().is("]") {
				e := &SliceElem{Lo: p.value(false)}
				switch {
				case p.tok().is("...") || p.tok().is("-"):
					e.Sep = p.next()
					e.Hi = p.value(false)
				case p.tok().Kind == Int && p.tok().Text[0] == '-':
					e.Hi = p.value(false)
				}
				s.Slice = append(s.Slice, e)
				if !p.got(",") {
					break
				}
			}
			p.expect("]")
		case p.tok().is("."):
			p.next()
			s.Field = p.ident()
		default:
			return v
		}
		s.Span = p.span(first)
		v = s
	}
}

func (p *parser) simple(name bool) Value {
	first := p.i
	t := p.tok()
	switch t.Kind {
	case Int, Code:
		p.next()
		return &Lit{Span: p.span(first), Tok: t}
	case String:
		s := &Strings{}
		for p.tok().Kind == String {
			s.Toks = append(s.Toks, p.next())
		}
		s.Span = p.span(first)
		return s
	case Bang:
		p.next()
		b := &BangVal{Op: t}
		if t.Text != "!cond" && p.tok().is("<") {
			p.next()
			b.Type = p.typ()
			p.expect(">")
		}
		p.expect("(")
		for !p.tok().is(")") {
			b.Breaks = append(b.Breaks, p.broke())
			v := p.value(false)
			if t.Text == "!cond" {
				p.expect(":")
				b.Conds = append(b.Conds, [2]Value{v, p.value(false)})
			} else {
				b.Args = append(b.Args, v)
			}
			if !p.got(",") {
				break
			}
		}
		p.expect(")")
		b.Span = p.span(first)
		return b
	case Ident:
		p.next()
		if p.tok().is("<") && t.Text != "true" && t.Text != "false" {
			c := &ClassVal{Name: t, Args: p.argList()}
			c.Span = p.span(first)
			return c
		}
		return &Lit{Span: p.span(first), Tok: t}
	case Punct:
		switch t.Text {
		case "?":
			p.next()
			return &Lit{Span: p.span(first), Tok: t}
		case "{":
			if name {
				break
			}
			p.next()
			b := &BitsLit{}
			for !p.tok().is("}") {
				b.Elems = append(b.Elems, p.value(false))
				if !p.got(",") {
					break
				}
			}
			p.expect("}")
			b.Span = p.span(first)
			return b
		case "[":
			l := &ListLit{Open: p.next()}
			for !p.tok().is("]") {
				l.Elems = append(l.Elems, p.value(false))
				if !p.got(",") {
					break
				}
			}
			l.Close = p.expect("]")
			if p.tok().is("<") {
				p.next()
				l.Type = p.typ()
				p.expect(">")
			}
			l.Span = p.span(first)
			return l
		case "(":
			p.next()
			d := &Dag{Op: p.dagArg()}
			for !p.tok().is(")") {
				d.Breaks = append(d.Breaks, p.broke())
				d.Args = append(d.Args, p.dagArg())
				if !p.got(",") {
					break
				}
			}
			p.expect(")")
			d.Span = p.span(first)
			return d
		}
	}
	p.errorf(t, "expected value, found %s", t)
	return nil
}

func (p *parser) dagArg() *DagArg {
	first := p.i
	a := &DagArg{}
	if p.tok().Kind == VarName {
		a.Var = p.next()
	} else {
		a.Value = p.value(false)
		if p.got(":") {
			if p.tok().Kind != VarName {
				p.errorf(p.tok(), "expected $name, found %s", p.tok())
			}
			a.Var = p.next()
		}
	}
	a.Span = p.span(first)
	return a
}
