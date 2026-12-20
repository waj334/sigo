package tdfmt

import (
	"bytes"
	"strings"
)

// indentUnit is one level of indentation. A continuation line (an argument
// list the author broke, or a parent list on its own line) is indented two
// levels past the line it continues.
const indentUnit = "  "

// trailMark marks where a trailing comment starts, for alignComments; NUL
// cannot occur in a token.
const trailMark = "\x00"

// alignComments aligns the trailing comments of adjacent lines with the same
// indentation to one column, as gofmt does, and removes the marks.
func alignComments(src []byte) []byte {
	lines := strings.Split(string(src), "\n")
	for i := 0; i < len(lines); {
		if !strings.Contains(lines[i], trailMark) {
			i++
			continue
		}
		indent := lines[i][:len(lines[i])-len(strings.TrimLeft(lines[i], " "))]
		j, width := i, 0
		for ; j < len(lines) && strings.Contains(lines[j], trailMark) &&
			strings.HasPrefix(lines[j], indent) && lines[j][len(indent)] != ' '; j++ {
			width = max(width, len([]rune(lines[j][:strings.Index(lines[j], trailMark)])))
		}
		for ; i < j; i++ {
			k := strings.Index(lines[i], trailMark)
			pad := width - len([]rune(lines[i][:k]))
			lines[i] = lines[i][:k] + strings.Repeat(" ", pad) + lines[i][k+1:]
		}
	}
	return []byte(strings.Join(lines, "\n"))
}

// printer writes a File in the canonical style. Comments are not in the
// syntax tree: they are printed by position, before the line unit (statement,
// body item or list element) that follows them, at the end of the line they
// trail, or before the closer of the block they end.
type printer struct {
	buf      bytes.Buffer
	comments []Token
	ci       int

	// indent is the indentation level of the line being written.
	indent      int
	atLineStart bool
	// last is the last source token whose line a trailing comment may share.
	last Token
	// lastEndLine is the source line where the last line unit or comment
	// ended, to keep one blank line where the source had any.
	lastEndLine int
	// blockStart suppresses a blank line at the start of a block.
	blockStart bool
}

func (p *printer) write(s string) {
	if p.atLineStart {
		p.buf.WriteString(strings.Repeat(indentUnit, p.indent))
		p.atLineStart = false
	}
	p.buf.WriteString(s)
}

// mark records t as the last source token written.
func (p *printer) mark(t Token) { p.last = t }

// nl ends the line, after the comments that trail its last source token.
func (p *printer) nl() {
	for p.ci < len(p.comments) {
		c := p.comments[p.ci]
		if c.Line != p.last.EndLine || c.Pos < p.last.Pos {
			break
		}
		p.write(trailMark + " " + c.Text)
		p.last = c
		p.ci++
	}
	p.buf.WriteString("\n")
	p.atLineStart = true
}

// blank writes a blank line if the source had one before line.
func (p *printer) blank(line int) {
	if !p.blockStart && p.lastEndLine > 0 && line > p.lastEndLine+1 {
		p.buf.WriteString("\n")
	}
}

// leading writes the comments before t: each on its own line, but a block
// comment on t's own line stays inline before it. Blank lines from the source
// are kept between line units (blanks) but not inside argument lists.
func (p *printer) leading(t Token, blanks bool) {
	for p.ci < len(p.comments) && p.comments[p.ci].Pos < t.Pos {
		c := p.comments[p.ci]
		if c.EndLine == t.Line && !strings.HasPrefix(c.Text, "//") {
			p.inline(t)
			return
		}
		p.ci++
		if blanks {
			p.blank(c.Line)
		}
		p.write(c.Text)
		p.last = c
		p.lastEndLine = c.EndLine
		p.blockStart = false
		p.nl()
	}
}

// inline writes the comments before t on the current line; a line comment
// ends the line.
func (p *printer) inline(t Token) {
	for p.ci < len(p.comments) && p.comments[p.ci].Pos < t.Pos {
		c := p.comments[p.ci]
		p.ci++
		p.write(c.Text)
		p.last = c
		if strings.HasPrefix(c.Text, "//") {
			p.nl()
		} else {
			p.write(" ")
		}
	}
}

// unit starts a line unit (statement, body item or list element) at first.
func (p *printer) unit(first Token) {
	p.leading(first, true)
	p.blank(first.Line)
	p.blockStart = false
}

// endUnit ends a line unit at last, before the line break.
func (p *printer) endUnit(last Token) {
	p.mark(last)
	p.lastEndLine = last.EndLine
}

// hasComments reports a comment between two source positions.
func (p *printer) hasComments(from, to int) bool {
	for _, c := range p.comments[p.ci:] {
		if c.Pos >= to {
			return false
		}
		if c.Pos > from {
			return true
		}
	}
	return false
}

func (p *printer) file(f *File) {
	p.comments = f.Comments
	p.atLineStart = true
	p.blockStart = true
	p.stmts(f.Stmts)
	eof := f.EOF
	eof.Pos++
	eof.Line++
	p.leading(eof, true)
}

func (p *printer) stmts(ss []Stmt) {
	base := p.indent
	for _, s := range ss {
		sp := s.span()
		p.indent = base
		p.unit(sp.First)
		p.stmt(s)
		p.endUnit(sp.Last)
		p.nl()
	}
	p.indent = base
}

// block writes { Stmts } with the statements one level past base.
func (p *printer) block(base int, open, close Token, ss []Stmt) {
	if len(ss) == 0 && !p.hasComments(open.Pos, close.Pos) {
		p.write("{}")
		p.mark(close)
		return
	}
	p.write("{")
	p.mark(open)
	p.nl()
	p.indent = base + 1
	p.blockStart = true
	p.stmts(ss)
	p.leading(close, true)
	p.indent = base
	p.blockStart = false
	p.write("}")
	p.mark(close)
}

// stmtBlock writes the body of a let, foreach, if or defset.
func (p *printer) stmtBlock(base int, b *Block) {
	if b.Braced {
		p.block(base, b.Open, b.Close, b.Stmts)
		return
	}
	p.stmt(b.Stmts[0])
}

func (p *printer) stmt(s Stmt) {
	base := p.indent
	switch s := s.(type) {
	case *Directive:
		// Preprocessor lines start in column 0.
		p.atLineStart = false
		p.buf.WriteString(s.Tok.Text)
	case *Include:
		p.write("include " + s.Path.Text)
	case *Class:
		p.write("class " + s.Name.Text)
		if s.Args != nil {
			p.templateArgs(s.Args)
		}
		p.parents(base, s.Parents)
		p.body(base, s.Body)
	case *Def:
		p.write("def")
		if s.Name != nil {
			p.write(" ")
			p.value(s.Name)
		}
		p.parents(base, s.Parents)
		p.body(base, s.Body)
	case *Defm:
		p.write("defm")
		if s.Name != nil {
			p.write(" ")
			p.value(s.Name)
		}
		p.parents(base, s.Parents)
		p.write(";")
	case *MultiClass:
		p.write("multiclass " + s.Name.Text)
		if s.Args != nil {
			p.templateArgs(s.Args)
		}
		p.parents(base, s.Parents)
		p.write(" ")
		p.block(base, s.Body.Open, s.Body.Close, s.Body.Stmts)
	case *Defset:
		p.write("defset ")
		p.typ(s.Type)
		p.write(" " + s.Name.Text + " = ")
		p.block(base, s.Body.Open, s.Body.Close, s.Body.Stmts)
	case *Deftype:
		p.write("deftype " + s.Name.Text + " = ")
		p.typ(s.Type)
		p.write(";")
	case *Defvar:
		p.write("defvar " + s.Name.Text + " = ")
		p.value(s.Value)
		p.write(";")
	case *Foreach:
		p.write("foreach " + s.Var.Text + " = ")
		switch {
		case s.Iter.Ranges != nil:
			p.rangeList(s.Iter.Ranges)
		case s.Iter.Piece != nil:
			p.rangePiece(s.Iter.Piece)
		default:
			p.value(s.Iter.Value)
		}
		p.write(" in ")
		p.stmtBlock(base, s.Body)
	case *If:
		p.write("if ")
		p.value(s.Cond)
		p.write(" then ")
		p.stmtBlock(base, s.Then)
		if s.Else != nil {
			if s.Then.Braced {
				p.write(" else ")
			} else {
				p.nl()
				p.indent = base
				p.write("else ")
			}
			p.stmtBlock(base, s.Else)
		}
	case *Assert:
		p.write("assert ")
		p.value(s.Cond)
		p.write(", ")
		p.value(s.Message)
		p.write(";")
	case *Dump:
		p.write("dump ")
		p.value(s.Value)
		p.write(";")
	case *Let:
		p.write("let ")
		cont := p.indent + 2
		for i, it := range s.Items.Items {
			p.sep(i, s.Items.Breaks[i], cont, it.First)
			p.letItem(it)
		}
		p.write(" in ")
		p.stmtBlock(base, s.Body)
	case *FieldDecl:
		if s.Field {
			p.write("field ")
		}
		p.typ(s.Type)
		p.write(" " + s.Name.Text)
		if s.Value != nil {
			p.write(" = ")
			p.value(s.Value)
		}
		p.write(";")
	case *BodyLet:
		p.write("let ")
		p.letItem(s.Item)
		p.write(";")
	}
}

func (p *printer) body(base int, b *Body) {
	if b.Semicolon {
		p.write(";")
		return
	}
	p.write(" ")
	p.block(base, b.Open, b.Close, b.Items)
}

// sep writes the separator before element i of a comma-separated sequence:
// nothing before the first, ", " otherwise, or a line break to the
// continuation indent where the source had one.
func (p *printer) sep(i int, brk bool, cont int, first Token) {
	if i > 0 {
		p.write(",")
	}
	if brk {
		p.nl()
		p.indent = cont
		p.leading(first, false)
		return
	}
	if i > 0 {
		p.write(" ")
	}
	p.inline(first)
}

func (p *printer) letItem(it *LetItem) {
	if it.Mode.Kind != EOF {
		p.write(it.Mode.Text + " ")
	}
	p.write(it.Name.Text)
	if it.Bits != nil {
		p.rangeList(it.Bits)
	}
	p.write(" = ")
	p.value(it.Value)
	p.mark(it.Last)
}

func (p *printer) templateArgs(a *TemplateArgs) {
	p.write("<")
	cont := p.indent + 2
	for i, arg := range a.Args {
		p.sep(i, a.Breaks[i], cont, arg.First)
		p.typ(arg.Type)
		p.write(" " + arg.Name.Text)
		if arg.Default != nil {
			p.write(" = ")
			p.value(arg.Default)
		}
		p.mark(arg.Last)
	}
	p.write(">")
}

func (p *printer) parents(base int, l *ParentList) {
	if l == nil {
		return
	}
	cont := base + 2
	if l.BreakBefore {
		p.nl()
		p.indent = cont
		p.leading(l.Colon, false)
		p.write(": ")
	} else {
		p.write(" : ")
	}
	for i, r := range l.Refs {
		p.sep(i, l.Breaks[i], cont, r.First)
		p.write(r.Name.Text)
		if r.Args != nil {
			p.argList(r.Args)
		}
		p.mark(r.Last)
	}
}

func (p *printer) argList(a *ArgList) {
	p.write("<")
	cont := p.indent + 2
	for i, arg := range a.Args {
		p.sep(i, a.Breaks[i], cont, arg.First)
		if arg.Name != nil {
			p.value(arg.Name)
			p.write(" = ")
		}
		p.value(arg.Value)
		p.mark(arg.Last)
	}
	p.write(">")
}

func (p *printer) typ(t *Type) {
	p.write(t.Name.Text)
	switch {
	case t.Elem != nil:
		p.write("<")
		p.typ(t.Elem)
		p.write(">")
	case t.Width.Kind != EOF:
		p.write("<" + t.Width.Text + ">")
	}
}

func (p *printer) rangeList(r *RangeList) {
	p.write("{")
	for i, piece := range r.Pieces {
		if i > 0 {
			p.write(", ")
		}
		p.rangePiece(piece)
	}
	p.write("}")
}

func (p *printer) rangePiece(r *RangePiece) {
	p.write(r.Lo.Text)
	if r.Sep.Kind != EOF {
		p.write(r.Sep.Text)
	}
	if r.Hi.Kind != EOF {
		p.write(r.Hi.Text)
	}
}

// explode reports whether a list literal is written one element per line:
// when the source spread it over lines, or it holds records (Enum<>, Field<>
// ...).
func (p *printer) explode(l *ListLit) bool {
	if len(l.Elems) == 0 {
		return p.hasComments(l.Open.Pos, l.Close.Pos)
	}
	if l.Close.Line > l.Open.Line {
		return true
	}
	for _, e := range l.Elems {
		if _, ok := e.(*ClassVal); ok {
			return true
		}
	}
	return false
}

func (p *printer) value(v Value) {
	p.inline(v.span().First)
	switch v := v.(type) {
	case *Lit:
		p.write(v.Tok.Text)
	case *Strings:
		for i, t := range v.Toks {
			if i > 0 {
				p.write(" ")
			}
			p.write(t.Text)
		}
	case *ListLit:
		switch {
		case p.explode(v):
			line := p.indent
			p.write("[")
			p.mark(v.Open)
			p.nl()
			p.indent = line + 1
			p.blockStart = true
			for _, e := range v.Elems {
				sp := e.span()
				p.indent = line + 1
				p.unit(sp.First)
				p.value(e)
				p.write(",")
				p.endUnit(sp.Last)
				p.nl()
			}
			p.leading(v.Close, true)
			p.indent = line
			p.blockStart = false
			p.write("]")
			p.mark(v.Close)
		case len(v.Elems) == 0:
			p.write("[]")
		default:
			p.write("[ ")
			for i, e := range v.Elems {
				if i > 0 {
					p.write(", ")
				}
				p.value(e)
			}
			p.write(" ]")
		}
		if v.Type != nil {
			p.write("<")
			p.typ(v.Type)
			p.write(">")
		}
	case *BitsLit:
		p.write("{")
		for i, e := range v.Elems {
			if i > 0 {
				p.write(", ")
			}
			p.value(e)
		}
		p.write("}")
	case *Dag:
		p.write("(")
		p.dagArg(v.Op)
		cont := p.indent + 2
		for i, a := range v.Args {
			if i == 0 && !v.Breaks[0] {
				p.write(" ")
			}
			p.sep(i, v.Breaks[i], cont, a.First)
			p.dagArg(a)
			p.mark(a.Last)
		}
		p.write(")")
	case *ClassVal:
		p.write(v.Name.Text)
		p.argList(v.Args)
	case *BangVal:
		p.write(v.Op.Text)
		if v.Type != nil {
			p.write("<")
			p.typ(v.Type)
			p.write(">")
		}
		p.write("(")
		cont := p.indent + 2
		if v.Op.Text == "!cond" {
			for i, c := range v.Conds {
				p.sep(i, v.Breaks[i], cont, c[0].span().First)
				p.value(c[0])
				p.write(" : ")
				p.value(c[1])
				p.mark(c[1].span().Last)
			}
		} else {
			for i, a := range v.Args {
				p.sep(i, v.Breaks[i], cont, a.span().First)
				p.value(a)
				p.mark(a.span().Last)
			}
		}
		p.write(")")
	case *Suffixed:
		p.value(v.X)
		switch {
		case v.Ranges != nil:
			p.rangeList(v.Ranges)
		case v.Slice != nil:
			p.write("[")
			for i, e := range v.Slice {
				if i > 0 {
					p.write(", ")
				}
				p.value(e.Lo)
				if e.Sep.Kind != EOF {
					p.write(e.Sep.Text)
				}
				if e.Hi != nil {
					p.value(e.Hi)
				}
			}
			p.write("]")
		default:
			p.write("." + v.Field.Text)
		}
	case *Paste:
		p.value(v.L)
		p.write(" #")
		if v.R != nil {
			p.write(" ")
			p.value(v.R)
		}
	}
}

func (p *printer) dagArg(a *DagArg) {
	if a.Value != nil {
		p.value(a.Value)
		if a.Var.Kind != EOF {
			p.write(":")
		}
	}
	if a.Var.Kind != EOF {
		p.write(a.Var.Text)
	}
}
