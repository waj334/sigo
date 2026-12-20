package tdfmt

// Span is the first and last token of a node, which the printer places
// comments and blank lines by.
type Span struct {
	First, Last Token
}

func (s *Span) span() *Span { return s }

// Node is any syntax tree node.
type Node interface {
	span() *Span
}

// File is a whole .td file: its statements, and its comments in source order.
type File struct {
	Stmts    []Stmt
	Comments []Token
	EOF      Token
}

// Stmt is a top-level statement, a statement in a block, or a record body
// item.
type Stmt interface {
	Node
	stmt()
}

type (
	// Directive is a preprocessor line.
	Directive struct {
		Span
		Tok Token
	}
	// Include is include "file".
	Include struct {
		Span
		Path Token
	}
	// Class is class Name<TemplateArgs> : Parents Body.
	Class struct {
		Span
		Name    Token
		Args    *TemplateArgs
		Parents *ParentList
		Body    *Body
	}
	// Def is def Name : Parents Body. Name is nil for an anonymous def.
	Def struct {
		Span
		Name    Value
		Parents *ParentList
		Body    *Body
	}
	// Defm is defm Name : Parents ;.
	Defm struct {
		Span
		Name    Value
		Parents *ParentList
	}
	// MultiClass is multiclass Name<TemplateArgs> : Parents { Stmts }.
	MultiClass struct {
		Span
		Name    Token
		Args    *TemplateArgs
		Parents *ParentList
		Body    *Block
	}
	// Defset is defset Type Name = { Stmts }.
	Defset struct {
		Span
		Type *Type
		Name Token
		Body *Block
	}
	// Deftype is deftype Name = Type ;.
	Deftype struct {
		Span
		Name Token
		Type *Type
	}
	// Defvar is defvar Name = Value ;, at top level or in a body.
	Defvar struct {
		Span
		Name  Token
		Value Value
	}
	// Foreach is foreach Var = Iter in Body.
	Foreach struct {
		Span
		Var  Token
		Iter ForeachIter
		Body *Block
	}
	// If is if Cond then Then [else Else].
	If struct {
		Span
		Cond Value
		Then *Block
		Else *Block
	}
	// Assert is assert Cond, Message ;.
	Assert struct {
		Span
		Cond, Message Value
	}
	// Dump is dump Value ;.
	Dump struct {
		Span
		Value Value
	}
	// Let is let Items in Body, the statement form.
	Let struct {
		Span
		Items *LetList
		Body  *Block
	}
	// FieldDecl is a body item [field] Type Name [= Value] ;.
	FieldDecl struct {
		Span
		Field bool
		Type  *Type
		Name  Token
		Value Value
	}
	// BodyLet is a body item let [Mode] Name[Bits] = Value ;.
	BodyLet struct {
		Span
		Item *LetItem
	}
)

func (*Directive) stmt()  {}
func (*Include) stmt()    {}
func (*Class) stmt()      {}
func (*Def) stmt()        {}
func (*Defm) stmt()       {}
func (*MultiClass) stmt() {}
func (*Defset) stmt()     {}
func (*Deftype) stmt()    {}
func (*Defvar) stmt()     {}
func (*Foreach) stmt()    {}
func (*If) stmt()         {}
func (*Assert) stmt()     {}
func (*Dump) stmt()       {}
func (*Let) stmt()        {}
func (*FieldDecl) stmt()  {}
func (*BodyLet) stmt()    {}

// Block is the body of a statement that holds statements: braced, or a
// single unbraced statement.
type Block struct {
	Braced      bool
	Open, Close Token
	Stmts       []Stmt
}

// Body is a record body: ; or { Items }.
type Body struct {
	Semicolon   bool
	Open, Close Token
	Items       []Stmt
}

// TemplateArgs is <Type Name [= Value], ...>.
type TemplateArgs struct {
	Open, Close Token
	Args        []*TemplateArg
	// Breaks[i] reports a line break before argument i in the source.
	Breaks []bool
}

type TemplateArg struct {
	Span
	Type    *Type
	Name    Token
	Default Value
}

// ParentList is : ClassRef, ...
type ParentList struct {
	Colon Token
	// BreakBefore reports a line break before the colon in the source.
	BreakBefore bool
	Refs        []*ClassRef
	Breaks      []bool
}

// ClassRef is Name[<Args>].
type ClassRef struct {
	Span
	Name Token
	Args *ArgList
}

// ArgList is the argument list of a class reference or value: <a, b, N = c>.
type ArgList struct {
	Open, Close Token
	Args        []*Arg
	Breaks      []bool
}

// Arg is a positional (Name nil) or named argument.
type Arg struct {
	Span
	Name  Value
	Value Value
}

// LetList is the items of a let statement.
type LetList struct {
	Items  []*LetItem
	Breaks []bool
}

// LetItem is [append|prepend] Name[{Bits}] = Value.
type LetItem struct {
	Span
	Mode  Token // zero Kind (EOF) when absent
	Name  Token
	Bits  *RangeList
	Value Value
}

// Type is a TableGen type.
type Type struct {
	Span
	// Name is bit, int, string, dag, code, bits, list or a class name.
	Name  Token
	Width Token // bits<Width>
	Elem  *Type // list<Elem>
}

// ForeachIter is the iteration range of a foreach: a range list, a range
// piece or a value.
type ForeachIter struct {
	Ranges *RangeList
	Piece  *RangePiece
	Value  Value
}

// RangeList is {RangePiece, ...}.
type RangeList struct {
	Open, Close Token
	Pieces      []*RangePiece
}

// RangePiece is Lo, Lo...Hi, Lo-Hi or Lo Hi (Hi a negative integer, as in
// 1-5).
type RangePiece struct {
	Lo  Token
	Sep Token // ... or -; zero Kind when absent
	Hi  Token // zero Kind when absent
}

// Value is a TableGen value.
type Value interface {
	Node
	value()
}

type (
	// Lit is an integer, code fragment, true, false, ? or identifier.
	Lit struct {
		Span
		Tok Token
	}
	// Strings is one or more adjacent string literals.
	Strings struct {
		Span
		Toks []Token
	}
	// ListLit is [Elems]<Type>.
	ListLit struct {
		Span
		Open, Close Token
		Elems       []Value
		Type        *Type
	}
	// BitsLit is {Elems}.
	BitsLit struct {
		Span
		Elems []Value
	}
	// Dag is (Op Args).
	Dag struct {
		Span
		Op     *DagArg
		Args   []*DagArg
		Breaks []bool
	}
	// ClassVal is Class<Args>, an anonymous record.
	ClassVal struct {
		Span
		Name Token
		Args *ArgList
	}
	// BangVal is !op<Type>(Args), or !cond(Cond : Value, ...).
	BangVal struct {
		Span
		Op     Token
		Type   *Type
		Args   []Value
		Conds  [][2]Value
		Breaks []bool
	}
	// Suffixed is X{Ranges}, X[Slice] or X.Field.
	Suffixed struct {
		Span
		X      Value
		Ranges *RangeList
		Slice  []*SliceElem
		Field  Token
	}
	// Paste is L # R, R nil for a trailing #.
	Paste struct {
		Span
		L, R Value
	}
)

// DagArg is Value[:$name] or $name.
type DagArg struct {
	Span
	Value Value
	Var   Token
}

// SliceElem is Lo, Lo...Hi, Lo-Hi or Lo Hi (Hi a negative integer).
type SliceElem struct {
	Lo  Value
	Sep Token
	Hi  Value
}

func (*Lit) value()      {}
func (*Strings) value()  {}
func (*ListLit) value()  {}
func (*BitsLit) value()  {}
func (*Dag) value()      {}
func (*ClassVal) value() {}
func (*BangVal) value()  {}
func (*Suffixed) value() {}
func (*Paste) value()    {}
