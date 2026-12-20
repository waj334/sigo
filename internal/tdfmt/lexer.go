package tdfmt

import (
	"fmt"
	"strings"
)

// Kind is the kind of a token.
type Kind int

const (
	EOF Kind = iota
	// Ident is an identifier, keywords included: TableGen's keywords depend on
	// context (append, prepend), so the parser tells them apart.
	Ident
	// VarName is a $name in a dag.
	VarName
	// Int is a decimal (optionally signed), 0x hex or 0b binary integer.
	Int
	String
	// Code is a [{ ... }] code fragment.
	Code
	// Bang is a bang operator name such as !add or !cond.
	Bang
	// Punct is one of - + [ ] { } ( ) < > : ; . ... = ? # ,
	Punct
	// PreLine is a whole preprocessor line: #define, #ifdef, #ifndef,
	// #else, #endif or #undef.
	PreLine
	// Comment is a // line comment or a (nestable) /* block comment */.
	Comment
)

func (k Kind) String() string {
	return [...]string{"EOF", "identifier", "$name", "integer", "string", "code fragment",
		"bang operator", "punctuation", "preprocessor directive", "comment"}[k]
}

// Token is a token with its position in the source.
type Token struct {
	Kind Kind
	Text string
	// Pos is the byte offset of the token.
	Pos int
	// Line is the 1-based line of the token's first byte; EndLine of its
	// last, for code fragments and block comments that span lines.
	Line    int
	EndLine int
	Col     int
}

func (t Token) is(text string) bool {
	return (t.Kind == Punct || t.Kind == Ident) && t.Text == text
}

func (t Token) String() string {
	if t.Kind == EOF {
		return "end of file"
	}
	return fmt.Sprintf("%q", t.Text)
}

// Error is a syntax error at a position in the source.
type Error struct {
	Line, Col int
	Msg       string
}

func (e *Error) Error() string { return fmt.Sprintf("%d:%d: %s", e.Line, e.Col, e.Msg) }

var directives = []string{"#define", "#ifdef", "#ifndef", "#else", "#endif", "#undef"}

// Lex splits src into tokens, comments included, ending with an EOF token.
func Lex(src string) ([]Token, error) {
	l := lexer{src: src, line: 1}
	var toks []Token
	for {
		t, err := l.next()
		if err != nil {
			return nil, err
		}
		toks = append(toks, t)
		if t.Kind == EOF {
			return toks, nil
		}
	}
}

type lexer struct {
	src       string
	pos       int
	line      int
	lineStart int
	// lineHasToken reports a token other than whitespace or a block comment
	// earlier on the line, after which # is not a directive.
	lineHasToken bool
}

func (l *lexer) errorf(pos int, format string, args ...any) error {
	line, col := 1, 1
	for i := 0; i < pos && i < len(l.src); i++ {
		if l.src[i] == '\n' {
			line++
			col = 1
		} else {
			col++
		}
	}
	return &Error{Line: line, Col: col, Msg: fmt.Sprintf(format, args...)}
}

func (l *lexer) token(kind Kind, start int) Token {
	t := Token{Kind: kind, Text: l.src[start:l.pos], Pos: start, Line: l.line, EndLine: l.line, Col: start - l.lineStart + 1}
	for i := start; i < l.pos; i++ {
		if l.src[i] == '\n' {
			l.line++
			l.lineStart = i + 1
		}
	}
	t.EndLine = l.line
	if kind != Comment {
		l.lineHasToken = true
	}
	return t
}

func isLetter(c byte) bool { return c == '_' || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') }
func isDigit(c byte) bool  { return '0' <= c && c <= '9' }
func isWord(c byte) bool   { return isLetter(c) || isDigit(c) }

func (l *lexer) next() (Token, error) {
skip:
	for l.pos < len(l.src) {
		switch l.src[l.pos] {
		case '\n':
			l.pos++
			l.line++
			l.lineStart = l.pos
			l.lineHasToken = false
		case ' ', '\t', '\r', '\f', '\v':
			l.pos++
		default:
			break skip
		}
	}
	start := l.pos
	if l.pos >= len(l.src) {
		return Token{Kind: EOF, Pos: l.pos, Line: l.line, EndLine: l.line, Col: l.pos - l.lineStart + 1}, nil
	}
	rest := l.src[l.pos:]
	c := rest[0]
	switch {
	case strings.HasPrefix(rest, "//"):
		end := strings.IndexByte(rest, '\n')
		if end < 0 {
			end = len(rest)
		}
		l.pos += len(strings.TrimRight(rest[:end], " \t\r"))
		return l.token(Comment, start), nil
	case strings.HasPrefix(rest, "/*"):
		depth := 0
		i := 0
		for i < len(rest) {
			switch {
			case strings.HasPrefix(rest[i:], "/*"):
				depth++
				i += 2
			case strings.HasPrefix(rest[i:], "*/"):
				depth--
				i += 2
				if depth == 0 {
					l.pos += i
					return l.token(Comment, start), nil
				}
			default:
				i++
			}
		}
		return Token{}, l.errorf(start, "unterminated block comment")
	case c == '#' && !l.lineHasToken:
		for _, d := range directives {
			if strings.HasPrefix(rest, d) && (len(rest) == len(d) || !isWord(rest[len(d)])) {
				end := strings.IndexByte(rest, '\n')
				if end < 0 {
					end = len(rest)
				}
				l.pos += len(strings.TrimRight(rest[:end], " \t\r"))
				t := l.token(PreLine, start)
				// A directive ends its line: the next token starts a new one.
				l.lineHasToken = false
				return t, nil
			}
		}
	case strings.HasPrefix(rest, "[{"):
		end := strings.Index(rest[2:], "}]")
		if end < 0 {
			return Token{}, l.errorf(start, "unterminated code fragment")
		}
		l.pos += end + 4
		return l.token(Code, start), nil
	case c == '"':
		i := 1
		for i < len(rest) && rest[i] != '"' {
			if rest[i] == '\n' {
				return Token{}, l.errorf(start, "unterminated string")
			}
			if rest[i] == '\\' {
				i++
			}
			i++
		}
		if i >= len(rest) {
			return Token{}, l.errorf(start, "unterminated string")
		}
		l.pos += i + 1
		return l.token(String, start), nil
	case c == '!' && len(rest) > 1 && isLetter(rest[1]):
		i := 1
		for i < len(rest) && isWord(rest[i]) {
			i++
		}
		l.pos += i
		return l.token(Bang, start), nil
	case c == '$' && len(rest) > 1 && isLetter(rest[1]):
		i := 1
		for i < len(rest) && isWord(rest[i]) {
			i++
		}
		l.pos += i
		return l.token(VarName, start), nil
	case (c == '-' || c == '+') && len(rest) > 1 && isDigit(rest[1]):
		i := 1
		for i < len(rest) && isDigit(rest[i]) {
			i++
		}
		l.pos += i
		return l.token(Int, start), nil
	case isWord(c):
		i := 0
		for i < len(rest) && isWord(rest[i]) {
			i++
		}
		word := rest[:i]
		l.pos += i
		if isNumber(word) {
			return l.token(Int, start), nil
		}
		return l.token(Ident, start), nil
	case strings.HasPrefix(rest, "..."):
		l.pos += 3
		return l.token(Punct, start), nil
	}
	if strings.IndexByte("-+[]{}()<>:;.=?#,", c) >= 0 {
		l.pos++
		return l.token(Punct, start), nil
	}
	return Token{}, l.errorf(start, "unexpected character %q", c)
}

// isNumber reports whether a run of word characters is an integer: an
// identifier may start with digits, and an ambiguous token is a number.
func isNumber(w string) bool {
	switch {
	case strings.HasPrefix(w, "0x") && len(w) > 2:
		for i := 2; i < len(w); i++ {
			if !strings.ContainsRune("0123456789abcdefABCDEF", rune(w[i])) {
				return false
			}
		}
		return true
	case strings.HasPrefix(w, "0b") && len(w) > 2:
		for i := 2; i < len(w); i++ {
			if w[i] != '0' && w[i] != '1' {
				return false
			}
		}
		return true
	}
	for i := 0; i < len(w); i++ {
		if !isDigit(w[i]) {
			return false
		}
	}
	return true
}
