// Package diag rewrites diagnostics from go/parser, go/scanner and go/types
// into the wording cmd/compile (gc) uses, so that SiGo reports errors the way
// Go programmers and Go's own test suite expect.
//
// Translations that depend on context (the offending token, the enclosing
// statement) inspect the source of the file the error is in.
package diag

import (
	"bytes"
	"pkg.si-go.dev/sigo/internal/go/scanner"
	"pkg.si-go.dev/sigo/internal/go/token"
	"os"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Translate returns the gc wording of the diagnostic msg. filename, src and
// offset identify the file the diagnostic refers to, its source, and the byte
// offset of the diagnostic's position in it; src may be nil and offset
// negative if unknown, in which case only context-free translations apply.
func Translate(msg string, filename string, src []byte, offset int) string {
	ctx := newContext(filename, src, offset)
	for _, r := range rules {
		if m := r.re.FindStringSubmatch(msg); m != nil {
			if out, ok := r.fn(ctx, m); ok {
				return out
			}
		}
	}
	return msg
}

// TranslateAt is Translate for a diagnostic whose position is given as a
// "file:line:col" string (as in go/packages errors). It reads the file to
// resolve context-dependent translations.
func TranslateAt(msg string, pos string) string {
	file, line, col := splitPos(pos)
	if file == "" {
		return Translate(msg, "", nil, -1)
	}
	src, err := os.ReadFile(file)
	if err != nil {
		return Translate(msg, file, nil, -1)
	}
	return Translate(msg, file, src, offsetOf(src, line, col))
}

// splitPos splits "file:line:col" (or "file:line").
func splitPos(pos string) (file string, line, col int) {
	parts := strings.Split(pos, ":")
	nums := []int{}
	for len(parts) > 1 && len(nums) < 2 {
		n, err := strconv.Atoi(parts[len(parts)-1])
		if err != nil {
			break
		}
		nums = append([]int{n}, nums...)
		parts = parts[:len(parts)-1]
	}
	if len(nums) == 0 {
		return "", 0, 0
	}
	line = nums[0]
	if len(nums) > 1 {
		col = nums[1]
	}
	return strings.Join(parts, ":"), line, col
}

// offsetOf returns the byte offset of (1-based) line and column in src, or
// -1.
func offsetOf(src []byte, line, col int) int {
	if line < 1 {
		return -1
	}
	off := 0
	for l := 1; l < line; l++ {
		i := bytes.IndexByte(src[off:], '\n')
		if i < 0 {
			return -1
		}
		off += i + 1
	}
	if col > 1 {
		off += col - 1
	}
	if off > len(src) {
		return -1
	}
	return off
}

// IsCascade reports whether msg is a follow-on error that go/parser reports
// at the end of a file after an earlier syntax error, which gc does not
// report.
func IsCascade(msg string) bool {
	// End-of-file follow-ons, and parse errors at an illegal token the
	// scanner has already reported.
	return strings.HasSuffix(msg, "found 'EOF'") || strings.HasSuffix(msg, "found 'ILLEGAL'")
}

// StopsParsing reports whether gc stops reporting syntax errors after the
// go/parser error msg (it gives up on a file with no package clause).
func StopsParsing(msg string) bool {
	return strings.HasPrefix(msg, "expected 'package'")
}

type rule struct {
	re *regexp.Regexp
	fn func(c *context, m []string) (string, bool)
}

var rules []rule

func add(pattern string, fn func(c *context, m []string) (string, bool)) {
	rules = append(rules, rule{regexp.MustCompile(pattern), fn})
}

func init() {
	// --- go/scanner ---

	add(`^illegal byte order mark$`, func(c *context, m []string) (string, bool) {
		return "invalid BOM in the middle of the file", true
	})
	add(`^illegal character (U\+[0-9A-F]+ '.*')$`, func(c *context, m []string) (string, bool) {
		r, _ := utf8.DecodeRune(c.src[max(c.off, 0):])
		if c.off >= 0 && c.off < len(c.src) && unicode.IsDigit(r) {
			return "identifier cannot begin with digit " + m[1], true
		}
		if c.off > 0 && c.off <= len(c.src) {
			prev, _ := utf8.DecodeLastRune(c.src[:c.off])
			if prev == '_' || unicode.IsLetter(prev) || unicode.IsDigit(prev) {
				return "invalid character " + m[1] + " in identifier", true
			}
		}
		return "invalid character " + m[1], true
	})
	add(`^rune literal not terminated$`, func(c *context, m []string) (string, bool) {
		if c.newlineFollows() {
			return "newline in rune literal", true
		}
		return "", false
	})
	add(`^string literal not terminated$`, func(c *context, m []string) (string, bool) {
		if c.newlineFollows() {
			return "newline in string", true
		}
		return "", false
	})
	add(`^raw string literal not terminated$`, func(c *context, m []string) (string, bool) {
		return "string not terminated", true
	})
	add(`^illegal rune literal$`, func(c *context, m []string) (string, bool) {
		if strings.HasPrefix(c.rest(), "''") {
			return "empty rune literal or unescaped '", true
		}
		return "more than one character in rune literal", true
	})

	// --- go/parser ---

	add(`^missing ',' before newline in (argument list|parameter list|composite literal)$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected newline in " + m[1] + "; possibly missing comma or " + closer(m[1]), true
	})
	add(`^missing ',' in (argument list|parameter list|composite literal)$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + c.tok() + " in " + m[1] + "; possibly missing comma or " + closer(m[1]), true
	})
	add(`^illegal label declaration$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected :", true
	})
	add(`^unexpected (.*), expecting (.*)$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + m[1] + ", expected " + m[2], true
	})
	add(`^expected at most 2 expressions$`, func(c *context, m []string) (string, bool) {
		return "range clause permits at most two iteration variables", true
	})
	add(`^expected 'package', found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: package statement must be first", true
	})
	add(`^expected declaration, found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: non-declaration statement outside function body", true
	})
	add(`^expected if statement or block, found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: else must be followed by if or statement block", true
	})
	add(`^expected (?:boolean|boolean or range|switch) expression, found (?:assignment|simple statement)`, func(c *context, m []string) (string, bool) {
		if s := c.stmtText(); s != "" {
			return "syntax error: cannot use " + s + " as value", true
		}
		return "", false
	})
	add(`^expected ';', found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + c.tok() + " at end of statement", true
	})
	add(`^expected '\{', found .*$`, func(c *context, m []string) (string, bool) {
		switch c.clause() {
		case "if":
			return "syntax error: unexpected " + c.tok() + ", expected { after if clause", true
		case "for":
			return "syntax error: unexpected " + c.tok() + ", expected { after for clause", true
		case "switch":
			return "syntax error: missing { after switch clause", true
		case "select":
			return "syntax error: missing { after select clause", true
		}
		return "syntax error: unexpected " + c.tok() + ", expected {", true
	})
	add(`^expected operand, found .*$`, func(c *context, m []string) (string, bool) {
		clause := c.clause()
		if c.tok() == "keyword var" && clause != "" {
			return "syntax error: var declaration not allowed in " + clause + " initializer", true
		}
		if clause == "for" {
			return "syntax error: unexpected " + c.tok() + ", expected for loop condition", true
		}
		return "syntax error: unexpected " + c.tok() + ", expected expression", true
	})
	add(`^expected type, found .*$`, func(c *context, m []string) (string, bool) {
		if c.prevTok() == token.CHAN {
			return "syntax error: missing channel element type", true
		}
		if (c.tok() == "newline" || c.tok() == "EOF") && c.clause() == "type" {
			return "syntax error: unexpected " + c.tok() + " in type declaration", true
		}
		return "syntax error: unexpected " + c.tok() + ", expected type", true
	})
	add(`^expected ('chan'|channel type)$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + c.tok() + ", expected chan", true
	})
	add(`^expected selector or type assertion, found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + c.tok() + ", expected name or (", true
	})
	add(`^expected (.*), found .*$`, func(c *context, m []string) (string, bool) {
		return "syntax error: unexpected " + c.tok() + ", expected " + expectedName(m[1]), true
	})

	// --- go/types ---

	add(`^label (\S+) declared and not used$`, func(c *context, m []string) (string, bool) {
		return "label " + m[1] + " defined and not used", true
	})
	add(`^label (\S+) already declared`, func(c *context, m []string) (string, bool) {
		return "label " + m[1] + " already defined", true
	})
	add(`^label (\S+) not declared$`, func(c *context, m []string) (string, bool) {
		return "label " + m[1] + " not defined", true
	})
	add(`^continue not in for statement$`, func(c *context, m []string) (string, bool) {
		return "continue is not in a loop", true
	})
	add(`^break not in for, switch, or select statement$`, func(c *context, m []string) (string, bool) {
		return "break is not in a loop, switch, or select", true
	})
	add(`^goto (\S+) jumps over variable declaration at line (\d+)$`, func(c *context, m []string) (string, bool) {
		if name, line := c.declaredNameAt(m[2]); name != "" {
			return "goto " + m[1] + " jumps over declaration of " + name + " at " + line, true
		}
		return "goto " + m[1] + " jumps over declaration", true
	})
	add(`^(.*), but does have unexported (?:method|field) \S+\)$`, func(c *context, m []string) (string, bool) {
		return m[1] + ")", true
	})
	add(`^(.*), but does have unexported \S+$`, func(c *context, m []string) (string, bool) {
		return m[1], true
	})
	add(`^(.*), but does have method (\S+)\)$`, func(c *context, m []string) (string, bool) {
		// gc names the method without "method" (but keeps "field").
		return m[1] + ", but does have " + m[2] + ")", true
	})
	add(`^goto (\S+) jumps into block$`, func(c *context, m []string) (string, bool) {
		if line := c.blockOfLabel(m[1]); line > 0 {
			return "goto " + m[1] + " jumps into block starting at " + c.file + ":" + itoa(line), true
		}
		return "", false
	})
	add(`^invalid syntax tree: incorrect form of type switch guard$`, func(c *context, m []string) (string, bool) {
		if s := c.stmtText(); s != "" {
			return "syntax error: cannot use " + s + " as value", true
		}
		return "", false
	})
	add(`^(.*)\(cannot refer to unexported (?:method|field) (\S+)\)$`, func(c *context, m []string) (string, bool) {
		return m[1] + "(cannot refer to unexported field or method " + m[2] + ")", true
	})
	add(`^(.*)\(declared at (\S+)\)$`, func(c *context, m []string) (string, bool) {
		// gc reports positions relative to the file, not absolute paths.
		path := m[2]
		if i := strings.LastIndexByte(path, '/'); i >= 0 {
			path = path[i+1:]
		}
		return m[1] + "(declared at " + path + ")", path != m[2]
	})
}

// closer returns the closing token of the list kind context.
func closer(context string) string {
	if context == "composite literal" {
		return "}"
	}
	return ")"
}

// expectedName converts go/parser's description of the expected token into
// gc's: quoted tokens lose their quotes; 'IDENT' is a name.
func expectedName(s string) string {
	if s == "'IDENT'" {
		return "name"
	}
	return strings.Trim(s, "'")
}

// context provides the source around a diagnostic.
type context struct {
	file string
	src  []byte
	off  int
	toks []tok // scanned lazily
}

type tok struct {
	off int
	tok token.Token
	lit string
}

func newContext(filename string, src []byte, offset int) *context {
	if offset > len(src) {
		offset = -1
	}
	if i := strings.LastIndexAny(filename, `/\`); i >= 0 {
		filename = filename[i+1:]
	}
	return &context{file: filename, src: src, off: offset}
}

func (c *context) tokens() []tok {
	if c.toks == nil && c.src != nil {
		fset := token.NewFileSet()
		file := fset.AddFile("", -1, len(c.src))
		var s scanner.Scanner
		s.Init(file, c.src, nil, 0)
		for {
			pos, t, lit := s.Scan()
			c.toks = append(c.toks, tok{file.Offset(pos), t, lit})
			if t == token.EOF {
				break
			}
		}
	}
	return c.toks
}

// index returns the index of the token at (or first after) the diagnostic
// position, or -1.
func (c *context) index() int {
	if c.off < 0 {
		return -1
	}
	toks := c.tokens()
	for i, t := range toks {
		if t.off >= c.off {
			return i
		}
	}
	return -1
}

// tok returns gc's description of the token at the diagnostic position.
func (c *context) tok() string {
	i := c.index()
	if i < 0 {
		return "token"
	}
	t := c.tokens()[i]
	switch {
	case t.tok == token.EOF:
		return "EOF"
	case t.tok == token.SEMICOLON:
		if t.lit == ";" {
			return "semicolon"
		}
		if t.lit == "\n" && t.off < len(c.src) {
			return "newline"
		}
		return "EOF"
	case t.tok == token.COMMA:
		return "comma"
	case t.tok == token.IDENT:
		return "name " + t.lit
	case t.tok.IsLiteral():
		return "literal " + t.lit
	case t.tok.IsKeyword():
		return "keyword " + t.tok.String()
	}
	return t.tok.String()
}

// prevTok returns the token before the diagnostic position.
func (c *context) prevTok() token.Token {
	if i := c.index(); i > 0 {
		return c.tokens()[i-1].tok
	}
	return token.ILLEGAL
}

// clause returns the keyword (if, for, switch, select, type) of the
// statement or declaration whose header contains the diagnostic position:
// the nearest such keyword before it with no '{' or statement end between.
func (c *context) clause() string {
	i := c.index()
	if i < 0 {
		return ""
	}
	toks := c.tokens()
	for j := i - 1; j >= 0; j-- {
		switch toks[j].tok {
		case token.IF, token.FOR, token.SWITCH, token.SELECT, token.TYPE:
			return toks[j].tok.String()
		case token.LBRACE, token.RBRACE:
			return ""
		case token.SEMICOLON:
			// Header statements may contain semicolons (for init; cond;
			// post), but a newline ends the statement, unless it is the
			// one right before the error ("for x" + newline + "{").
			if toks[j].lit == "\n" && j != i-1 {
				return ""
			}
		}
	}
	return ""
}

// stmtText returns the source text of the simple statement starting at the
// diagnostic position, up to the '{' or ';' that ends it.
func (c *context) stmtText() string {
	i := c.index()
	if i < 0 {
		return ""
	}
	toks := c.tokens()
	for j := i; j < len(toks); j++ {
		if t := toks[j].tok; t == token.LBRACE || t == token.SEMICOLON || t == token.EOF {
			return strings.Join(strings.Fields(string(c.src[toks[i].off:toks[j].off])), " ")
		}
	}
	return ""
}

// rest returns the source from the diagnostic position on.
func (c *context) rest() string {
	if c.off < 0 || c.off > len(c.src) {
		return ""
	}
	return string(c.src[c.off:])
}

// newlineFollows reports whether a newline follows the diagnostic position
// (as opposed to the end of the file).
func (c *context) newlineFollows() bool {
	return c.off >= 0 && strings.IndexByte(c.rest(), '\n') >= 0
}

// declaredNameAt returns the name declared on the given (1-based) line,
// e.g. x in "x := 1" or "var x int", and "file:line" for that line, as gc
// reports positions.
func (c *context) declaredNameAt(lineStr string) (name, pos string) {
	line := 0
	for _, ch := range lineStr {
		line = line*10 + int(ch-'0')
	}
	toks := c.tokens()
	cur := 1
	lineStart := 0
	for i := 0; i < len(c.src) && cur < line; i++ {
		if c.src[i] == '\n' {
			cur++
			lineStart = i + 1
		}
	}
	for j, t := range toks {
		if t.off < lineStart {
			continue
		}
		if t.tok == token.VAR && j+1 < len(toks) && toks[j+1].tok == token.IDENT {
			name = toks[j+1].lit
		} else if t.tok == token.IDENT && j+1 < len(toks) && (toks[j+1].tok == token.DEFINE || toks[j+1].tok == token.COMMA) {
			name = t.lit
		}
		break
	}
	return name, c.file + ":" + lineStr
}

// RedundantLabelError reports whether msg, one of the diagnostics all, is
// go/types' "label L declared and not used" (in any wording) for a label
// that another diagnostic shows is referenced by an invalid break, continue
// or goto. gc counts such references as uses and reports only the invalid
// reference.
func RedundantLabelError(msg string, all []string) bool {
	m := unusedLabelRe.FindStringSubmatch(msg)
	if m == nil {
		return false
	}
	for _, other := range all {
		if other != msg && strings.Contains(other, "label "+m[1]) && !unusedLabelRe.MatchString(other) {
			return true
		}
	}
	return false
}

var unusedLabelRe = regexp.MustCompile(`^label (\S+) (?:declared|defined) and not used$`)

// IsRecoverableParseError reports whether the go/parser error msg is one
// after which gc still type-checks the package (because gc reports it from
// the type checker, or as a non-syntax error), so that the type errors gc
// would report alongside it are reported too.
func IsRecoverableParseError(msg string) bool {
	switch msg {
	case "expected at most 2 expressions",
		"middle index required in 3-index slice",
		"final index required in 3-index slice":
		return true
	}
	return false
}

// blockOfLabel returns the line of the '{' starting the innermost block that
// contains the definition of label name but not the diagnostic position, or 0.
func (c *context) blockOfLabel(name string) int {
	toks := c.tokens()
	if c.off < 0 {
		return 0
	}
	// Labels are function-scoped: search the top-level function body that
	// contains the goto.
	bodyStart, bodyEnd, depth := -1, -1, 0
	for _, t := range toks {
		switch t.tok {
		case token.LBRACE:
			if depth == 0 && t.off < c.off {
				bodyStart = t.off
			}
			depth++
		case token.RBRACE:
			depth--
			if depth == 0 && bodyStart >= 0 && t.off > c.off && bodyEnd < 0 {
				bodyEnd = t.off
			}
		}
	}
	labelOff := -1
	for j := 0; j+1 < len(toks); j++ {
		if toks[j].off <= bodyStart || (bodyEnd >= 0 && toks[j].off >= bodyEnd) {
			continue
		}
		if toks[j].tok == token.IDENT && toks[j].lit == name && toks[j+1].tok == token.COLON {
			labelOff = toks[j].off
			break
		}
	}
	if labelOff < 0 || c.off < 0 {
		return 0
	}
	// Find each block's extent (braced blocks, and the implicit blocks of
	// case and default clauses, which start at the keyword) and pick the
	// innermost one around the label that does not contain the goto.
	best := -1
	consider := func(start, end int) {
		if start < labelOff && labelOff < end && !(start < c.off && c.off < end) && start > best {
			best = start
		}
	}
	var stack []int     // offsets of open '{'
	clause := []int{-1} // per brace depth: offset of the open case clause
	for _, t := range toks {
		switch t.tok {
		case token.LBRACE:
			stack = append(stack, t.off)
			clause = append(clause, -1)
		case token.CASE, token.DEFAULT:
			d := len(clause) - 1
			if clause[d] >= 0 {
				consider(clause[d], t.off)
			}
			clause[d] = t.off
		case token.RBRACE:
			if len(stack) == 0 {
				continue
			}
			d := len(clause) - 1
			if clause[d] >= 0 {
				consider(clause[d], t.off)
			}
			clause = clause[:d]
			start := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			consider(start, t.off)
		}
	}
	if best < 0 {
		return 0
	}
	return 1 + strings.Count(string(c.src[:best]), "\n")
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}
