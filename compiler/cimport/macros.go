package cimport

import (
	"strconv"
	"strings"
	"unicode"
)

// rawMacro represents an object-like `#define NAME VALUE` parsed from `clang -dM -E`.
type rawMacro struct {
	name string
	val  string
}

// extractMacroConstants parses `clang -dM -E` output and evaluates all
// object-like `#define` macros that resolve to integer, unsigned, float, or
// string constants. Macros referencing earlier/later macros are resolved over
// multiple passes.
func extractMacroConstants(macroDump string, skipNames map[string]bool) []CConstDecl {
	var macros []rawMacro
	for _, line := range strings.Split(macroDump, "\n") {
		if !strings.HasPrefix(line, "#define ") {
			continue
		}
		rest := line[len("#define "):]
		// Extract macro name up to first whitespace or '('.
		i := 0
		for i < len(rest) && isIdentChar(rest[i]) {
			i++
		}
		if i == 0 || i >= len(rest) {
			continue
		}
		// Function-like macro `#define FOO(x) ...` — skip.
		if rest[i] == '(' {
			continue
		}
		name := rest[:i]
		// Skip internal compiler/libc predefined macros (`__STDC__`, `_LP64`, etc.).
		if strings.HasPrefix(name, "__") || skipNames[name] {
			continue
		}
		val := strings.TrimSpace(rest[i:])
		if val == "" {
			continue
		}
		macros = append(macros, rawMacro{name: name, val: val})
	}

	resolved := make(map[string]CConstDecl, len(macros))
	// Multi-pass resolution handles `#define B (A + 1)` regardless of dump order.
	for pass := 0; pass < 6; pass++ {
		progressed := false
		for _, m := range macros {
			if _, ok := resolved[m.name]; ok {
				continue
			}
			if c, ok := evalCMacroValue(m.name, m.val, resolved); ok {
				resolved[m.name] = c
				progressed = true
			}
		}
		if !progressed {
			break
		}
	}

	out := make([]CConstDecl, 0, len(resolved))
	for _, m := range macros {
		if c, ok := resolved[m.name]; ok {
			out = append(out, c)
		}
	}
	return out
}

func isIdentChar(b byte) bool {
	return b == '_' || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

// evalCMacroValue evaluates a C constant macro expression into a typed CConstDecl.
func evalCMacroValue(name, raw string, env map[string]CConstDecl) (CConstDecl, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return CConstDecl{}, false
	}

	// Fast path: C string literal (including adjacent string concatenation `"a" "b"`).
	if s[0] == '"' {
		if str, ok := evalCStringConcat(s); ok {
			return CConstDecl{Name: name, Kind: ConstString, StrVal: str}, true
		}
		return CConstDecl{}, false
	}

	// Numeric / character / arithmetic constant expression.
	p := &cExprParser{src: s, env: env}
	val, ok := p.parseTernary()
	if !ok {
		return CConstDecl{}, false
	}
	p.skipWS()
	if p.pos != len(p.src) {
		return CConstDecl{}, false
	}
	val.Name = name
	return val, true
}

func evalCStringConcat(s string) (string, bool) {
	var b strings.Builder
	i := 0
	count := 0
	for i < len(s) {
		for i < len(s) && unicode.IsSpace(rune(s[i])) {
			i++
		}
		if i >= len(s) {
			break
		}
		if s[i] != '"' {
			return "", false
		}
		start := i
		i++
		for i < len(s) && s[i] != '"' {
			if s[i] == '\\' && i+1 < len(s) {
				i += 2
				continue
			}
			i++
		}
		if i >= len(s) || s[i] != '"' {
			return "", false
		}
		i++
		unq, err := strconv.Unquote(s[start:i])
		if err != nil {
			return "", false
		}
		b.WriteString(unq)
		count++
	}
	return b.String(), count > 0
}

type cExprParser struct {
	src string
	pos int
	env map[string]CConstDecl
}

func (p *cExprParser) skipWS() {
	for p.pos < len(p.src) && unicode.IsSpace(rune(p.src[p.pos])) {
		p.pos++
	}
}

func (p *cExprParser) match(tok string) bool {
	p.skipWS()
	if strings.HasPrefix(p.src[p.pos:], tok) {
		// Avoid matching '<<' as '<' or '==' as '=' or '&&' as '&' or '||' as '|'.
		if len(tok) == 1 && p.pos+1 < len(p.src) {
			next := p.src[p.pos+1]
			switch tok[0] {
			case '<':
				if next == '<' || next == '=' {
					return false
				}
			case '>':
				if next == '>' || next == '=' {
					return false
				}
			case '&':
				if next == '&' {
					return false
				}
			case '|':
				if next == '|' {
					return false
				}
			case '=':
				if next == '=' {
					return false
				}
			case '!':
				if next == '=' {
					return false
				}
			}
		}
		p.pos += len(tok)
		return true
	}
	return false
}

func (p *cExprParser) parseTernary() (CConstDecl, bool) {
	cond, ok := p.parseLogicalOr()
	if !ok {
		return CConstDecl{}, false
	}
	if !p.match("?") {
		return cond, true
	}
	thenVal, ok := p.parseTernary()
	if !ok || !p.match(":") {
		return CConstDecl{}, false
	}
	elseVal, ok := p.parseTernary()
	if !ok {
		return CConstDecl{}, false
	}
	if isTruthy(cond) {
		return thenVal, true
	}
	return elseVal, true
}

func (p *cExprParser) parseLogicalOr() (CConstDecl, bool) {
	lhs, ok := p.parseLogicalAnd()
	if !ok {
		return CConstDecl{}, false
	}
	for p.match("||") {
		rhs, ok := p.parseLogicalAnd()
		if !ok {
			return CConstDecl{}, false
		}
		if isTruthy(lhs) || isTruthy(rhs) {
			lhs = CConstDecl{Kind: ConstInt, IntVal: 1}
		} else {
			lhs = CConstDecl{Kind: ConstInt, IntVal: 0}
		}
	}
	return lhs, true
}

func (p *cExprParser) parseLogicalAnd() (CConstDecl, bool) {
	lhs, ok := p.parseBitOr()
	if !ok {
		return CConstDecl{}, false
	}
	for p.match("&&") {
		rhs, ok := p.parseBitOr()
		if !ok {
			return CConstDecl{}, false
		}
		if isTruthy(lhs) && isTruthy(rhs) {
			lhs = CConstDecl{Kind: ConstInt, IntVal: 1}
		} else {
			lhs = CConstDecl{Kind: ConstInt, IntVal: 0}
		}
	}
	return lhs, true
}

func (p *cExprParser) parseBitOr() (CConstDecl, bool) {
	lhs, ok := p.parseBitXor()
	if !ok {
		return CConstDecl{}, false
	}
	for p.match("|") {
		rhs, ok := p.parseBitXor()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalIntBinOp("|", lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
	return lhs, true
}

func (p *cExprParser) parseBitXor() (CConstDecl, bool) {
	lhs, ok := p.parseBitAnd()
	if !ok {
		return CConstDecl{}, false
	}
	for p.match("^") {
		rhs, ok := p.parseBitAnd()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalIntBinOp("^", lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
	return lhs, true
}

func (p *cExprParser) parseBitAnd() (CConstDecl, bool) {
	lhs, ok := p.parseEquality()
	if !ok {
		return CConstDecl{}, false
	}
	for p.match("&") {
		rhs, ok := p.parseEquality()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalIntBinOp("&", lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
	return lhs, true
}

func (p *cExprParser) parseEquality() (CConstDecl, bool) {
	lhs, ok := p.parseRelational()
	if !ok {
		return CConstDecl{}, false
	}
	for {
		var op string
		switch {
		case p.match("=="):
			op = "=="
		case p.match("!="):
			op = "!="
		default:
			return lhs, true
		}
		rhs, ok := p.parseRelational()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalCompareOp(op, lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
}

func (p *cExprParser) parseRelational() (CConstDecl, bool) {
	lhs, ok := p.parseShift()
	if !ok {
		return CConstDecl{}, false
	}
	for {
		var op string
		switch {
		case p.match("<="):
			op = "<="
		case p.match(">="):
			op = ">="
		case p.match("<"):
			op = "<"
		case p.match(">"):
			op = ">"
		default:
			return lhs, true
		}
		rhs, ok := p.parseShift()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalCompareOp(op, lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
}

func (p *cExprParser) parseShift() (CConstDecl, bool) {
	lhs, ok := p.parseAdd()
	if !ok {
		return CConstDecl{}, false
	}
	for {
		var op string
		switch {
		case p.match("<<"):
			op = "<<"
		case p.match(">>"):
			op = ">>"
		default:
			return lhs, true
		}
		rhs, ok := p.parseAdd()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalIntBinOp(op, lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
}

func (p *cExprParser) parseAdd() (CConstDecl, bool) {
	lhs, ok := p.parseMul()
	if !ok {
		return CConstDecl{}, false
	}
	for {
		var op string
		switch {
		case p.match("+"):
			op = "+"
		case p.match("-"):
			op = "-"
		default:
			return lhs, true
		}
		rhs, ok := p.parseMul()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalArithBinOp(op, lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
}

func (p *cExprParser) parseMul() (CConstDecl, bool) {
	lhs, ok := p.parseUnary()
	if !ok {
		return CConstDecl{}, false
	}
	for {
		var op string
		switch {
		case p.match("*"):
			op = "*"
		case p.match("/"):
			op = "/"
		case p.match("%"):
			op = "%"
		default:
			return lhs, true
		}
		rhs, ok := p.parseUnary()
		if !ok {
			return CConstDecl{}, false
		}
		lhs, ok = evalArithBinOp(op, lhs, rhs)
		if !ok {
			return CConstDecl{}, false
		}
	}
}

func (p *cExprParser) parseUnary() (CConstDecl, bool) {
	p.skipWS()
	if p.pos >= len(p.src) {
		return CConstDecl{}, false
	}
	switch {
	case p.match("+"):
		return p.parseUnary()
	case p.match("-"):
		v, ok := p.parseUnary()
		if !ok {
			return CConstDecl{}, false
		}
		switch v.Kind {
		case ConstInt:
			return CConstDecl{Kind: ConstInt, IntVal: -v.IntVal}, true
		case ConstUint:
			return CConstDecl{Kind: ConstInt, IntVal: -int64(v.UintVal)}, true
		case ConstFloat:
			return CConstDecl{Kind: ConstFloat, FloatVal: -v.FloatVal}, true
		default:
			return CConstDecl{}, false
		}
	case p.match("~"):
		v, ok := p.parseUnary()
		if !ok {
			return CConstDecl{}, false
		}
		switch v.Kind {
		case ConstInt:
			return CConstDecl{Kind: ConstInt, IntVal: ^v.IntVal}, true
		case ConstUint:
			return CConstDecl{Kind: ConstUint, UintVal: ^v.UintVal}, true
		default:
			return CConstDecl{}, false
		}
	case p.match("!"):
		v, ok := p.parseUnary()
		if !ok {
			return CConstDecl{}, false
		}
		if isTruthy(v) {
			return CConstDecl{Kind: ConstInt, IntVal: 0}, true
		}
		return CConstDecl{Kind: ConstInt, IntVal: 1}, true
	}

	// Check for C-style scalar type cast: `(uint32_t)0x10`, `(unsigned long)1`.
	if p.src[p.pos] == '(' {
		saved := p.pos
		if castUnsigned, castOK := p.tryParseScalarCast(); castOK {
			v, ok := p.parseUnary()
			if ok {
				if castUnsigned && v.Kind == ConstInt {
					return CConstDecl{Kind: ConstUint, UintVal: uint64(v.IntVal)}, true
				}
				return v, true
			}
		}
		p.pos = saved
	}

	return p.parsePrimary()
}

func (p *cExprParser) tryParseScalarCast() (isUnsigned bool, ok bool) {
	if p.pos >= len(p.src) || p.src[p.pos] != '(' {
		return false, false
	}
	closeIdx := strings.IndexByte(p.src[p.pos+1:], ')')
	if closeIdx < 0 {
		return false, false
	}
	inner := strings.TrimSpace(p.src[p.pos+1 : p.pos+1+closeIdx])
	if inner == "" {
		return false, false
	}
	// Reject expressions with operators/digits inside parens (not a type name).
	words := strings.Fields(inner)
	for _, w := range words {
		switch w {
		case "signed", "unsigned", "char", "short", "int", "long", "float", "double", "const", "volatile",
			"int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
			"size_t", "ssize_t", "uintptr_t", "intptr_t", "u8_t", "u16_t", "u32_t", "s8_t", "s16_t", "s32_t":
			if w == "unsigned" || strings.HasPrefix(w, "uint") || strings.HasPrefix(w, "u8") ||
				strings.HasPrefix(w, "u16") || strings.HasPrefix(w, "u32") || w == "size_t" {
				isUnsigned = true
			}
		default:
			return false, false
		}
	}
	p.pos = p.pos + 1 + closeIdx + 1
	return isUnsigned, true
}

func (p *cExprParser) parsePrimary() (CConstDecl, bool) {
	p.skipWS()
	if p.pos >= len(p.src) {
		return CConstDecl{}, false
	}
	ch := p.src[p.pos]
	if ch == '(' {
		p.pos++
		v, ok := p.parseTernary()
		if !ok || !p.match(")") {
			return CConstDecl{}, false
		}
		return v, true
	}
	if ch == '\'' {
		return p.parseCharLit()
	}
	if (ch >= '0' && ch <= '9') || (ch == '.' && p.pos+1 < len(p.src) && p.src[p.pos+1] >= '0' && p.src[p.pos+1] <= '9') {
		return p.parseNumber()
	}
	if ch == '_' || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') {
		start := p.pos
		for p.pos < len(p.src) && isIdentChar(p.src[p.pos]) {
			p.pos++
		}
		ident := p.src[start:p.pos]
		if v, ok := p.env[ident]; ok && v.Kind != ConstString {
			return v, true
		}
		return CConstDecl{}, false
	}
	return CConstDecl{}, false
}

func (p *cExprParser) parseCharLit() (CConstDecl, bool) {
	start := p.pos
	p.pos++ // skip opening '
	for p.pos < len(p.src) && p.src[p.pos] != '\'' {
		if p.src[p.pos] == '\\' && p.pos+1 < len(p.src) {
			p.pos += 2
			continue
		}
		p.pos++
	}
	if p.pos >= len(p.src) {
		return CConstDecl{}, false
	}
	p.pos++ // skip closing '
	raw := p.src[start:p.pos]
	val, _, _, err := strconv.UnquoteChar(raw[1:len(raw)-1], '\'')
	if err != nil {
		return CConstDecl{}, false
	}
	return CConstDecl{Kind: ConstInt, IntVal: int64(val)}, true
}

func (p *cExprParser) parseNumber() (CConstDecl, bool) {
	start := p.pos
	isHex := false
	isFloat := false
	if strings.HasPrefix(p.src[p.pos:], "0x") || strings.HasPrefix(p.src[p.pos:], "0X") {
		isHex = true
		p.pos += 2
		for p.pos < len(p.src) && isHexDigit(p.src[p.pos]) {
			p.pos++
		}
	} else if strings.HasPrefix(p.src[p.pos:], "0b") || strings.HasPrefix(p.src[p.pos:], "0B") {
		p.pos += 2
		for p.pos < len(p.src) && (p.src[p.pos] == '0' || p.src[p.pos] == '1') {
			p.pos++
		}
	} else {
		for p.pos < len(p.src) && p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
			p.pos++
		}
		if p.pos < len(p.src) && p.src[p.pos] == '.' {
			isFloat = true
			p.pos++
			for p.pos < len(p.src) && p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
				p.pos++
			}
		}
		if p.pos < len(p.src) && (p.src[p.pos] == 'e' || p.src[p.pos] == 'E') {
			isFloat = true
			p.pos++
			if p.pos < len(p.src) && (p.src[p.pos] == '+' || p.src[p.pos] == '-') {
				p.pos++
			}
			for p.pos < len(p.src) && p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
				p.pos++
			}
		}
	}

	numStr := p.src[start:p.pos]
	// Consume C numeric suffixes (u, U, l, L, f, F).
	sufStart := p.pos
	for p.pos < len(p.src) {
		switch p.src[p.pos] {
		case 'u', 'U', 'l', 'L', 'f', 'F':
			p.pos++
		default:
			goto doneSuf
		}
	}
doneSuf:
	suf := strings.ToLower(p.src[sufStart:p.pos])

	if isFloat || (!isHex && strings.Contains(suf, "f")) {
		fv, err := strconv.ParseFloat(numStr, 64)
		if err != nil {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstFloat, FloatVal: fv}, true
	}

	isUnsigned := strings.Contains(suf, "u")
	if isUnsigned {
		uv, err := strconv.ParseUint(numStr, 0, 64)
		if err != nil {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstUint, UintVal: uv}, true
	}
	if iv, err := strconv.ParseInt(numStr, 0, 64); err == nil {
		return CConstDecl{Kind: ConstInt, IntVal: iv}, true
	}
	if uv, err := strconv.ParseUint(numStr, 0, 64); err == nil {
		return CConstDecl{Kind: ConstUint, UintVal: uv}, true
	}
	return CConstDecl{}, false
}

func isHexDigit(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F')
}

func isTruthy(v CConstDecl) bool {
	switch v.Kind {
	case ConstInt:
		return v.IntVal != 0
	case ConstUint:
		return v.UintVal != 0
	case ConstFloat:
		return v.FloatVal != 0
	default:
		return false
	}
}

func evalIntBinOp(op string, a, b CConstDecl) (CConstDecl, bool) {
	if a.Kind == ConstFloat || b.Kind == ConstFloat || a.Kind == ConstString || b.Kind == ConstString {
		return CConstDecl{}, false
	}
	if a.Kind == ConstUint || b.Kind == ConstUint {
		ua := toUint(a)
		ub := toUint(b)
		switch op {
		case "|":
			return CConstDecl{Kind: ConstUint, UintVal: ua | ub}, true
		case "^":
			return CConstDecl{Kind: ConstUint, UintVal: ua ^ ub}, true
		case "&":
			return CConstDecl{Kind: ConstUint, UintVal: ua & ub}, true
		case "<<":
			return CConstDecl{Kind: ConstUint, UintVal: ua << ub}, true
		case ">>":
			return CConstDecl{Kind: ConstUint, UintVal: ua >> ub}, true
		}
		return CConstDecl{}, false
	}
	ia, ib := a.IntVal, b.IntVal
	switch op {
	case "|":
		return CConstDecl{Kind: ConstInt, IntVal: ia | ib}, true
	case "^":
		return CConstDecl{Kind: ConstInt, IntVal: ia ^ ib}, true
	case "&":
		return CConstDecl{Kind: ConstInt, IntVal: ia & ib}, true
	case "<<":
		if ib < 0 {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstInt, IntVal: ia << uint(ib)}, true
	case ">>":
		if ib < 0 {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstInt, IntVal: ia >> uint(ib)}, true
	}
	return CConstDecl{}, false
}

func evalArithBinOp(op string, a, b CConstDecl) (CConstDecl, bool) {
	if a.Kind == ConstString || b.Kind == ConstString {
		return CConstDecl{}, false
	}
	if a.Kind == ConstFloat || b.Kind == ConstFloat {
		fa, fb := toFloat(a), toFloat(b)
		switch op {
		case "+":
			return CConstDecl{Kind: ConstFloat, FloatVal: fa + fb}, true
		case "-":
			return CConstDecl{Kind: ConstFloat, FloatVal: fa - fb}, true
		case "*":
			return CConstDecl{Kind: ConstFloat, FloatVal: fa * fb}, true
		case "/":
			if fb == 0 {
				return CConstDecl{}, false
			}
			return CConstDecl{Kind: ConstFloat, FloatVal: fa / fb}, true
		default:
			return CConstDecl{}, false
		}
	}
	if a.Kind == ConstUint || b.Kind == ConstUint {
		ua, ub := toUint(a), toUint(b)
		switch op {
		case "+":
			return CConstDecl{Kind: ConstUint, UintVal: ua + ub}, true
		case "-":
			return CConstDecl{Kind: ConstUint, UintVal: ua - ub}, true
		case "*":
			return CConstDecl{Kind: ConstUint, UintVal: ua * ub}, true
		case "/":
			if ub == 0 {
				return CConstDecl{}, false
			}
			return CConstDecl{Kind: ConstUint, UintVal: ua / ub}, true
		case "%":
			if ub == 0 {
				return CConstDecl{}, false
			}
			return CConstDecl{Kind: ConstUint, UintVal: ua % ub}, true
		}
		return CConstDecl{}, false
	}
	ia, ib := a.IntVal, b.IntVal
	switch op {
	case "+":
		return CConstDecl{Kind: ConstInt, IntVal: ia + ib}, true
	case "-":
		return CConstDecl{Kind: ConstInt, IntVal: ia - ib}, true
	case "*":
		return CConstDecl{Kind: ConstInt, IntVal: ia * ib}, true
	case "/":
		if ib == 0 {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstInt, IntVal: ia / ib}, true
	case "%":
		if ib == 0 {
			return CConstDecl{}, false
		}
		return CConstDecl{Kind: ConstInt, IntVal: ia % ib}, true
	}
	return CConstDecl{}, false
}

func evalCompareOp(op string, a, b CConstDecl) (CConstDecl, bool) {
	if a.Kind == ConstString || b.Kind == ConstString {
		return CConstDecl{}, false
	}
	var res bool
	if a.Kind == ConstFloat || b.Kind == ConstFloat {
		fa, fb := toFloat(a), toFloat(b)
		switch op {
		case "==":
			res = fa == fb
		case "!=":
			res = fa != fb
		case "<":
			res = fa < fb
		case "<=":
			res = fa <= fb
		case ">":
			res = fa > fb
		case ">=":
			res = fa >= fb
		}
	} else if a.Kind == ConstUint || b.Kind == ConstUint {
		ua, ub := toUint(a), toUint(b)
		switch op {
		case "==":
			res = ua == ub
		case "!=":
			res = ua != ub
		case "<":
			res = ua < ub
		case "<=":
			res = ua <= ub
		case ">":
			res = ua > ub
		case ">=":
			res = ua >= ub
		}
	} else {
		ia, ib := a.IntVal, b.IntVal
		switch op {
		case "==":
			res = ia == ib
		case "!=":
			res = ia != ib
		case "<":
			res = ia < ib
		case "<=":
			res = ia <= ib
		case ">":
			res = ia > ib
		case ">=":
			res = ia >= ib
		}
	}
	if res {
		return CConstDecl{Kind: ConstInt, IntVal: 1}, true
	}
	return CConstDecl{Kind: ConstInt, IntVal: 0}, true
}

func toUint(v CConstDecl) uint64 {
	if v.Kind == ConstUint {
		return v.UintVal
	}
	return uint64(v.IntVal)
}

func toFloat(v CConstDecl) float64 {
	switch v.Kind {
	case ConstFloat:
		return v.FloatVal
	case ConstUint:
		return float64(v.UintVal)
	default:
		return float64(v.IntVal)
	}
}
