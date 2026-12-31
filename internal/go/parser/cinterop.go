package parser

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
)

// parseKeywordIdent consumes the current Go keyword token and returns it as an
// *ast.Ident. Used for C-interop selectors (C.select, pkt.type, C.chan) and
// keyed struct composite-literal fields (C.pkt{type: 1, default: true});
// internal/go/types restricts keyword accessors strictly to C packages and
// C-originated struct/union types.
func (p *parser) parseKeywordIdent() *ast.Ident {
	pos := p.pos
	name := p.tok.String()
	// Treat the keyword as an identifier for Go's automatic semicolon insertion
	// rule (e.g. `var x C.type\n` or `_ = pkt.default\n`).
	p.scanner.SetInsertSemi()
	p.next()
	return &ast.Ident{NamePos: pos, Name: name}
}

// peekIsColon reports whether the next non-comment token in the scanner stream
// is token.COLON without advancing p or retaining scanner errors.
func (p *parser) peekIsColon() bool {
	s := p.scanner
	errLen := len(p.errors)
	for {
		_, tok, _ := s.Scan()
		if tok == token.COMMENT {
			continue
		}
		p.errors = p.errors[:errLen]
		return tok == token.COLON
	}
}
