// Package tdfmt parses TableGen (.td) files and prints them in one canonical
// style, as gofmt does for Go; cmd/tablegen-fmt documents the style.
package tdfmt

import (
	"fmt"
	"strings"
)

// Format parses src and prints it in the canonical style. It fails on a syntax
// error, and, as a safety net, if the result does not hold the same tokens
// and comments as src (trailing commas aside).
func Format(src []byte) ([]byte, error) {
	text := strings.ReplaceAll(string(src), "\r\n", "\n")
	if i := strings.IndexByte(text, 0); i >= 0 {
		return nil, fmt.Errorf("NUL byte at offset %d", i)
	}
	f, err := Parse(text)
	if err != nil {
		return nil, err
	}
	p := &printer{}
	p.file(f)
	out := alignComments(p.buf.Bytes())
	if err := sameTokens(text, string(out)); err != nil {
		return nil, fmt.Errorf("internal error: formatting would change the file: %w", err)
	}
	return out, nil
}

// sameTokens reports whether a and b lex to the same tokens and comments,
// ignoring commas before a closing bracket.
func sameTokens(a, b string) error {
	ta, ca, err := significant(a)
	if err != nil {
		return err
	}
	tb, cb, err := significant(b)
	if err != nil {
		return fmt.Errorf("formatted output: %w", err)
	}
	for i := 0; i < len(ta) || i < len(tb); i++ {
		if i >= len(ta) || i >= len(tb) || ta[i].Kind != tb[i].Kind || ta[i].Text != tb[i].Text {
			at := ta[min(i, len(ta)-1)]
			return fmt.Errorf("token %d differs (input %d:%d %s)", i, at.Line, at.Col, at)
		}
	}
	if len(ca) != len(cb) {
		return fmt.Errorf("%d comments in, %d out", len(ca), len(cb))
	}
	for i := range ca {
		if ca[i] != cb[i] {
			return fmt.Errorf("comment %d differs: %q", i, ca[i])
		}
	}
	return nil
}

func significant(src string) ([]Token, []string, error) {
	all, err := Lex(src)
	if err != nil {
		return nil, nil, err
	}
	var toks []Token
	var comments []string
	for _, t := range all {
		if t.Kind == Comment {
			comments = append(comments, t.Text)
			continue
		}
		if t.Kind == Punct && strings.Contains("]})>", t.Text) && len(toks) > 0 && toks[len(toks)-1].is(",") {
			toks = toks[:len(toks)-1]
		}
		toks = append(toks, t)
	}
	return toks, comments, nil
}
