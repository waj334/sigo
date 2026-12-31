package scanner

// SetInsertSemi enables automatic semicolon insertion before the next newline
// or EOF, matching the lexical behavior of an identifier. Used by
// internal/go/parser when a Go keyword is parsed as a C-interop identifier
// (e.g. `a.type\n`, `var x C.chan\n`).
func (s *Scanner) SetInsertSemi() {
	s.insertSemi = true
}
