package fmt

// State represents the printer state passed to custom formatters. It
// provides access to the io.Writer interface plus information about the
// flags and options for the operand's format specifier.
type State interface {
	// Write is the function to call to emit formatted output to be printed.
	Write(b []byte) (n int, err error)
	// Width returns the value of the width option and whether it has been set.
	Width() (wid int, ok bool)
	// Precision returns the value of the precision option and whether it has
	// been set.
	Precision() (prec int, ok bool)
	// Flag reports whether the flag c, a character, has been set.
	Flag(c int) bool
}

// Formatter is implemented by any value that has a Format method. The
// implementation controls how State and rune are interpreted, and may call
// Sprint or Fprint(f) etc. to generate its output.
type Formatter interface {
	Format(f State, verb rune)
}

// fmtState is the State passed to a Formatter; it writes to the formatter's
// output.
type fmtState struct {
	f                 *formatter
	flags             string
	width, prec       int
	hasWidth, hasPrec bool
}

func (s *fmtState) Write(b []byte) (int, error) {
	n := s.f.n
	s.f.write(b)
	return s.f.n - n, s.f.err
}

func (s *fmtState) Width() (int, bool)     { return s.width, s.hasWidth }
func (s *fmtState) Precision() (int, bool) { return s.prec, s.hasPrec }
func (s *fmtState) Flag(c int) bool        { return containsByte(s.flags, byte(c)) }
