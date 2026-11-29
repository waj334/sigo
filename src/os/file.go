package os

import "io"

type iostream interface {
	io.Reader
	io.Writer
	io.StringWriter
}

var (
	Stdin  iostream
	Stdout iostream
	Stderr iostream

	// ErrDeadlineExceeded is returned for an expired deadline.
	ErrDeadlineExceeded error = errDeadlineExceeded{}
)

type errDeadlineExceeded struct{}

func (errDeadlineExceeded) Error() string   { return "i/o timeout" }
func (errDeadlineExceeded) Timeout() bool   { return true }
func (errDeadlineExceeded) Temporary() bool { return true }
