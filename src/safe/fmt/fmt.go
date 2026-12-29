//sigo:safe
package fmt

import (
	"mem"
	"safe/bytes"
	"safe/errors"
	"safe/io"
	"safe/strconv"
)

// Writer is a zero-allocation, zero-`any` typed formatter parameterized over
// any generic safe/io.Writer. Errors are sticky: once an error occurs,
// subsequent formatting calls are no-ops and Err() returns the first error.
type Writer[W io.Writer] struct {
	dst     W
	written int
	err     errors.Err
}

// NewWriter creates a typed formatter writing directly into dst.
//
//sigo:inline
func NewWriter[W io.Writer](dst W) Writer[W] {
	return Writer[W]{dst: dst}
}

// Written returns the total number of bytes written so far.
//
//sigo:ro
func (w *Writer[W]) Written() int {
	return w.written
}

// Err returns the first error encountered during formatting, or errors.OK.
//
//sigo:ro
func (w *Writer[W]) Err() errors.Err {
	return w.err
}

// Bytes writes a borrowed byte slice into w.
func (w *Writer[W]) Bytes(b mem.RefSlice[byte]) *Writer[W] {
	if w.err.Failed() || b.Len() == 0 {
		return w
	}
	n, err := io.WriteAll(w.dst, b)
	w.written += n
	if err.Failed() {
		w.err = err
	}
	return w
}

// Str writes a string into w with zero heap allocation.
func (w *Writer[W]) Str(s string) *Writer[W] {
	return w.Bytes(bytes.FromString(s))
}

// Byte writes a single byte into w.
func (w *Writer[W]) Byte(b byte) *Writer[W] {
	var buf [1]byte
	buf[0] = b
	return w.Bytes(mem.BorrowSlice(buf[:]))
}

// NL writes a single newline byte ('\n') into w.
func (w *Writer[W]) NL() *Writer[W] {
	return w.Byte('\n')
}

// Int writes v in base 10 into w.
func (w *Writer[W]) Int(v int64) *Writer[W] {
	if w.err.Failed() {
		return w
	}
	var buf [24]byte
	n, err := strconv.FormatInt(mem.BorrowSliceMut(buf[:]), v, 10)
	if err.Failed() {
		w.err = err
		return w
	}
	return w.Bytes(mem.BorrowSlice(buf[:n]))
}

// Uint writes v in base 10 into w.
func (w *Writer[W]) Uint(v uint64) *Writer[W] {
	if w.err.Failed() {
		return w
	}
	var buf [24]byte
	n, err := strconv.FormatUint(mem.BorrowSliceMut(buf[:]), v, 10)
	if err.Failed() {
		w.err = err
		return w
	}
	return w.Bytes(mem.BorrowSlice(buf[:n]))
}

// Hex writes v in lowercase hexadecimal into w (without "0x" prefix).
func (w *Writer[W]) Hex(v uint64) *Writer[W] {
	return w.HexPad(v, 1)
}

// HexPad writes v in lowercase hexadecimal zero-padded to at least width digits.
func (w *Writer[W]) HexPad(v uint64, width int) *Writer[W] {
	if w.err.Failed() {
		return w
	}
	var buf [16]byte
	n, err := strconv.FormatHex(mem.BorrowSliceMut(buf[:]), v, width, false)
	if err.Failed() {
		w.err = err
		return w
	}
	return w.Bytes(mem.BorrowSlice(buf[:n]))
}

// HexUpper writes v in uppercase hexadecimal zero-padded to at least width digits.
func (w *Writer[W]) HexUpper(v uint64, width int) *Writer[W] {
	if w.err.Failed() {
		return w
	}
	var buf [16]byte
	n, err := strconv.FormatHex(mem.BorrowSliceMut(buf[:]), v, width, true)
	if err.Failed() {
		w.err = err
		return w
	}
	return w.Bytes(mem.BorrowSlice(buf[:n]))
}

// Bool writes "true" or "false" into w.
func (w *Writer[W]) Bool(b bool) *Writer[W] {
	if b {
		return w.Str("true")
	}
	return w.Str("false")
}

// Float writes v with prec fixed fractional digits (0 <= prec <= 9) into w.
func (w *Writer[W]) Float(v float64, prec int) *Writer[W] {
	if w.err.Failed() {
		return w
	}
	var buf [32]byte
	n, err := strconv.FormatFloat(mem.BorrowSliceMut(buf[:]), v, prec)
	if err.Failed() {
		w.err = err
		return w
	}
	return w.Bytes(mem.BorrowSlice(buf[:n]))
}

// FormatInto formats directly into a caller-supplied mem.MutSlice[byte] with
// zero heap allocation, returning the number of bytes written and any error.
//
//sigo:trusted
func FormatInto(dst mem.MutSlice[byte], fn func(*Writer[*io.SliceWriter])) (int, errors.Err) {
	sw := io.NewSliceWriter(dst)
	w := NewWriter(&sw)
	fn(&w)
	return w.Written(), w.Err()
}
