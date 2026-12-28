//sigo:safe
package io

import (
	"mem"
	"safe/errors"
)

// Reader reads up to dst.Len() bytes into dst. Use as a generic type
// constraint (`func F[R io.Reader](r R)`) to avoid interface boxing.
type Reader interface {
	Read(dst mem.MutSlice[byte]) (int, errors.Err)
}

// Writer writes bytes from src. Use as a generic type constraint to avoid
// interface boxing.
type Writer interface {
	Write(src mem.RefSlice[byte]) (int, errors.Err)
}

// ByteWriter writes a single byte.
type ByteWriter interface {
	WriteByte(b byte) errors.Err
}

// ReadWriter groups Reader and Writer constraints.
type ReadWriter interface {
	Reader
	Writer
}

// WriteAll writes the entire contents of src to w, returning ErrShortWrite if
// w accepts zero bytes without reporting an error.
//
//sigo:inline
func WriteAll[W Writer](w W, src mem.RefSlice[byte]) (int, errors.Err) {
	total := 0
	for total < src.Len() {
		n, err := w.Write(src.Sub(total, src.Len()))
		total += n
		if err.Failed() {
			return total, err
		}
		if n == 0 {
			return total, errors.ErrShortWrite
		}
	}
	return total, errors.OK
}

// ReadFull reads exactly dst.Len() bytes from r into dst. Returns ErrEOF if
// zero bytes were read before EOF, or ErrUnexpectedEOF if EOF occurs midway.
func ReadFull[R Reader](r R, dst mem.MutSlice[byte]) (int, errors.Err) {
	total := 0
	for total < dst.Len() {
		n, err := r.Read(dst.Sub(total, dst.Len()))
		total += n
		if err.Failed() {
			if err.Is(errors.ErrEOF) {
				if total == 0 {
					return 0, errors.ErrEOF
				}
				return total, errors.ErrUnexpectedEOF
			}
			return total, err
		}
		if n == 0 {
			return total, errors.ErrUnexpectedEOF
		}
	}
	return total, errors.OK
}

// Copy copies from src to dst using caller-supplied scratch storage until src
// returns ErrEOF (which Copy treats as success and returns errors.OK).
func Copy[W Writer, R Reader](dst W, src R, scratch mem.MutSlice[byte]) (int, errors.Err) {
	if scratch.Len() == 0 {
		return 0, errors.ErrInvalidArg
	}
	total := 0
	for {
		nr, rerr := src.Read(scratch.Reborrow())
		if nr > 0 {
			nw, werr := WriteAll(dst, scratch.Ref().Sub(0, nr))
			total += nw
			if werr.Failed() {
				return total, werr
			}
		}
		if rerr.Failed() {
			if rerr.Is(errors.ErrEOF) {
				return total, errors.OK
			}
			return total, rerr
		}
		if nr == 0 {
			return total, errors.OK
		}
	}
}

// ReadAll reads from src until ErrEOF using caller-supplied scratch storage,
// appending all read bytes into out.
func ReadAll[R Reader](src R, out *mem.Slice[byte], scratch mem.MutSlice[byte]) (int, errors.Err) {
	if out == nil || scratch.Len() == 0 {
		return 0, errors.ErrInvalidArg
	}
	total := 0
	for {
		nr, rerr := src.Read(scratch.Reborrow())
		for i := 0; i < nr; i++ {
			out.Append(scratch.At(i))
		}
		total += nr
		if rerr.Failed() {
			if rerr.Is(errors.ErrEOF) {
				return total, errors.OK
			}
			return total, rerr
		}
		if nr == 0 {
			return total, errors.OK
		}
	}
}

// --------------------------------------------------------------------------
// Zero-allocation slice-backed Reader & Writer adapters
// --------------------------------------------------------------------------

// SliceReader reads sequentially from a borrowed mem.RefSlice[byte].
type SliceReader struct {
	src mem.RefSlice[byte]
	pos int
}

// NewSliceReader creates a SliceReader positioned at the start of src.
//
//sigo:inline
//sigo:lifetime src
func NewSliceReader(src mem.RefSlice[byte]) SliceReader {
	return SliceReader{src: src}
}

// Read copies up to dst.Len() remaining bytes into dst.
func (r *SliceReader) Read(dst mem.MutSlice[byte]) (int, errors.Err) {
	rem := r.src.Len() - r.pos
	if rem <= 0 {
		return 0, errors.ErrEOF
	}
	n := dst.Len()
	if n > rem {
		n = rem
	}
	for i := 0; i < n; i++ {
		dst.Set(i, r.src.At(r.pos+i))
	}
	r.pos += n
	return n, errors.OK
}

// Remaining returns the number of unread bytes.
//
//sigo:ro
func (r *SliceReader) Remaining() int {
	return r.src.Len() - r.pos
}

// Reset rewinds r to the start of its slice.
func (r *SliceReader) Reset() {
	r.pos = 0
}

// SliceWriter writes sequentially into a caller-owned mem.MutSlice[byte]
// without ever allocating or exceeding its capacity.
type SliceWriter struct {
	dst mem.MutSlice[byte]
	pos int
}

// NewSliceWriter creates a SliceWriter backed by dst.
//
//sigo:inline
//sigo:lifetime dst
func NewSliceWriter(dst mem.MutSlice[byte]) SliceWriter {
	return SliceWriter{dst: dst}
}

// Write appends as many bytes from src as fit into dst, returning
// ErrShortBuffer if dst did not have room for all of src.
func (w *SliceWriter) Write(src mem.RefSlice[byte]) (int, errors.Err) {
	rem := w.dst.Len() - w.pos
	n := src.Len()
	err := errors.OK
	if n > rem {
		n = rem
		err = errors.ErrShortBuffer
	}
	for i := 0; i < n; i++ {
		w.dst.Set(w.pos+i, src.At(i))
	}
	w.pos += n
	return n, err
}

// WriteByte appends a single byte into dst, returning ErrShortBuffer if full.
func (w *SliceWriter) WriteByte(b byte) errors.Err {
	if w.pos >= w.dst.Len() {
		return errors.ErrShortBuffer
	}
	w.dst.Set(w.pos, b)
	w.pos++
	return errors.OK
}

// Written returns the number of bytes written so far.
//
//sigo:ro
func (w *SliceWriter) Written() int {
	return w.pos
}

// Cap returns the total capacity of w's backing buffer.
//
//sigo:ro
func (w *SliceWriter) Cap() int {
	return w.dst.Len()
}

// Bytes returns a read-only borrow of the written prefix.
//
//sigo:ro
//sigo:lifetime w
func (w *SliceWriter) Bytes() mem.RefSlice[byte] {
	return w.dst.Ref().Sub(0, w.pos)
}

// Reset clears the write cursor back to 0.
func (w *SliceWriter) Reset() {
	w.pos = 0
}

// LimitReader wraps a generic Reader R and caps total bytes read at N.
type LimitReader[R Reader] struct {
	r R
	n int
}

// NewLimitReader constructs a LimitReader capping reads from r at n bytes.
func NewLimitReader[R Reader](r R, n int) LimitReader[R] {
	if n < 0 {
		n = 0
	}
	return LimitReader[R]{r: r, n: n}
}

// Read reads at most min(dst.Len(), remaining) bytes from the inner reader.
func (l *LimitReader[R]) Read(dst mem.MutSlice[byte]) (int, errors.Err) {
	if l.n <= 0 {
		return 0, errors.ErrEOF
	}
	limit := dst.Len()
	if limit > l.n {
		limit = l.n
	}
	n, err := l.r.Read(dst.Sub(0, limit))
	l.n -= n
	return n, err
}

// Discard is a zero-cost Writer that succeeds without storing anything.
type Discard struct{}

func (Discard) Write(src mem.RefSlice[byte]) (int, errors.Err) {
	return src.Len(), errors.OK
}

func (Discard) WriteByte(b byte) errors.Err {
	return errors.OK
}
