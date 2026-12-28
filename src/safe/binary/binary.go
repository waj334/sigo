//sigo:safe
package binary

import (
	"mem"
	"safe/errors"
)

// --------------------------------------------------------------------------
// Direct little-endian / big-endian helpers over mem.RefSlice & mem.MutSlice
// --------------------------------------------------------------------------

func LEUint16(b mem.RefSlice[byte]) (uint16, errors.Err) {
	if b.Len() < 2 {
		return 0, errors.ErrShortBuffer
	}
	return uint16(b.At(0)) | uint16(b.At(1))<<8, errors.OK
}

func LEUint32(b mem.RefSlice[byte]) (uint32, errors.Err) {
	if b.Len() < 4 {
		return 0, errors.ErrShortBuffer
	}
	return uint32(b.At(0)) | uint32(b.At(1))<<8 | uint32(b.At(2))<<16 | uint32(b.At(3))<<24, errors.OK
}

func LEUint64(b mem.RefSlice[byte]) (uint64, errors.Err) {
	if b.Len() < 8 {
		return 0, errors.ErrShortBuffer
	}
	return uint64(b.At(0)) |
		uint64(b.At(1))<<8 |
		uint64(b.At(2))<<16 |
		uint64(b.At(3))<<24 |
		uint64(b.At(4))<<32 |
		uint64(b.At(5))<<40 |
		uint64(b.At(6))<<48 |
		uint64(b.At(7))<<56, errors.OK
}

func PutLEUint16(dst mem.MutSlice[byte], v uint16) errors.Err {
	if dst.Len() < 2 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v))
	dst.Set(1, byte(v>>8))
	return errors.OK
}

func PutLEUint32(dst mem.MutSlice[byte], v uint32) errors.Err {
	if dst.Len() < 4 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v))
	dst.Set(1, byte(v>>8))
	dst.Set(2, byte(v>>16))
	dst.Set(3, byte(v>>24))
	return errors.OK
}

func PutLEUint64(dst mem.MutSlice[byte], v uint64) errors.Err {
	if dst.Len() < 8 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v))
	dst.Set(1, byte(v>>8))
	dst.Set(2, byte(v>>16))
	dst.Set(3, byte(v>>24))
	dst.Set(4, byte(v>>32))
	dst.Set(5, byte(v>>40))
	dst.Set(6, byte(v>>48))
	dst.Set(7, byte(v>>56))
	return errors.OK
}

func BEUint16(b mem.RefSlice[byte]) (uint16, errors.Err) {
	if b.Len() < 2 {
		return 0, errors.ErrShortBuffer
	}
	return uint16(b.At(1)) | uint16(b.At(0))<<8, errors.OK
}

func BEUint32(b mem.RefSlice[byte]) (uint32, errors.Err) {
	if b.Len() < 4 {
		return 0, errors.ErrShortBuffer
	}
	return uint32(b.At(3)) | uint32(b.At(2))<<8 | uint32(b.At(1))<<16 | uint32(b.At(0))<<24, errors.OK
}

func BEUint64(b mem.RefSlice[byte]) (uint64, errors.Err) {
	if b.Len() < 8 {
		return 0, errors.ErrShortBuffer
	}
	return uint64(b.At(7)) |
		uint64(b.At(6))<<8 |
		uint64(b.At(5))<<16 |
		uint64(b.At(4))<<24 |
		uint64(b.At(3))<<32 |
		uint64(b.At(2))<<40 |
		uint64(b.At(1))<<48 |
		uint64(b.At(0))<<56, errors.OK
}

func PutBEUint16(dst mem.MutSlice[byte], v uint16) errors.Err {
	if dst.Len() < 2 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v>>8))
	dst.Set(1, byte(v))
	return errors.OK
}

func PutBEUint32(dst mem.MutSlice[byte], v uint32) errors.Err {
	if dst.Len() < 4 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v>>24))
	dst.Set(1, byte(v>>16))
	dst.Set(2, byte(v>>8))
	dst.Set(3, byte(v))
	return errors.OK
}

func PutBEUint64(dst mem.MutSlice[byte], v uint64) errors.Err {
	if dst.Len() < 8 {
		return errors.ErrShortBuffer
	}
	dst.Set(0, byte(v>>56))
	dst.Set(1, byte(v>>48))
	dst.Set(2, byte(v>>40))
	dst.Set(3, byte(v>>32))
	dst.Set(4, byte(v>>24))
	dst.Set(5, byte(v>>16))
	dst.Set(6, byte(v>>8))
	dst.Set(7, byte(v))
	return errors.OK
}

// --------------------------------------------------------------------------
// Zero-allocation sticky-error binary cursor Reader & Writer
// --------------------------------------------------------------------------

// Reader decodes packed fields sequentially from a borrowed mem.RefSlice[byte].
type Reader struct {
	src mem.RefSlice[byte]
	pos int
	err errors.Err
}

// NewReader creates a binary Reader starting at byte 0 of src.
//
//sigo:inline
//sigo:lifetime src
func NewReader(src mem.RefSlice[byte]) Reader {
	return Reader{src: src}
}

// Err returns the first decode error encountered, or errors.OK.
//
//sigo:ro
func (r *Reader) Err() errors.Err { return r.err }

// Remaining returns the number of unread bytes.
//
//sigo:ro
func (r *Reader) Remaining() int { return r.src.Len() - r.pos }

func (r *Reader) U8() byte {
	if r.err.Failed() {
		return 0
	}
	if r.pos+1 > r.src.Len() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	v := r.src.At(r.pos)
	r.pos++
	return v
}

func (r *Reader) U16LE() uint16 {
	if r.err.Failed() {
		return 0
	}
	v, err := LEUint16(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 2
	return v
}

func (r *Reader) U32LE() uint32 {
	if r.err.Failed() {
		return 0
	}
	v, err := LEUint32(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 4
	return v
}

func (r *Reader) U64LE() uint64 {
	if r.err.Failed() {
		return 0
	}
	v, err := LEUint64(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 8
	return v
}

func (r *Reader) U16BE() uint16 {
	if r.err.Failed() {
		return 0
	}
	v, err := BEUint16(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 2
	return v
}

func (r *Reader) U32BE() uint32 {
	if r.err.Failed() {
		return 0
	}
	v, err := BEUint32(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 4
	return v
}

func (r *Reader) U64BE() uint64 {
	if r.err.Failed() {
		return 0
	}
	v, err := BEUint64(r.src.Sub(r.pos, r.src.Len()))
	if err.Failed() {
		r.err = errors.ErrUnexpectedEOF
		return 0
	}
	r.pos += 8
	return v
}

// Take returns a zero-copy sub-borrow of the next n bytes.
//
//sigo:lifetime r
func (r *Reader) Take(n int) mem.RefSlice[byte] {
	if r.err.Failed() || n < 0 || r.pos+n > r.src.Len() {
		if !r.err.Failed() {
			r.err = errors.ErrUnexpectedEOF
		}
		return r.src.Sub(0, 0)
	}
	out := r.src.Sub(r.pos, r.pos+n)
	r.pos += n
	return out
}

// Writer encodes packed fields sequentially into a borrowed mem.MutSlice[byte].
type Writer struct {
	dst mem.MutSlice[byte]
	pos int
	err errors.Err
}

// NewWriter creates a binary Writer targeting dst.
//
//sigo:inline
//sigo:lifetime dst
func NewWriter(dst mem.MutSlice[byte]) Writer {
	return Writer{dst: dst}
}

// Err returns the first encode error encountered, or errors.OK.
//
//sigo:ro
func (w *Writer) Err() errors.Err { return w.err }

// Written returns the number of bytes written.
//
//sigo:ro
func (w *Writer) Written() int { return w.pos }

// Bytes returns a read-only borrow of the encoded prefix.
//
//sigo:inline
//sigo:ro
//sigo:lifetime w
func (w *Writer) Bytes() mem.RefSlice[byte] {
	return w.dst.Ref().Sub(0, w.pos)
}

func (w *Writer) PutU8(v byte) {
	if w.err.Failed() {
		return
	}
	if w.pos+1 > w.dst.Len() {
		w.err = errors.ErrShortBuffer
		return
	}
	w.dst.Set(w.pos, v)
	w.pos++
}

func (w *Writer) PutU16LE(v uint16) {
	if w.err.Failed() {
		return
	}
	if err := PutLEUint16(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 2
}

func (w *Writer) PutU32LE(v uint32) {
	if w.err.Failed() {
		return
	}
	if err := PutLEUint32(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 4
}

func (w *Writer) PutU64LE(v uint64) {
	if w.err.Failed() {
		return
	}
	if err := PutLEUint64(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 8
}

func (w *Writer) PutU16BE(v uint16) {
	if w.err.Failed() {
		return
	}
	if err := PutBEUint16(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 2
}

func (w *Writer) PutU32BE(v uint32) {
	if w.err.Failed() {
		return
	}
	if err := PutBEUint32(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 4
}

func (w *Writer) PutU64BE(v uint64) {
	if w.err.Failed() {
		return
	}
	if err := PutBEUint64(w.dst.Sub(w.pos, w.dst.Len()), v); err.Failed() {
		w.err = err
		return
	}
	w.pos += 8
}

func (w *Writer) PutBytes(src mem.RefSlice[byte]) {
	if w.err.Failed() {
		return
	}
	n := src.Len()
	if w.pos+n > w.dst.Len() {
		w.err = errors.ErrShortBuffer
		return
	}
	for i := 0; i < n; i++ {
		w.dst.Set(w.pos+i, src.At(i))
	}
	w.pos += n
}
