package ssa

import "testing"

// TestSafeStdlibStrictEndToEnd verifies that an application using all Phase 4
// safe/* packages (safe/errors, safe/sync, safe/io, safe/bytes, safe/strconv,
// safe/fmt, safe/binary, safe/collections, safe/hash, safe/json) compiles
// cleanly under safety="strict" with zero borrow-checker errors and zero
// implicit GC heap allocations.
func TestSafeStdlibStrictEndToEnd(t *testing.T) {
	const src = `//sigo:safe
package main

import (
	"mem"
	"safe/binary"
	sbytes "safe/bytes"
	"safe/collections"
	"safe/errors"
	sfmt "safe/fmt"
	"safe/hash"
	sio "safe/io"
	sjson "safe/json"
	"safe/strconv"
	ssync "safe/sync"
)

type Telemetry struct {
	Seq  uint32
	Temp int32
}

//go:noinline
func strictTelemetryPipeline() (uint32, errors.Err) {
	// 1. safe/sync.Mutex[T] + affine MutexGuard[T] with AutoDrop unlock
	mu := ssync.NewMutex(Telemetry{Seq: 1, Temp: 24})
	g := mu.Lock()
	g.Mut().Ptr().Seq++
	seq := g.Ref().Ptr().Seq
	g.Unlock()

	// 2. safe/binary encode + safe/hash CRC32
	var pkt [16]byte
	bw := binary.NewWriter(mem.BorrowSliceMut(pkt[:]))
	bw.PutU32LE(seq)
	bw.PutU32LE(uint32(24))
	if bw.Err().Failed() {
		return 0, bw.Err()
	}
	crc := hash.ChecksumIEEE(bw.Bytes())

	// 3. safe/fmt + safe/io.SliceWriter + safe/strconv
	var line [64]byte
	sw := sio.NewSliceWriter(mem.BorrowSliceMut(line[:]))
	fw := sfmt.NewWriter(&sw)
	fw.Str("seq=").Uint(uint64(seq)).Str(" crc=").HexPad(uint64(crc), 8)
	if fw.Err().Failed() {
		return 0, fw.Err()
	}

	// 4. safe/bytes Cut + safe/strconv ParseUint
	_, after, ok := sbytes.Cut(sw.Bytes(), sbytes.FromString("crc="))
	if !ok {
		return 0, errors.ErrSyntax
	}
	parsedCRC, perr := strconv.ParseUint(after, 16, 32)
	if perr.Failed() {
		return 0, perr
	}

	// 5. safe/collections RingView (zero alloc) + BitSet64
	var ringBacking [4]uint32
	rv := collections.NewRingView(mem.BorrowSliceMut(ringBacking[:]))
	_ = rv.Push(uint32(parsedCRC))
	popped, popErr := rv.Pop()
	if popErr.Failed() {
		return 0, popErr
	}

	// 6. safe/json encode + streaming pull-parse
	var jbuf [64]byte
	jsw := sio.NewSliceWriter(mem.BorrowSliceMut(jbuf[:]))
	enc := sjson.NewEncoder(&jsw)
	enc.BeginObject()
	enc.Key("crc")
	enc.Uint(uint64(popped))
	enc.EndObject()
	if enc.Err().Failed() {
		return 0, enc.Err()
	}
	p := sjson.NewParser(jsw.Bytes())
	tok, terr := p.Next()
	if terr.Failed() || tok.Kind != sjson.TokObjectStart {
		return 0, errors.ErrSyntax
	}

	// 7. safe/bytes.Buffer (Write/WriteByte/WriteString)
	buf := sbytes.NewBuffer(16)
	_, _ = buf.Write(sbytes.FromString("ok"))
	_ = buf.WriteByte('!')
	_, _ = buf.WriteString("done")
	buf.Free()

	return popped, errors.OK
}

func main() {
	_, _ = strictTelemetryPipeline()
}
`
	assertBorrowCheckPasses(t, "safe_stdlib_strict", src, "strict")
}

// TestSafeSyncMutexGuardBorrowEnforcement verifies that BorrowCheckPass rejects
// using a borrow derived from a safe/sync.MutexGuard after Unlock() and rejects
// mutating through guard.Ref().
func TestSafeSyncMutexGuardBorrowEnforcement(t *testing.T) {
	t.Run("UseAfterUnlock", func(t *testing.T) {
		const src = `//sigo:safe
package main

import ssync "safe/sync"

type State struct{ Val uint32 }

func bad() uint32 {
	mu := ssync.NewMutex(State{Val: 5})
	g := mu.Lock()
	r := g.Ref()
	g.Unlock()
	return r.Ptr().Val
}

func main() { _ = bad() }
`
		assertBorrowCheckFails(t, "mutex_use_after_unlock", src, "check", "cannot free `g` while it has an active shared borrow")
	})

	t.Run("WriteThroughGuardRef", func(t *testing.T) {
		const src = `//sigo:safe
package main

import ssync "safe/sync"

type State struct{ Val uint32 }

func bad() {
	mu := ssync.NewMutex(State{Val: 5})
	g := mu.Lock()
	g.Ref().Ptr().Val = 99
	g.Unlock()
}

func main() { bad() }
`
		assertBorrowCheckFails(t, "mutex_write_through_ref", src, "check", "cannot assign through read-only borrow")
	})
}
