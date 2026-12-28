//sigo:safe
package main

import (
	"mem"
	"os"
	"safe/binary"
	"safe/collections"
	"safe/errors"
	"safe/fmt"
	"safe/hash"
	"safe/io"
	"safe/json"
	"safe/sync"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

const (
	frameMagic   uint16 = 0x5347 // "SG"
	modTelemetry uint16 = errors.ModUser + 1
)

var (
	errBadMagic = errors.New(modTelemetry, 1, "bad frame magic")
	errBadCRC   = errors.New(modTelemetry, 2, "crc mismatch")
)

// Sample is a plain value-typed sensor reading.
type Sample struct {
	Seq       uint16
	TempMilli int32
	Quality   uint8
}

// ---------------------------------------------------------------------------
// 1. Custom //sigo:affine + //sigo:drop RAII resource guard
// ---------------------------------------------------------------------------

// BusController models a peripheral bus (e.g. SPI or I2C) that must be
// released deterministically after each transaction.
type BusController struct {
	Active bool
	TxOps  uint32
}

// BusSession is an affine (move-only) guard whose Release method is called
// automatically by AutoDropPass on every scope exit (including early returns).
//
//sigo:affine
type BusSession struct {
	bus  *BusController
	open bool
}

//sigo:trusted
//sigo:mut
//sigo:lifetime b
func (b *BusController) Acquire() BusSession {
	b.Active = true
	b.TxOps++
	return BusSession{bus: b, open: true}
}

//sigo:drop
//sigo:trusted
func (s *BusSession) Release() {
	if s.open && s.bus != nil {
		s.bus.Active = false
		s.open = false
	}
}

//sigo:trusted
//sigo:ro
func (s *BusSession) ActiveOps() uint32 {
	if !s.open || s.bus == nil {
		return 0
	}
	return s.bus.TxOps
}

// readSensorSample acquires a BusSession and relies on //sigo:drop to release
// the bus automatically on both early error return and normal return.
func readSensorSample(bus mem.Mut[BusController], seq uint16, tempMilli int32, quality uint8) (Sample, errors.Err) {
	session := bus.Ptr().Acquire()
	if quality == 0 {
		return Sample{}, errors.ErrInvalidArg // AutoDropPass inserts session.Release()
	}
	_ = session.ActiveOps()
	return Sample{
		Seq:       seq,
		TempMilli: tempMilli,
		Quality:   quality,
	}, errors.OK // AutoDropPass inserts session.Release()
}

// ---------------------------------------------------------------------------
// 2. Method receiver mutability (//sigo:ro and //sigo:mut) + safe/sync.Mutex[T]
// ---------------------------------------------------------------------------

type SensorStats struct {
	Count     uint32
	LastSeq   uint16
	MaxMilli  int32
	BestQual  uint8
	SumMilli  int64
}

//sigo:mut
func (s *SensorStats) Record(sample Sample) {
	s.Count++
	s.LastSeq = sample.Seq
	s.SumMilli += int64(sample.TempMilli)
	if s.Count == 1 || sample.TempMilli > s.MaxMilli {
		s.MaxMilli = sample.TempMilli
	}
	if sample.Quality > s.BestQual {
		s.BestQual = sample.Quality
	}
}

//sigo:ro
func (s *SensorStats) AverageMilli() int32 {
	if s.Count == 0 {
		return 0
	}
	return int32(s.SumMilli / int64(s.Count))
}

// ---------------------------------------------------------------------------
// 3. Explicit //sigo:lifetime (union and disjoint mutable split)
// ---------------------------------------------------------------------------

// selectHigherQuality returns a shared borrow tied to whichever input wins;
// both inputs stay borrowed for as long as the returned mem.Ref is used.
//
//sigo:lifetime a|b
func selectHigherQuality(a, b mem.Ref[Sample]) mem.Ref[Sample] {
	if a.Ptr().Quality >= b.Ptr().Quality {
		return a
	}
	return b
}

// splitHeaderAndBody splits a mutable packet buffer into two non-overlapping
// mutable sub-borrows that can be written independently.
//
//sigo:lifetime frame, frame disjoint
func splitHeaderAndBody(frame mem.MutSlice[byte], headerLen int) (mem.MutSlice[byte], mem.MutSlice[byte]) {
	return frame.SplitAt(headerLen)
}

// ---------------------------------------------------------------------------
// 4. Zero-allocation binary framing + CRC32 + JSON encoding using safe/*
// ---------------------------------------------------------------------------

// Frame layout (15 bytes):
//   [0..2)   magic    uint16 LE ("SG")
//   [2..4)   seq      uint16 LE
//   [4..8)   temp     int32  LE (milli-degrees C)
//   [8..9)   quality  uint8
//   [9..11)  avgMilli int16  LE (deci-degrees C)
//   [11..15) crc32    uint32 LE (IEEE CRC over bytes [0..11))
const telemetryFrameLen = 15

func encodeTelemetryFrame(dst mem.MutSlice[byte], sample Sample, avgMilli int32) (int, errors.Err) {
	if dst.Len() < telemetryFrameLen {
		return 0, errors.ErrShortBuffer
	}
	hdrBuf, bodyAndCRC := splitHeaderAndBody(dst.To(telemetryFrameLen), 4)
	if err := binary.PutLEUint16(hdrBuf.To(2), frameMagic); err.Failed() {
		return 0, err
	}
	if err := binary.PutLEUint16(hdrBuf.From(2), sample.Seq); err.Failed() {
		return 0, err
	}

	w := binary.NewWriter(bodyAndCRC.To(7))
	w.PutU32LE(uint32(sample.TempMilli))
	w.PutU8(sample.Quality)
	w.PutU16LE(uint16(int16(avgMilli / 100)))
	if w.Err().Failed() {
		return 0, w.Err()
	}

	crc := hash.ChecksumIEEE(dst.Ref().To(11))
	if err := binary.PutLEUint32(dst.Sub(11, 15), crc); err.Failed() {
		return 0, err
	}
	return telemetryFrameLen, errors.OK
}

func decodeTelemetryFrame(src mem.RefSlice[byte]) (Sample, int16, errors.Err) {
	if src.Len() < telemetryFrameLen {
		return Sample{}, 0, errors.ErrUnexpectedEOF
	}
	r := binary.NewReader(src.To(telemetryFrameLen))
	magic := r.U16LE()
	seq := r.U16LE()
	temp := int32(r.U32LE())
	qual := r.U8()
	avgDeci := int16(r.U16LE())
	wantCRC := r.U32LE()
	if r.Err().Failed() {
		return Sample{}, 0, r.Err()
	}
	if magic != frameMagic {
		return Sample{}, 0, errBadMagic
	}
	gotCRC := hash.ChecksumIEEE(src.To(11))
	if gotCRC != wantCRC {
		return Sample{}, 0, errBadCRC
	}
	return Sample{
		Seq:       seq,
		TempMilli: temp,
		Quality:   qual,
	}, avgDeci, errors.OK
}

func formatTelemetryJSON(dst mem.MutSlice[byte], sample Sample, avgDeci int16, count uint32) (int, errors.Err) {
	sw := io.NewSliceWriter(dst)
	enc := json.NewEncoder(&sw)
	enc.BeginObject()
	enc.Key("seq")
	enc.Uint(uint64(sample.Seq))
	enc.Key("temp_mC")
	enc.Int(int64(sample.TempMilli))
	enc.Key("quality")
	enc.Uint(uint64(sample.Quality))
	enc.Key("avg_dC")
	enc.Int(int64(avgDeci))
	enc.Key("samples")
	enc.Uint(uint64(count))
	enc.EndObject()
	if enc.Err().Failed() {
		return 0, enc.Err()
	}
	return sw.Written(), errors.OK
}

// ---------------------------------------------------------------------------
// 5. Small //sigo:trusted console output boundary
// ---------------------------------------------------------------------------

var consoleStage [128]byte

//sigo:trusted
func writeConsole(b mem.RefSlice[byte]) {
	if os.Stdout == nil || b.Len() == 0 {
		return
	}
	off := 0
	for off < b.Len() {
		chunk := b.Len() - off
		if chunk > len(consoleStage) {
			chunk = len(consoleStage)
		}
		for i := 0; i < chunk; i++ {
			consoleStage[i] = b.At(off + i)
		}
		_, _ = os.Stdout.Write(consoleStage[:chunk])
		off += chunk
	}
}

func printLine(b mem.RefSlice[byte]) {
	writeConsole(b)
	nl := [1]byte{'\n'}
	writeConsole(mem.BorrowSlice(nl[:]))
}

// recordSample acquires sharedStats and relies on //sigo:drop on MutexGuard to
// unlock automatically when recordSample returns.
func recordSample(shared mem.Mut[sync.Mutex[SensorStats]], s Sample) {
	guard := shared.Ptr().Lock()
	guard.Mut().Ptr().Record(s)
	// AutoDropPass inserts guard.Unlock() here.
}

// snapshotStats reads aggregate statistics through a read-only borrow of the
// guard; //sigo:drop unlocks automatically on return.
func snapshotStats(shared mem.Mut[sync.Mutex[SensorStats]]) (int32, uint32) {
	guard := shared.Ptr().Lock()
	statsRef := guard.Ref()
	return statsRef.Ptr().AverageMilli(), statsRef.Ptr().Count
}

func main() {
	var bus BusController
	sharedStats := sync.NewMutex(SensorStats{})

	// Stack-backed ring buffer (zero heap allocation).
	var ringBacking [4]Sample
	ring := collections.NewRingView(mem.BorrowSliceMut(ringBacking[:]))

	// Collect three sensor samples via the RAII BusSession guard.
	readings := [3]Sample{
		{Seq: 1, TempMilli: 23450, Quality: 82},
		{Seq: 2, TempMilli: 24100, Quality: 95},
		{Seq: 3, TempMilli: 23800, Quality: 90},
	}

	for i := range readings {
		s, err := readSensorSample(mem.BorrowMut(&bus), readings[i].Seq, readings[i].TempMilli, readings[i].Quality)
		if err.Failed() {
			continue
		}
		_ = ring.Push(s)
		recordSample(mem.BorrowMut(&sharedStats), s)
	}

	// Compare two popped samples using an explicit union lifetime (//sigo:lifetime a|b).
	first, _ := ring.Pop()
	second, _ := ring.Pop()
	bestRef := selectHigherQuality(mem.Borrow(&first), mem.Borrow(&second))
	best := bestRef.Load()

	// Read aggregate stats through a read-only borrow of the mutex guard.
	avgMilli, totalCount := snapshotStats(mem.BorrowMut(&sharedStats))

	// Encode binary frame with CRC32 into a stack buffer, then decode & verify.
	var frameBuf [32]byte
	n, err := encodeTelemetryFrame(mem.BorrowSliceMut(frameBuf[:]), best, avgMilli)
	if err.Failed() {
		return
	}
	decoded, avgDeci, err := decodeTelemetryFrame(mem.BorrowSlice(frameBuf[:n]))
	if err.Failed() {
		return
	}

	// Format a summary banner with safe/fmt.Writer (zero heap allocations).
	var bannerBuf [96]byte
	sw := io.NewSliceWriter(mem.BorrowSliceMut(bannerBuf[:]))
	w := fmt.NewWriter(&sw)
	w.Str("SiGo memory-safety (gc=none, safety=strict): busActive=").
		Bool(bus.Active).
		Str(" txOps=").Uint(uint64(bus.TxOps)).
		Str(" frameBytes=").Int(int64(n))
	if w.Err().OK() {
		printLine(sw.Bytes())
	}

	// Emit zero-allocation JSON payload.
	var jsonBuf [128]byte
	jn, err := formatTelemetryJSON(mem.BorrowSliceMut(jsonBuf[:]), decoded, avgDeci, totalCount)
	if err.OK() {
		printLine(mem.BorrowSlice(jsonBuf[:jn]))
	}
}
