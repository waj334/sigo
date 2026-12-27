package mem_test

import (
	"mem"
	"runtime"
	"testing"
	"unsafe"
)

type podStruct struct {
	A uint32
	B [4]uint16
	C uintptr
	D [0]*int
}

type ptrStruct struct {
	ID   uint32
	Name string
}

type namedPtr *int
type namedPOD uint64

func TestHasPointers(t *testing.T) {
	if mem.HasPointers[int]() {
		t.Fatal("int should not have pointers")
	}
	if mem.HasPointers[uint64]() {
		t.Fatal("uint64 should not have pointers")
	}
	if mem.HasPointers[uintptr]() {
		t.Fatal("uintptr should not have pointers")
	}
	if mem.HasPointers[[0]*int]() {
		t.Fatal("[0]*int should not have pointers")
	}
	if mem.HasPointers[podStruct]() {
		t.Fatal("podStruct should not have pointers")
	}
	if mem.HasPointers[namedPOD]() {
		t.Fatal("namedPOD should not have pointers")
	}

	if !mem.HasPointers[*int]() {
		t.Fatal("*int must have pointers")
	}
	if !mem.HasPointers[unsafe.Pointer]() {
		t.Fatal("unsafe.Pointer must have pointers")
	}
	if !mem.HasPointers[string]() {
		t.Fatal("string must have pointers")
	}
	if !mem.HasPointers[[]byte]() {
		t.Fatal("[]byte must have pointers")
	}
	if !mem.HasPointers[map[int]int]() {
		t.Fatal("map must have pointers")
	}
	if !mem.HasPointers[chan int]() {
		t.Fatal("chan must have pointers")
	}
	if !mem.HasPointers[any]() {
		t.Fatal("interface must have pointers")
	}
	if !mem.HasPointers[func()]() {
		t.Fatal("func must have pointers")
	}
	if !mem.HasPointers[ptrStruct]() {
		t.Fatal("ptrStruct must have pointers")
	}
	if !mem.HasPointers[namedPtr]() {
		t.Fatal("namedPtr must have pointers")
	}
}

func TestNewAndFree(t *testing.T) {
	p := mem.New[podStruct]()
	if p == nil {
		t.Fatal("mem.New returned nil")
	}
	if p.A != 0 || p.C != 0 {
		t.Fatal("mem.New did not zero-initialize")
	}
	p.A = 0x12345678
	p.B[3] = 99
	if p.A != 0x12345678 || p.B[3] != 99 {
		t.Fatal("field write failed")
	}
	mem.Free(p)

	// Zero-sized and nil free are safe no-ops.
	z := mem.New[struct{}]()
	mem.Free(z)
	mem.Free[podStruct](nil)

	// Pointer-bearing manual object keeps GC-allocated string alive across GC.
	ps := mem.New[ptrStruct]()
	defer mem.Free(ps)
	buf := []byte("hello-manual-root")
	ps.ID = 7
	ps.Name = string(buf)
	buf = nil
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	if ps.Name != "hello-manual-root" {
		t.Fatalf("GC corrupted rooted manual object: got %q", ps.Name)
	}
}

func TestAllocBytesAlignment(t *testing.T) {
	for _, align := range []uintptr{8, 16, 32, 64} {
		p := mem.AllocBytes(100, align)
		if p == nil {
			t.Fatalf("AllocBytes(%d) returned nil", align)
		}
		if uintptr(p)%align != 0 {
			t.Fatalf("AllocBytes align %d: addr 0x%x misaligned", align, uintptr(p))
		}
		mem.FreeBytes(p)
	}
}

func TestMakeSliceAppendResize(t *testing.T) {
	s := mem.MakeSlice[uint32](0, 2)
	for i := uint32(0); i < 32; i++ {
		s = mem.Append(s, i*3)
	}
	if len(s) != 32 {
		t.Fatalf("len = %d, want 32", len(s))
	}
	for i := uint32(0); i < 32; i++ {
		if s[i] != i*3 {
			t.Fatalf("s[%d] = %d, want %d", i, s[i], i*3)
		}
	}

	s = mem.Resize(s, 8)
	if len(s) != 8 || cap(s) != 8 {
		t.Fatalf("after shrink: len=%d cap=%d", len(s), cap(s))
	}
	if s[7] != 21 {
		t.Fatalf("s[7] = %d, want 21", s[7])
	}
	mem.FreeSlice(s)

	// Pointer-bearing slice keeps GC elements alive across GC.
	strs := mem.MakeSlice[string](0, 4)
	defer func() { mem.FreeSlice(strs) }()
	for i := 0; i < 6; i++ {
		b := []byte{'k', byte('0' + i)}
		strs = mem.Append(strs, string(b))
	}
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	for i := 0; i < 6; i++ {
		want := string([]byte{'k', byte('0' + i)})
		if strs[i] != want {
			t.Fatalf("strs[%d] = %q, want %q", i, strs[i], want)
		}
	}
}

func TestMakeChanAndFreeChan(t *testing.T) {
	ch := mem.MakeChan[int](4)
	done := mem.MakeChan[struct{}](1)

	go func() {
		sum := 0
		for v := range ch {
			sum += v
		}
		if sum != 45 {
			panic("unexpected chan sum")
		}
		done <- struct{}{}
	}()

	for i := 0; i < 10; i++ {
		ch <- i
	}
	close(ch)
	<-done

	mem.FreeChan(ch)
	mem.FreeChan(done)

	// Buffered channel holding GC pointers keeps values alive across GC.
	pch := mem.MakeChan[string](2)
	defer mem.FreeChan(pch)
	pch <- string([]byte("chan-gc-val"))
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	got := <-pch
	if got != "chan-gc-val" {
		t.Fatalf("chan GC val = %q", got)
	}
}

func TestMakeMapAndFreeMap(t *testing.T) {
	m := mem.MakeMap[uint32, uint32](4)
	for i := uint32(0); i < 64; i++ {
		m[i] = i * 10
	}
	if len(m) != 64 {
		t.Fatalf("len(m) = %d, want 64", len(m))
	}
	for i := uint32(0); i < 32; i++ {
		delete(m, i)
	}
	if len(m) != 32 {
		t.Fatalf("len(m) after delete = %d, want 32", len(m))
	}
	for i := uint32(32); i < 64; i++ {
		if m[i] != i*10 {
			t.Fatalf("m[%d] = %d, want %d", i, m[i], i*10)
		}
	}
	clear(m)
	if len(m) != 0 {
		t.Fatalf("len(m) after clear = %d, want 0", len(m))
	}
	mem.FreeMap(m)

	// String-keyed/valued manual map keeps GC strings alive across GC.
	sm := mem.MakeMap[string, string](4)
	defer mem.FreeMap(sm)
	for i := 0; i < 12; i++ {
		k := string([]byte{'k', byte('a' + i)})
		v := string([]byte{'v', byte('A' + i)})
		sm[k] = v
	}
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	for i := 0; i < 12; i++ {
		k := string([]byte{'k', byte('a' + i)})
		want := string([]byte{'v', byte('A' + i)})
		if sm[k] != want {
			t.Fatalf("sm[%q] = %q, want %q", k, sm[k], want)
		}
	}
}

type dmaDescriptor struct {
	SrcAddr uintptr
	DstAddr uintptr
	Count   uint32
}

type dmaController interface {
	Submit(desc *dmaDescriptor) uint32
}

type fakeDMA struct{}

//go:noinline
func (fakeDMA) Submit(desc *dmaDescriptor) uint32 {
	return desc.Count
}

type frame struct {
	Seq    uint32
	Width  uint16
	Height uint16
	Pixels []uint16
}

func allocFrame(seq uint32, pixels int) *frame {
	f := mem.New[frame]()
	f.Seq = seq
	f.Width = 64
	f.Height = 32
	f.Pixels = mem.MakeSlice[uint16](pixels, pixels)
	return f
}

func (f *frame) release() {
	if f == nil {
		return
	}
	mem.FreeSlice(f.Pixels)
	f.Pixels = nil
	mem.Free(f)
}

type frameStats struct {
	Seq      uint32
	Checksum uint32
}

func TestFramePipelineExample(t *testing.T) {
	const numPixels = 64 * 32
	const numFrames = 8

	frameQueue := mem.MakeChan[*frame](2)
	defer mem.FreeChan(frameQueue)

	active := mem.MakeMap[uint32, frameStats](8)
	defer mem.FreeMap(active)

	done := mem.MakeChan[int](1)
	defer mem.FreeChan(done)

	var dma dmaController = fakeDMA{}

	go func() {
		checksums := mem.MakeSlice[uint32](0, 4)
		defer func() { mem.FreeSlice(checksums) }()

		for f := range frameQueue {
			desc := dmaDescriptor{
				SrcAddr: uintptr(len(f.Pixels)),
				DstAddr: 0x20000000,
				Count:   uint32(len(f.Pixels) * 2),
			}
			if dma.Submit(mem.NoEscape(&desc)) != uint32(numPixels*2) {
				panic("dma submit mismatch")
			}

			var sum uint32
			for i := 0; i < len(f.Pixels); i += 32 {
				sum += uint32(f.Pixels[i])
			}
			checksums = mem.Append(checksums, sum)
			active[f.Seq] = frameStats{Seq: f.Seq, Checksum: sum}
			f.release()
		}
		done <- len(checksums)
	}()

	for seq := uint32(1); seq <= numFrames; seq++ {
		f := allocFrame(seq, numPixels)
		f.Pixels[0] = uint16(seq * 17)
		f.Pixels[numPixels-32] = uint16(seq * 31)
		frameQueue <- f
	}
	close(frameQueue)

	rendered := <-done
	if rendered != numFrames {
		t.Fatalf("rendered = %d, want %d", rendered, numFrames)
	}
	if len(active) != numFrames {
		t.Fatalf("active len = %d, want %d", len(active), numFrames)
	}
	if active[3].Checksum != 3*17+3*31 {
		t.Fatalf("frame 3 checksum = %d, want %d", active[3].Checksum, 3*17+3*31)
	}
}
