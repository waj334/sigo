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

func TestBoxNewAndFree(t *testing.T) {
	b := mem.New[podStruct]()
	if b.IsNil() || b.Get() == nil {
		t.Fatal("mem.New returned nil Box")
	}
	if b.Get().A != 0 || b.Get().C != 0 {
		t.Fatal("mem.New did not zero-initialize")
	}
	b.Get().A = 0x12345678
	b.Get().B[3] = 99
	if b.Value().A != 0x12345678 || b.Get().B[3] != 99 {
		t.Fatal("field write failed")
	}
	b.Free()
	if !b.IsNil() {
		t.Fatal("Box should be nil after Free")
	}
	// Idempotent Free on same cleared Box and zero Box.
	b.Free()
	var empty mem.Box[podStruct]
	empty.Free()

	// Zero-sized Box.
	z := mem.New[struct{}]()
	z.Free()

	// Pointer-bearing manual Box keeps GC-allocated string alive across GC.
	ps := mem.New[ptrStruct]()
	defer ps.Free()
	buf := []byte("hello-manual-root")
	ps.Set(ptrStruct{ID: 7, Name: string(buf)})
	buf = nil
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	if ps.Get().Name != "hello-manual-root" {
		t.Fatalf("GC corrupted rooted manual Box: got %q", ps.Get().Name)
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

func TestSliceAppendResizeAndViewClamp(t *testing.T) {
	// Zero-value Slice works directly with Append and defer s.Free()!
	var s mem.Slice[uint32]
	defer s.Free()

	for i := uint32(0); i < 32; i++ {
		s.Append(i * 3)
	}
	if s.Len() != 32 {
		t.Fatalf("len = %d, want 32", s.Len())
	}
	for i := uint32(0); i < 32; i++ {
		if s.Get(int(i)) != i*3 {
			t.Fatalf("s[%d] = %d, want %d", i, s.Get(int(i)), i*3)
		}
	}

	// Resize to 16 (larger than len after SetLen(8)) so spare capacity exists.
	s.Resize(16)
	if s.Len() != 16 || s.Cap() != 16 {
		t.Fatalf("after Resize(16): len=%d cap=%d", s.Len(), s.Cap())
	}
	s.SetLen(8)
	if s.Len() != 8 || s.Cap() != 16 {
		t.Fatalf("after SetLen(8): len=%d cap=%d", s.Len(), s.Cap())
	}

	// View() MUST clamp cap == len so built-in append never mutates s's spare capacity.
	view := s.View()
	if len(view) != 8 || cap(view) != 8 {
		t.Fatalf("View() not cap-clamped: len=%d cap=%d", len(view), cap(view))
	}
	grown := append(view, 0xDEAD)
	if len(grown) != 9 || grown[8] != 0xDEAD {
		t.Fatalf("append on View failed: %v", grown)
	}
	// Owner s must still be untouched and free cleanly.
	s.Append(777)
	if s.Len() != 9 || s.Get(8) != 777 {
		t.Fatalf("owner corrupted after append(View()): len=%d s[8]=%d", s.Len(), s.Get(8))
	}

	sub := s.SubView(2, 5)
	if len(sub) != 3 || cap(sub) != 3 || sub[0] != 6 || sub[2] != 12 {
		t.Fatalf("SubView(2, 5) = %v (cap=%d)", sub, cap(sub))
	}

	cloned := s.Clone()
	if len(cloned) != 9 || cloned[8] != 777 {
		t.Fatalf("Clone() = %v", cloned)
	}

	// Pointer-bearing Slice keeps GC elements alive across GC; defer strs.Free()
	// automatically frees the latest backing buffer even after growth!
	strs := mem.MakeSlice[string](0, 4)
	defer strs.Free()
	for i := 0; i < 6; i++ {
		b := []byte{'k', byte('0' + i)}
		strs.Append(string(b))
	}
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	for i := 0; i < 6; i++ {
		want := string([]byte{'k', byte('0' + i)})
		if strs.Get(i) != want {
			t.Fatalf("strs[%d] = %q, want %q", i, strs.Get(i), want)
		}
	}
	strs.Reset()
	if strs.Len() != 0 || strs.Cap() < 6 {
		t.Fatalf("Reset() failed: len=%d cap=%d", strs.Len(), strs.Cap())
	}
}

func TestChanSendRecvAndFree(t *testing.T) {
	ch := mem.MakeChan[int](4)
	done := mem.MakeChan[struct{}](1)

	go func(in <-chan int) {
		sum := 0
		for v := range in {
			sum += v
		}
		if sum != 45 {
			panic("unexpected chan sum")
		}
		done.Send(struct{}{})
	}(ch.View())

	for i := 0; i < 10; i++ {
		ch.Send(i)
	}
	ch.Close()
	_, _ = done.Recv()

	ch.Free()
	done.Free()
	if !ch.IsNil() || !done.IsNil() {
		t.Fatal("Chan should be nil after Free")
	}

	// Buffered channel holding GC pointers keeps values alive across GC.
	pch := mem.MakeChan[string](2)
	defer pch.Free()
	pch.Send(string([]byte("chan-gc-val")))
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	got, ok := pch.Recv()
	if !ok || got != "chan-gc-val" {
		t.Fatalf("chan GC val = %q (ok=%v)", got, ok)
	}
}

func TestMapOperationsAndFree(t *testing.T) {
	m := mem.MakeMap[uint32, uint32](4)
	for i := uint32(0); i < 64; i++ {
		m.Set(i, i*10)
	}
	if m.Len() != 64 {
		t.Fatalf("len(m) = %d, want 64", m.Len())
	}
	for i := uint32(0); i < 32; i++ {
		m.Delete(i)
	}
	if m.Len() != 32 {
		t.Fatalf("len(m) after delete = %d, want 32", m.Len())
	}
	for i := uint32(32); i < 64; i++ {
		if v, ok := m.Lookup(i); !ok || v != i*10 {
			t.Fatalf("m[%d] = (%d, %v), want (%d, true)", i, v, ok, i*10)
		}
	}
	// Iteration via View().
	count := 0
	for range m.View() {
		count++
	}
	if count != 32 {
		t.Fatalf("range View() count = %d, want 32", count)
	}
	m.Clear()
	if m.Len() != 0 {
		t.Fatalf("len(m) after clear = %d, want 0", m.Len())
	}
	m.Free()
	if !m.IsNil() {
		t.Fatal("Map should be nil after Free")
	}

	// String-keyed/valued manual map keeps GC strings alive across GC.
	sm := mem.MakeMap[string, string](4)
	defer sm.Free()
	for i := 0; i < 12; i++ {
		k := string([]byte{'k', byte('a' + i)})
		v := string([]byte{'v', byte('A' + i)})
		sm.Set(k, v)
	}
	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	for i := 0; i < 12; i++ {
		k := string([]byte{'k', byte('a' + i)})
		want := string([]byte{'v', byte('A' + i)})
		if sm.Get(k) != want {
			t.Fatalf("sm[%q] = %q, want %q", k, sm.Get(k), want)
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
	Pixels mem.Slice[uint16]
}

func allocFrame(seq uint32, pixels int) mem.Box[frame] {
	f := mem.New[frame]()
	fp := f.Get()
	fp.Seq = seq
	fp.Width = 64
	fp.Height = 32
	fp.Pixels = mem.MakeSlice[uint16](pixels, pixels)
	return f
}

func releaseFrame(f *mem.Box[frame]) {
	if f.IsNil() {
		return
	}
	f.Get().Pixels.Free()
	f.Free()
}

type frameStats struct {
	Seq      uint32
	Checksum uint32
}

func TestFramePipelineExample(t *testing.T) {
	const numPixels = 64 * 32
	const numFrames = 8

	frameQueue := mem.MakeChan[mem.Box[frame]](2)
	defer frameQueue.Free()

	active := mem.MakeMap[uint32, frameStats](8)
	defer active.Free()

	done := mem.MakeChan[int](1)
	defer done.Free()

	var dma dmaController = fakeDMA{}

	go func(in <-chan mem.Box[frame]) {
		checksums := mem.MakeSlice[uint32](0, 4)
		defer checksums.Free() // Safe even as checksums grows!

		for f := range in {
			pixels := f.Get().Pixels.View()
			desc := dmaDescriptor{
				SrcAddr: uintptr(len(pixels)),
				DstAddr: 0x20000000,
				Count:   uint32(len(pixels) * 2),
			}
			if dma.Submit(mem.NoEscape(&desc)) != uint32(numPixels*2) {
				panic("dma submit mismatch")
			}

			var sum uint32
			for i := 0; i < len(pixels); i += 32 {
				sum += uint32(pixels[i])
			}
			checksums.Append(sum)
			active.Set(f.Get().Seq, frameStats{Seq: f.Get().Seq, Checksum: sum})
			releaseFrame(&f)
		}
		done.Send(checksums.Len())
	}(frameQueue.View())

	for seq := uint32(1); seq <= numFrames; seq++ {
		f := allocFrame(seq, numPixels)
		f.Get().Pixels.Set(0, uint16(seq*17))
		f.Get().Pixels.Set(numPixels-32, uint16(seq*31))
		frameQueue.Send(f)
	}
	frameQueue.Close()

	rendered, _ := done.Recv()
	if rendered != numFrames {
		t.Fatalf("rendered = %d, want %d", rendered, numFrames)
	}
	if active.Len() != numFrames {
		t.Fatalf("active len = %d, want %d", active.Len(), numFrames)
	}
	if active.Get(3).Checksum != 3*17+3*31 {
		t.Fatalf("frame 3 checksum = %d, want %d", active.Get(3).Checksum, 3*17+3*31)
	}
}
