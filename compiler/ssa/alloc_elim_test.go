package ssa

import (
	"strings"
	"testing"
)

// TestStackSlicePromotion verifies that HeapEscapePass promotes non-escaping
// constant-capacity slices (both `make([]T, len[, cap])` and slice literals)
// to stack allocas without calling runtime.sliceMake, while keeping escaping
// slices and oversized slices (> 256 B) on the heap.
func TestStackSlicePromotion(t *testing.T) {
	const src = `package main

var globalSlice []byte

//go:noinline
//sigo:export
func stackMakeFixed(x byte) byte {
	buf := make([]byte, 32)
	buf[0] = x
	buf[31] = x + 1
	return buf[0] + buf[31]
}

//go:noinline
//sigo:export
func stackMakeLenCapAppend(n int) int {
	s := make([]int, 0, 8)
	for i := 0; i < n; i++ {
		s = append(s, i*2)
	}
	sum := 0
	for _, v := range s {
		sum += v
	}
	return sum
}

//go:noinline
//sigo:export
func stackSliceLiteral(i int) int {
	xs := []int{10, 20, 30, 40}
	return xs[i&3]
}

//go:noinline
//sigo:export
func stackSliceCopy(src []byte) int {
	tmp := make([]byte, 16)
	return copy(tmp, src)
}

//go:noinline
//sigo:export
func escapingSliceReturn() []byte {
	buf := make([]byte, 16)
	buf[0] = 7
	return buf
}

//go:noinline
//sigo:export
func escapingSliceGlobal() {
	globalSlice = make([]byte, 16)
}

//go:noinline
//sigo:export
func oversizedSliceStaysHeap() byte {
	buf := make([]byte, 512)
	buf[0] = 9
	return buf[0]
}

func main() {
	_ = stackMakeFixed(3)
	_ = stackMakeLenCapAppend(4)
	_ = stackSliceLiteral(2)
	_ = stackSliceCopy([]byte{1, 2, 3})
	_ = escapingSliceReturn()
	escapingSliceGlobal()
	_ = oversizedSliceStaysHeap()
}
`

	ir := compileToLLVMIRWithOpt(t, "stack_slice_promo.go", src, "2")

	for _, fn := range []string{
		"main.stackMakeFixed",
		"main.stackMakeLenCapAppend",
		"main.stackSliceLiteral",
		"main.stackSliceCopy",
	} {
		body := extractLLVMFuncBody(t, ir, fn)
		if strings.Contains(body, "@runtime.sliceMake(") || strings.Contains(body, "@runtime.sliceMakeNoscan(") {
			t.Errorf("expected %s to stack-promote slice without calling @runtime.sliceMake*:\n%s", fn, body)
		}
	}

	for _, fn := range []string{
		"main.escapingSliceReturn",
		"main.escapingSliceGlobal",
		"main.oversizedSliceStaysHeap",
	} {
		body := extractLLVMFuncBody(t, ir, fn)
		if !strings.Contains(body, "@runtime.sliceMake(") && !strings.Contains(body, "@runtime.sliceMakeNoscan(") {
			t.Errorf("expected %s to keep slice on heap via @runtime.sliceMake*:\n%s", fn, body)
		}
	}
}

// TestStaticGlobalChanAndSlice verifies that package-level `make(chan T, N)`
// (buffered, unbuffered, and zero-sized) and `make([]T, len[, cap])` are
// promoted to zero-initialized .bss backing storage with static headers and no
// runtime.channelMake / runtime.sliceMake startup calls.
func TestStaticGlobalChanAndSlice(t *testing.T) {
	const src = `package main

var (
	bufferedCh   = make(chan int, 8)
	unbufferedCh = make(chan int)
	signalCh     = make(chan struct{})
	staticBuf    = make([]byte, 64)
	staticZero   = make([]byte, 0, 32)
)

//go:noinline
//sigo:export
func useStatics(v int) int {
	bufferedCh <- v
	staticBuf[0] = byte(v)
	return <-bufferedCh + int(staticBuf[0]) + cap(staticZero) + cap(unbufferedCh) + cap(signalCh)
}

func main() {
	_ = useStatics(42)
}
`

	ir := compileToLLVMIRWithOpt(t, "static_global_chan_slice.go", src, "2")

	for _, sym := range []string{
		`@"main.bufferedCh$chanstate"`,
		`@"main.unbufferedCh$chanstate"`,
		`@"main.signalCh$chanstate"`,
		`@"main.staticBuf$lit"`,
		`@"main.staticZero$lit"`,
	} {
		if !strings.Contains(ir, sym) {
			t.Errorf("expected static backing global %s in LLVM IR", sym)
		}
	}

	// None of the 5 package-level globals should require a runtime _ctor.
	for _, ctor := range []string{
		`@"main.bufferedCh_ctor"`,
		`@"main.unbufferedCh_ctor"`,
		`@"main.signalCh_ctor"`,
		`@"main.staticBuf_ctor"`,
		`@"main.staticZero_ctor"`,
		`@main.bufferedCh_ctor`,
		`@main.unbufferedCh_ctor`,
		`@main.signalCh_ctor`,
		`@main.staticBuf_ctor`,
		`@main.staticZero_ctor`,
	} {
		if strings.Contains(ir, ctor) {
			t.Errorf("expected static global to eliminate constructor %s", ctor)
		}
	}
}
