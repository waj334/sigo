package runtime

import "unsafe"

type _panicFrame struct {
	arg  any
	next *_panicFrame
}

// PanicNilError is the runtime error raised when panic is called with a nil
// interface value (Go 1.21+).
type PanicNilError struct{}

func (*PanicNilError) Error() string { return "panic called with nil argument" }
func (*PanicNilError) RuntimeError() {}

func printPanicAndAbort(arg any) {
	printBytes([]byte("panic: "))
	switch v := arg.(type) {
	case error:
		printBytes([]byte(v.Error()))
	case interface{ String() string }:
		printBytes([]byte(v.String()))
	default:
		printOne(arg)
	}
	printBytes([]byte{'\n'})
	abort()
}

func _panic(arg any) {
	if arg == nil {
		arg = new(PanicNilError)
	}

	g := curGoroutine()

	// Push onto the goroutine's panic stack.
	p := &_panicFrame{
		arg:  arg,
		next: g.panics,
	}
	g.panics = p
	g.panicValue = arg
	g.state = goroutinePanicking

	if g.deferStack != nil {
		// Begin unwinding the stack.
		longjmp(&g.deferStack.jb, 1)
	}

	printPanicAndAbort(arg)
}

func _recover(callerPC uintptr) any {
	g := curGoroutine()
	if g.panics != nil {
		deferPC := g.deferCallPC &^ 1
		pc := callerPC &^ 1
		if deferPC == 0 || pc <= deferPC || pc-deferPC >= 256 {
			return nil
		}
		val := g.panics.arg
		// Recovering stops panicking completely (clears active panic stack).
		g.panics = nil
		g.panicValue = nil
		g.state = goroutineRecovered
		return val
	}
	return nil
}

type exception struct {
	value      any
	deferStack *deferStack
}

func goPersonality(version int32, actions int32, class uint64, e *exception, ctx unsafe.Pointer) int32 {
	if actions&1 != 0 {
		// This is a cleanup action.
		if e.deferStack != nil {
			deferRun(e.deferStack)
		}
		return 1
	}
	return 0
}

// Goexit terminates the goroutine that calls it. No other goroutine is affected.
// Goexit runs all deferred functions before terminating the goroutine. Because Goexit
// is not a panic, any recover calls in those deferred functions will return nil.
func Goexit() {
	g := curGoroutine()
	g.goexiting = true

	if g.deferStack != nil {
		// Begin unwinding the defer stack while keeping g.state == goroutineRunning
		// so deferred functions can still block/yield/wake channels without PendSV
		// prematurely retiring the goroutine mid-defer.
		longjmp(&g.deferStack.jb, 1)
	}

	// No defers — terminate immediately.
	if cur := getg(); cur != nil {
		removeGoroutine(unsafe.Pointer(cur))
		gosched()
	}
	abort()
}

// An errorString represents a runtime error described by a single string.
type errorString string

func (e errorString) RuntimeError() {}

func (e errorString) Error() string {
	return "runtime error: " + string(e)
}

var memoryError = error(errorString("invalid memory address or nil pointer dereference"))
var divideError = error(errorString("integer divide by zero"))
var shiftError = error(errorString("negative shift amount"))
var indexError = error(errorString("index out of range"))

//sigo:export panicmem runtime.panicmem
func panicmem() {
	panic(memoryError)
}

// nilcheck is the compiler's nil check: every go.check.nilPtr becomes a call
// to it, always inlined, before an access at byte offset off from p (all ones
// when the offset isn't known). A platform that traps accesses near address
// 0 in hardware could check only past its guard region instead.
//
//sigo:alwaysinline
func nilcheck(p unsafe.Pointer, off uintptr) {
	if p == nil {
		panicmem()
	}
}

//sigo:export panicdivide runtime.panicdivide
func panicdivide() {
	panic(divideError)
}

//sigo:export panicshift runtime.panicshift
func panicshift() {
	panic(shiftError)
}

func runtimeUint64ToStr(u uint64) string {
	if u == 0 {
		return "0"
	}
	var buf [24]byte
	i := len(buf)
	for u > 0 {
		i--
		buf[i] = byte('0' + u%10)
		u /= 10
	}
	return string(buf[i:])
}

//sigo:export panicindex runtime.panicindex
func panicindex(index int64, signed bool, length int64) {
	var idxStr string
	if signed && index < 0 {
		idxStr = "-" + runtimeUint64ToStr(uint64(-index))
	} else {
		idxStr = runtimeUint64ToStr(uint64(index))
	}
	panic(errorString("index out of range [" + idxStr + "] with length " + runtimeUint64ToStr(uint64(length))))
}

//sigo:export panicSliceConvert runtime.panicSliceConvert
func panicSliceConvert(xLen, arrLen int) {
	panic(errorString("cannot convert slice with length " +
		runtimeUintToStr(uintptr(xLen)) +
		" to array or pointer to array with length " +
		runtimeUintToStr(uintptr(arrLen))))
}
