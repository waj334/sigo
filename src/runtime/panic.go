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

// Populated in .rodata by LowerToLLVMPass with the module's dense 16-bit
// method IDs for `Error() string` and `String() string` when reachable
// (0 when no matching method can reach printPanicAndAbort).
var (
	panicErrorMethodID  uint16
	panicStringMethodID uint16
)

func tryCallPanicMethod(arg any, wantID uint16) (string, bool) {
	if wantID == 0 {
		return "", false
	}
	X := *(*_interface)(unsafe.Pointer(&arg))
	if X.valueT == nil {
		return "", false
	}
	src := X.valueT
	isPtr := false
	if src.kind == Pointer {
		isPtr = true
		src = (*_type)(src.data)
	}
	if src == nil || src.kind == Interface || len(src.name()) == 0 || src.data == nil {
		return "", false
	}
	nd := (*_namedTypeData)(src.data)
	disp := nd.dispatch()
	lo, hi := 0, len(disp)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if disp[mid].id < wantID {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo >= len(disp) || disp[lo].id != wantID {
		return "", false
	}
	if !isPtr && disp[lo].pointerReceiver() {
		return "", false
	}
	fnPtr := disp[lo].funcPtr
	if !isPtr && src.isDirectScalar() && nd.directDispatchData != nil {
		fnPtr = nd.directDispatch()[lo].funcPtr
	}
	if fnPtr == nil {
		return "", false
	}
	raw := _func{f: fnPtr, args: X.value}
	fn := *(*func() string)(unsafe.Pointer(&raw))
	return fn(), true
}

func printPanicAndAbort(arg any) {
	printBytes([]byte("panic: "))
	if s, ok := tryCallPanicMethod(arg, panicErrorMethodID); ok {
		printBytes([]byte(s))
	} else if s, ok := tryCallPanicMethod(arg, panicStringMethodID); ok {
		printBytes([]byte(s))
	} else {
		printOne(arg)
	}
	printBytes([]byte{'\n'})
	abort()
}

func _panic(arg any) {
	if arg == nil {
		arg = (*PanicNilError)(allocGC(unsafe.Sizeof(PanicNilError{})))
	}

	g := curGoroutine()

	// Push onto the goroutine's panic stack (always via allocGC so panicking
	// inside a full or temporary arena cannot OOM or dangle).
	p := (*_panicFrame)(allocGC(unsafe.Sizeof(_panicFrame{})))
	p.arg = arg
	p.next = g.panics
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

const (
	memoryError = errorString("invalid memory address or nil pointer dereference")
	shiftError  = errorString("negative shift amount")
	indexError  = errorString("index out of range")
	sliceError  = errorString("slice bounds out of range")
)

// Kept as a var because math/bits linknames runtime.divideError.
var divideError = error(errorString("integer divide by zero"))

//sigo:export panicmem runtime.panicmem
func panicmem() {
	panic(memoryError)
}

//sigo:export panicdivide runtime.panicdivide
func panicdivide() {
	panic(errorString("integer divide by zero"))
}

//sigo:export panicshift runtime.panicshift
func panicshift() {
	panic(shiftError)
}

//sigo:export panicslice runtime.panicslice
func panicslice() {
	panic(sliceError)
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
