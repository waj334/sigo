package runtime

import "unsafe"

// Keep head (0), next (1), and jb (2) at their fixed field indices: GoIR
// lowering (FuncPass / LowerToLLVM) indexes jb at field 2 of deferStack.
type deferStack struct {
	head        *deferFrame
	next        *deferStack
	jb          jmp_buf
	inlineFrame deferFrame
	inlineUsed  bool
}

type deferFrame struct {
	fn   _func
	next *deferFrame
}

// jmp_buf holds what setjmp saves; each architecture's size is in a
// jmpbuf_*.go file. Its elements are int64, as picolibc's are, for 8-byte
// alignment.

//sigo:extern setjmp setjmp
func setjmp(*jmp_buf) int32

//sigo:extern longjmp longjmp
func longjmp(*jmp_buf, int32)

func deferStackCreate() deferStack {
	return deferStack{}
}

// bootGoroutine holds defer/panic/recover state while package init() functions
// run on the boot stack before the scheduler starts.
var bootGoroutine goroutine

//go:nowritebarrier
func curGoroutine() *goroutine {
	if g := getg(); g != nil {
		return g
	}
	return &bootGoroutine
}

//go:noinline
//sigo:export callerPC runtime.callerPC
func callerPC() uintptr { return 0 }

//sigo:export deferBegin runtime.deferBegin
func deferBegin(pc uintptr) uintptr {
	g := curGoroutine()
	prev := g.deferCallPC
	g.deferCallPC = pc
	return prev
}

//sigo:export deferEnd runtime.deferEnd
func deferEnd(prev uintptr) {
	curGoroutine().deferCallPC = prev
}

//go:nowritebarrier
func deferInit(isLongjmp int32, stack *deferStack) bool {
	g := curGoroutine()
	if isLongjmp != 0 {
		// Unwinding via longjmp may have bypassed deferEnd in a panicking defer.
		g.deferCallPC = 0

		// Execute any remaining defers in this frame. Note that stack stays
		// on top of g.deferStack while each defer executes so a nested panic
		// inside a defer longjmps back here to run the remaining defers in
		// this same frame.
		deferRun(stack)

		// Continue unwinding if an unrecovered panic is still active.
		g = curGoroutine()
		if g.panics != nil {
			if g.deferStack != nil {
				longjmp(&g.deferStack.jb, 1)
			}
			printPanicAndAbort(g.panics.arg)
		}

		// Continue unwinding for Goexit.
		if g.goexiting {
			if g.deferStack != nil {
				longjmp(&g.deferStack.jb, 1)
			}
			// All defers done — terminate this goroutine.
			if cur := getg(); cur != nil {
				removeGoroutine(unsafe.Pointer(cur))
				gosched()
			}
			abort()
		}

		return true
	} else {
		stack.next = g.deferStack
		g.deferStack = stack
		return false
	}
}

func deferPush(s *deferStack, fn _func) {
	// Push the defer frame to the top of the defer stack for the current function.
	// Use the inline slot inside deferStack for the first defer in a frame so
	// single-defer functions avoid heap allocation; fall back to allocGC for
	// subsequent defers in the same frame.
	if !s.inlineUsed {
		s.inlineUsed = true
		s.inlineFrame.fn = fn
		s.inlineFrame.next = s.head
		s.head = &s.inlineFrame
		return
	}
	ptr := allocGC(unsafe.Sizeof(deferFrame{}))
	frame := (*deferFrame)(ptr)
	frame.fn = fn
	frame.next = s.head
	s.head = frame
}

//go:nowritebarrier
func deferRun(s *deferStack) {
	for s.head != nil {
		// Pop a frame from the stack before invoking it so a panic inside
		// this defer does not re-run it.
		frame := s.head
		s.head = frame.next

		if frame.fn.f == nil {
			panicmem()
		}

		// Execute the deferred function.
		g := curGoroutine()
		prevPC := g.deferCallPC
		exec(frame.fn.args, frame.fn.f)
		g = curGoroutine()
		g.deferCallPC = prevPC

		// If the defer recovered a panic, transition back to running.
		if g.state == goroutineRecovered {
			g.state = goroutineRunning
		}
	}

	// Pop this defer stack frame once all its defers have run.
	g := curGoroutine()
	if g.deferStack == s {
		g.deferStack = s.next
	}
}
