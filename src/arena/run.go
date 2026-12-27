package arena

import "unsafe"

func bindScope(a *Arena) unsafe.Pointer {
	if a == nil || a.freed {
		panic("arena: Run on nil or freed arena")
	}
	return mem_setGoroutineAlloc(unsafe.Pointer(&a.state))
}

// Run executes fn with a bound as the current goroutine's ambient allocator.
// All Go allocations made directly by fn (make, append, map, chan, string,
// closures, and stdlib calls) allocate from a. The previous allocator is always
// restored when Run returns, including on panic.
func Run(a *Arena, fn func()) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	fn()
}

// Run1 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 1 result. Under -tags memcheck, the returned value is audited
// to ensure it contains no pointers into a.
func Run1[R1 any](a *Arena, fn func() R1) R1 {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
	}
	return r1
}

// Run2 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 2 results.
func Run2[R1, R2 any](a *Arena, fn func() (R1, R2)) (R1, R2) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
	}
	return r1, r2
}

// Run3 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 3 results.
func Run3[R1, R2, R3 any](a *Arena, fn func() (R1, R2, R3)) (R1, R2, R3) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
	}
	return r1, r2, r3
}

// Run4 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 4 results.
func Run4[R1, R2, R3, R4 any](a *Arena, fn func() (R1, R2, R3, R4)) (R1, R2, R3, R4) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
	}
	return r1, r2, r3, r4
}

// Run5 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 5 results.
func Run5[R1, R2, R3, R4, R5 any](a *Arena, fn func() (R1, R2, R3, R4, R5)) (R1, R2, R3, R4, R5) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
	}
	return r1, r2, r3, r4, r5
}

// Run6 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 6 results.
func Run6[R1, R2, R3, R4, R5, R6 any](a *Arena, fn func() (R1, R2, R3, R4, R5, R6)) (R1, R2, R3, R4, R5, R6) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5, r6 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
		auditReturn(a, r6)
	}
	return r1, r2, r3, r4, r5, r6
}

// Run7 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 7 results.
func Run7[R1, R2, R3, R4, R5, R6, R7 any](a *Arena, fn func() (R1, R2, R3, R4, R5, R6, R7)) (R1, R2, R3, R4, R5, R6, R7) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5, r6, r7 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
		auditReturn(a, r6)
		auditReturn(a, r7)
	}
	return r1, r2, r3, r4, r5, r6, r7
}

// Run8 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 8 results.
func Run8[R1, R2, R3, R4, R5, R6, R7, R8 any](a *Arena, fn func() (R1, R2, R3, R4, R5, R6, R7, R8)) (R1, R2, R3, R4, R5, R6, R7, R8) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5, r6, r7, r8 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
		auditReturn(a, r6)
		auditReturn(a, r7)
		auditReturn(a, r8)
	}
	return r1, r2, r3, r4, r5, r6, r7, r8
}

// Run9 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 9 results.
func Run9[R1, R2, R3, R4, R5, R6, R7, R8, R9 any](a *Arena, fn func() (R1, R2, R3, R4, R5, R6, R7, R8, R9)) (R1, R2, R3, R4, R5, R6, R7, R8, R9) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5, r6, r7, r8, r9 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
		auditReturn(a, r6)
		auditReturn(a, r7)
		auditReturn(a, r8)
		auditReturn(a, r9)
	}
	return r1, r2, r3, r4, r5, r6, r7, r8, r9
}

// Run10 executes fn with a bound as the current goroutine's ambient allocator
// and returns its 10 results.
func Run10[R1, R2, R3, R4, R5, R6, R7, R8, R9, R10 any](a *Arena, fn func() (R1, R2, R3, R4, R5, R6, R7, R8, R9, R10)) (R1, R2, R3, R4, R5, R6, R7, R8, R9, R10) {
	prev := bindScope(a)
	defer mem_setGoroutineAlloc(prev)
	r1, r2, r3, r4, r5, r6, r7, r8, r9, r10 := fn()
	if memcheckEnabled {
		mem_setGoroutineAlloc(nil)
		auditReturn(a, r1)
		auditReturn(a, r2)
		auditReturn(a, r3)
		auditReturn(a, r4)
		auditReturn(a, r5)
		auditReturn(a, r6)
		auditReturn(a, r7)
		auditReturn(a, r8)
		auditReturn(a, r9)
		auditReturn(a, r10)
	}
	return r1, r2, r3, r4, r5, r6, r7, r8, r9, r10
}
