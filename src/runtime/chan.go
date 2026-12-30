package runtime

import (
	"sync/atomic"
	"unsafe"
)

type _channel struct {
	capacity int
	chanType *_type
	state    *_chanState
}

const (
	sudogFlagSuccess uintptr = 1 << 0
	sudogFlagInList  uintptr = 1 << 1
	sudogFlagWon     uintptr = 1 << 2
)

// sudog represents a goroutine waiting on a channel send or receive.
//
// Keep this layout at exactly 6 pointer-sized words (no internal padding on
// 32-bit or 64-bit targets): ChanSelectOpLowering stack-allocates
// (1 + count*6) pointer-sized words in waiterArr for blocking select cases.
type sudog struct {
	g          *goroutine
	next       *sudog
	prev       *sudog
	elem       unsafe.Pointer
	selectDone *uint32
	flags      uintptr
}

type waitq struct {
	first *sudog
	last  *sudog
}

//go:inline
//go:nowritebarrier
func (q *waitq) enqueue(sg *sudog) {
	sg.next = nil
	sg.prev = q.last
	if q.last == nil {
		q.first = sg
	} else {
		q.last.next = sg
	}
	q.last = sg
	sg.flags |= sudogFlagInList
}

//go:nowritebarrier
func (q *waitq) enqueueFront(sg *sudog) {
	sg.prev = nil
	sg.next = q.first
	if q.first == nil {
		q.last = sg
	} else {
		q.first.prev = sg
	}
	q.first = sg
	sg.flags |= sudogFlagInList
}

//go:inline
//go:nowritebarrier
func (q *waitq) remove(sg *sudog) {
	if sg.flags&sudogFlagInList == 0 {
		return
	}
	if sg.prev != nil {
		sg.prev.next = sg.next
	} else {
		q.first = sg.next
	}
	if sg.next != nil {
		sg.next.prev = sg.prev
	} else {
		q.last = sg.prev
	}
	sg.prev = nil
	sg.next = nil
	sg.flags &^= sudogFlagInList
}

// dequeue removes and returns the first live waiter in q, skipping any
// select sudog whose select statement was already won by another case.
//
//go:nowritebarrier
func (q *waitq) dequeue() *sudog {
	for {
		sg := q.first
		if sg == nil {
			return nil
		}
		q.remove(sg)
		if sg.selectDone != nil {
			if !atomic.CompareAndSwapUint32(sg.selectDone, 0, 1) {
				continue
			}
			sg.flags |= sudogFlagWon
		}
		return sg
	}
}

// hasLiveWaiter reports whether q contains a direct waiter or an unclaimed
// blocking-select waiter (pruning any stale claimed select waiters encountered).
//
//go:nowritebarrier
func (q *waitq) hasLiveWaiter() bool {
	for sg := q.first; sg != nil; {
		next := sg.next
		if sg.selectDone == nil {
			return true
		}
		if atomic.LoadUint32(sg.selectDone) == 0 {
			return true
		}
		q.remove(sg)
		sg = next
	}
	return false
}

type _chanState struct {
	lock        uint32
	qcount      uint32
	elemSize    uint32
	sendx       uint32
	recvx       uint32
	recvq       waitq
	sendq       waitq
	root        unsafe.Pointer
	closed      uint8
	elemInited  uint8
	elemHasPtrs uint8
	manual      uint8
}

const (
	// Align the inline element buffer to 8 bytes after _chanState so 64-bit
	// integer and floating-point channel elements stay naturally aligned.
	chanStateBufOffset = (unsafe.Sizeof(_chanState{}) + 7) &^ 7

	errChanMakeRange   plainError = "makechan: size out of range"
	errChanInInterrupt plainError = "channel operation from interrupt context"
	errChanSendClosed  plainError = "send on closed channel"
	errChanCloseNil    plainError = "close of nil channel"
	errChanCloseClosed plainError = "close of closed channel"
)

var zeroChanElem byte

// ensureMeta populates elemSize and elemHasPtrs once for statically-promoted
// zero-initialized channels (GlobalInitializerPass -> ChanOfStateOp). Dynamic
// channels pre-populate these in channelMake/channelMakeManual so this is a
// single predicted-not-taken byte check on the hot path.
//
//go:inline
func (s *_chanState) ensureMeta(c _channel) (uintptr, bool) {
	if s.elemInited == 0 {
		s.initMetaSlow(c)
	}
	return uintptr(s.elemSize), s.elemHasPtrs != 0
}

//go:noinline
func (s *_chanState) initMetaSlow(c _channel) {
	channelType := (*_channelTypeData)(c.chanType.data)
	s.elemSize = uint32(channelType.elementType.size)
	if typeHasPointers(channelType.elementType) {
		s.elemHasPtrs = 1
	}
	s.elemInited = 1
}

//go:inline
func (s *_chanState) buf() unsafe.Pointer {
	return unsafe.Add(unsafe.Pointer(s), chanStateBufOffset)
}

//go:inline
func (s *_chanState) slot(idx uint32) unsafe.Pointer {
	return unsafe.Add(s.buf(), uintptr(idx)*uintptr(s.elemSize))
}

func typeHasPointers(T *_type) bool {
	if T == nil {
		return true
	}
	switch T.kind {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128:
		return false
	case Chan, kindFunc, Interface, Map, Pointer, Slice, String, UnsafePointer:
		return true
	case Array:
		if T.data == nil {
			return true
		}
		ad := arrayTypeData(T)
		if ad.length == 0 {
			return false
		}
		return typeHasPointers(ad.elementType)
	case Struct:
		if T.data == nil {
			return true
		}
		sd := structTypeData(T)
		for _, f := range sd.fields() {
			if typeHasPointers(f.dataType) {
				return true
			}
		}
		return false
	default:
		return true
	}
}

//go:inline
//go:nowritebarrier
func chanCopyFast(dst, src unsafe.Pointer, n uintptr) {
	switch n {
	case 0:
		return
	case 1:
		*(*byte)(dst) = *(*byte)(src)
	case 2:
		if (uintptr(dst)|uintptr(src))&1 == 0 {
			*(*uint16)(dst) = *(*uint16)(src)
			return
		}
		memcpy(dst, src, 2)
	case 4:
		if (uintptr(dst)|uintptr(src))&3 == 0 {
			*(*uint32)(dst) = *(*uint32)(src)
			return
		}
		memcpy(dst, src, 4)
	case 8:
		if (uintptr(dst)|uintptr(src))&7 == 0 {
			*(*uint64)(dst) = *(*uint64)(src)
			return
		}
		memcpy(dst, src, 8)
	default:
		memcpy(dst, src, n)
	}
}

//go:inline
//go:nowritebarrier
func chanZeroFast(dst unsafe.Pointer, n uintptr) {
	switch n {
	case 0:
		return
	case 1:
		*(*byte)(dst) = 0
	case 2:
		if uintptr(dst)&1 == 0 {
			*(*uint16)(dst) = 0
			return
		}
		memset(dst, 0, 2)
	case 4:
		if uintptr(dst)&3 == 0 {
			*(*uint32)(dst) = 0
			return
		}
		memset(dst, 0, 4)
	case 8:
		if uintptr(dst)&7 == 0 {
			*(*uint64)(dst) = 0
			return
		}
		memset(dst, 0, 8)
	default:
		memset(dst, 0, n)
	}
}

// chanShadePtrs runs the Dijkstra insertion write barrier over n bytes at dst
// when an incremental GC mark cycle is active.
//
//go:nowritebarrier
func chanShadePtrs(dst unsafe.Pointer, n uintptr) {
	if !gcBarrierActive() {
		return
	}

	d := uintptr(dst)
	start := (d + gcWordSize - 1) &^ (gcWordSize - 1)
	end := (d + n) &^ (gcWordSize - 1)
	if start >= end {
		return
	}

	if st, ok := gcBarrierTryLock(); ok {
		for addr := start; addr < end; addr += gcWordSize {
			gc.shadeValLocked(*(*uintptr)(unsafe.Pointer(addr)))
		}
		gcUnlock(st)
	} else {
		for addr := start; addr < end; addr += gcWordSize {
			gcQueueBarrier(*(*uintptr)(unsafe.Pointer(addr)))
		}
	}
}

//go:inline
//go:nowritebarrier
func chanCopyElem(dst, src unsafe.Pointer, n uintptr, hasPtrs bool) {
	chanCopyFast(dst, src, n)
	if hasPtrs && gcEnabled {
		chanShadePtrs(dst, n)
	}
}

// lockChan acquires exclusive access to s. Masking interrupts prevents an ISR
// performing a non-blocking select from racing with goroutine channel operations
// on the same core, and on single-core (!smp) builds avoids all atomic spinlock
// overhead and lets blocking parks enter coopSwitch directly.
//
//go:inline
//go:nowritebarrier
func (s *_chanState) lockChan() uint32 {
	if !smpEnabled {
		return DisableInterrupts()
	}
	for {
		state := DisableInterrupts()
		if atomic.CompareAndSwapUint32(&s.lock, 0, 1) {
			return state
		}
		EnableInterrupts(state)
		for atomic.LoadUint32(&s.lock) != 0 {
		}
	}
}

//go:inline
//go:nowritebarrier
func (s *_chanState) unlockChan(irq uint32) {
	if smpEnabled {
		atomic.StoreUint32(&s.lock, 0)
	}
	EnableInterrupts(irq)
}

// chanWakePeer readies peer after unlocking s. For unbuffered channels
// (preferLocal == true), prefers keeping peer on the local core when no other
// work is queued locally to avoid cross-core SMP ping-pong IPI storms.
//
//go:inline
//go:nowritebarrier
func (s *_chanState) unlockAndWakePeer(irq uint32, peer *goroutine, preferLocal bool) {
	if !smpEnabled {
		goreadyLockedWakeLocal(unsafe.Pointer(peer), preferLocal)
		EnableInterrupts(irq)
		return
	}
	// On SMP 1-to-1 handoffs, stash a parked unpinned peer directly into this
	// core's localWake slot while IRQs are already masked, avoiding a second
	// global schedulerSpinLock acquisition before the caller parks on the reply.
	if preferLocal && peer != nil && peer.pinnedCore < 0 &&
		peer.state == goroutineParked && peer.activeCore < 0 {
		slot := &cpus[coreID()]
		if slot.localWake == nil && atomic.LoadUint32(&slot.isIdle) == 0 {
			slot.localWake = peer
			atomic.StoreUint32(&s.lock, 0)
			EnableInterrupts(irq)
			return
		}
	}
	atomic.StoreUint32(&s.lock, 0)
	schedulerSpinAcquire()
	_, wakeTarget := goreadyLockedWakeLocal(unsafe.Pointer(peer), preferLocal)
	schedulerSpinRelease()
	EnableInterrupts(irq)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
}

// unlockAndWakePeerISR releases s and readies peer, handling interrupt context
// by avoiding localWake stashing and pending a reschedule via gosched().
//
//go:inline
//go:nowritebarrier
func (s *_chanState) unlockAndWakePeerISR(irq uint32, peer *goroutine, preferLocal bool, inISR bool) {
	if !inISR {
		s.unlockAndWakePeer(irq, peer, preferLocal)
		return
	}
	if !smpEnabled {
		resched, _ := goreadyLockedWakeLocal(unsafe.Pointer(peer), false)
		EnableInterrupts(irq)
		if resched {
			gosched()
		}
		return
	}
	atomic.StoreUint32(&s.lock, 0)
	schedulerSpinAcquire()
	resched, wakeTarget := goreadyLockedWakeLocal(unsafe.Pointer(peer), false)
	schedulerSpinRelease()
	EnableInterrupts(irq)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	if resched {
		gosched()
	}
}

// chanPark atomically marks g parked and releases the channel lock under a
// single critical section, then switches directly to the next runnable
// goroutine via cooperative switching when available.
//
//go:nowritebarrier
func chanPark(s *_chanState, irq uint32, g *goroutine) {
	if !smpEnabled {
		g.state = goroutineParked
		parkSwitchLocked(g, irq, -1, -1)
		return
	}
	schedulerSpinAcquire()
	g.state = goroutineParked
	atomic.StoreUint32(&s.lock, 0)
	parkSwitchLocked(g, irq, -1, -1)
}

func channelMake(T *_type, capacity int) _channel {
	if capacity < 0 {
		panic(errChanMakeRange)
	}

	channelType := (*_channelTypeData)(T.data)
	elemSize := uintptr(channelType.elementType.size)
	if elemSize > 0 && uintptr(capacity) > ((^uintptr(0)>>1)-chanStateBufOffset)/elemSize {
		panic(errChanMakeRange)
	}

	var bufSize uintptr
	if elemSize > 0 && capacity > 0 {
		bufSize = elemSize * uintptr(capacity)
	}

	var state *_chanState
	if bufSize == 0 {
		state = (*_chanState)(alloc(unsafe.Sizeof(_chanState{})))
	} else {
		state = (*_chanState)(alloc(chanStateBufOffset + bufSize))
	}
	state.elemSize = uint32(elemSize)
	if typeHasPointers(channelType.elementType) {
		state.elemHasPtrs = 1
	}
	state.elemInited = 1

	return _channel{
		capacity: capacity,
		chanType: T,
		state:    state,
	}
}

func channelMakeManual(T *_type, capacity int, hasPtrs bool) _channel {
	if capacity < 0 {
		panic(errChanMakeRange)
	}

	channelType := (*_channelTypeData)(T.data)
	elemSize := uintptr(channelType.elementType.size)
	if elemSize > 0 && uintptr(capacity) > ((^uintptr(0)>>1)-chanStateBufOffset)/elemSize {
		panic(errChanMakeRange)
	}

	var bufSize uintptr
	if elemSize > 0 && capacity > 0 {
		bufSize = elemSize * uintptr(capacity)
	}

	var totalSize uintptr
	if bufSize == 0 {
		totalSize = unsafe.Sizeof(_chanState{})
	} else {
		totalSize = chanStateBufOffset + bufSize
	}

	raw := cCalloc(1, totalSize)
	if raw == nil {
		abort()
	}
	state := (*_chanState)(raw)
	state.elemSize = uint32(elemSize)
	state.manual = 1
	if hasPtrs {
		state.elemHasPtrs = 1
		if bufSize > 0 {
			state.root = gcAddRootRange(uintptr(state.buf()), bufSize)
		}
	}
	state.elemInited = 1

	return _channel{
		capacity: capacity,
		chanType: T,
		state:    state,
	}
}

func channelFreeManual(c _channel, checkWaiters bool) {
	if c.state == nil {
		return
	}
	if c.state.manual == 0 {
		panic(plainError("mem.FreeChan: channel was not allocated by mem.MakeChan"))
	}
	if checkWaiters {
		irq := c.state.lockChan()
		hasWaiters := c.state.recvq.first != nil || c.state.sendq.first != nil
		c.state.unlockChan(irq)
		if hasWaiters {
			panic(plainError("mem.FreeChan: channel still has active waiters"))
		}
	}
	if c.state.root != nil {
		gcRemoveRootRange(c.state.root)
		c.state.root = nil
	}
	c.state.manual = 0
	cFree(unsafe.Pointer(c.state))
}

//go:inline
func channelMustNotBeInInterrupt() {
	if InInterrupt() {
		panic(errChanInInterrupt)
	}
}

//go:nowritebarrier
func channelSend(c _channel, val unsafe.Pointer) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		// Send on nil channel blocks forever.
		gopark(unsafe.Pointer(getg()))
		return
	}

	s := c.state
	capU := uint32(c.capacity)
	irq := s.lockChan()

	if s.closed != 0 {
		s.unlockChan(irq)
		panic(errChanSendClosed)
	}

	elemSize, hasPtrs := s.ensureMeta(c)

	// Fast path 1: empty channel (unbuffered or empty buffered) — hand off
	// directly to a waiting receiver (including atomic blocking-select waiters).
	if s.qcount == 0 {
		if sg := s.recvq.dequeue(); sg != nil {
			if elemSize > 0 && sg.elem != nil {
				chanCopyElem(sg.elem, val, elemSize, hasPtrs)
			}
			sg.flags |= sudogFlagSuccess
			peer := sg.g
			s.unlockAndWakePeer(irq, peer, capU == 0)
			return
		}
	}

	// Fast path 2: space available in buffered channel ring.
	if s.qcount < capU {
		if elemSize > 0 {
			chanCopyElem(s.slot(s.sendx), val, elemSize, hasPtrs)
		}
		s.sendx++
		if s.sendx == capU {
			s.sendx = 0
		}
		s.qcount++
		s.unlockChan(irq)
		return
	}

	// Slow path: no waiting receiver and buffer is full (or unbuffered); park.
	g := getg()
	sg := &g.chanSudog
	*sg = sudog{g: g, elem: val}
	s.sendq.enqueue(sg)
	chanPark(s, irq, g)

	if sg.flags&sudogFlagSuccess == 0 {
		panic(errChanSendClosed)
	}
}

// channelReceive receives one value from c. When an element is received and
// dst is non-nil, the element is copied directly into dst while holding the
// channel lock, avoiding any heap allocation on the receive path.
//
//go:nowritebarrier
func channelReceive(c _channel, dst unsafe.Pointer, block bool) bool {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		if !block {
			return false
		}
		// Receive from nil channel blocks forever.
		gopark(unsafe.Pointer(getg()))
		return false
	}

	s := c.state
	capU := uint32(c.capacity)
	irq := s.lockChan()

	elemSize, hasPtrs := s.ensureMeta(c)

	if s.closed != 0 && s.qcount == 0 {
		s.unlockChan(irq)
		if dst != nil && elemSize > 0 {
			chanZeroFast(dst, elemSize)
		}
		return false
	}

	// Fast path 1: buffered channel has at least one queued element.
	if s.qcount > 0 {
		slotPtr := s.slot(s.recvx)
		if elemSize > 0 {
			if dst != nil {
				chanCopyElem(dst, slotPtr, elemSize, hasPtrs)
			}
			if gcEnabled && hasPtrs {
				chanZeroFast(slotPtr, elemSize)
			}
		}
		s.recvx++
		if s.recvx == capU {
			s.recvx = 0
		}
		s.qcount--

		// If a sender was blocked on the full buffer, accept its element now.
		if sg := s.sendq.dequeue(); sg != nil {
			if elemSize > 0 {
				chanCopyElem(s.slot(s.sendx), sg.elem, elemSize, hasPtrs)
			}
			s.sendx++
			if s.sendx == capU {
				s.sendx = 0
			}
			s.qcount++
			sg.flags |= sudogFlagSuccess
			peer := sg.g
			s.unlockAndWakePeer(irq, peer, false)
			return true
		}

		s.unlockChan(irq)
		return true
	}

	// Fast path 2: unbuffered channel (or empty buffered) with a waiting sender.
	if sg := s.sendq.dequeue(); sg != nil {
		if elemSize > 0 && dst != nil {
			chanCopyElem(dst, sg.elem, elemSize, hasPtrs)
		}
		sg.flags |= sudogFlagSuccess
		peer := sg.g
		s.unlockAndWakePeer(irq, peer, capU == 0)
		return true
	}

	if !block {
		s.unlockChan(irq)
		return false
	}

	// Slow path: park on recvq until a sender or close wakes us.
	g := getg()
	sg := &g.chanSudog
	*sg = sudog{g: g, elem: dst}
	s.recvq.enqueue(sg)
	chanPark(s, irq, g)

	if sg.flags&sudogFlagSuccess == 0 {
		if dst != nil && elemSize > 0 {
			chanZeroFast(dst, elemSize)
		}
		return false
	}
	return true
}

// channelReceiveReflect is used only by reflect.Value.Recv / TryRecv, which
// require a heap-allocated element pointer for dynamic Value boxing.
func channelReceiveReflect(c _channel, block bool) (unsafe.Pointer, bool) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		if !block {
			return nil, false
		}
		gopark(unsafe.Pointer(getg()))
		return nil, false
	}

	s := c.state
	irq := s.lockChan()
	elemSize, _ := s.ensureMeta(c)
	if !block {
		ready := s.closed != 0 || s.qcount > 0 || s.sendq.first != nil
		s.unlockChan(irq)
		if !ready {
			return nil, false
		}
	} else {
		s.unlockChan(irq)
	}

	if elemSize == 0 {
		ok := channelReceive(c, nil, block)
		if !ok {
			return nil, false
		}
		return unsafe.Pointer(&zeroChanElem), true
	}

	out := alloc(elemSize)
	if !channelReceive(c, out, block) {
		return nil, false
	}
	return out, true
}

//go:nowritebarrier
func channelClose(c _channel) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		panic(errChanCloseNil)
	}

	s := c.state
	irq := s.lockChan()

	if s.closed != 0 {
		s.unlockChan(irq)
		panic(errChanCloseClosed)
	}

	s.closed = 1

	// Drain both wait queues into a local stack-linked wakeup list while
	// holding the channel lock, then wake all waiting goroutines.
	var wakeHead *sudog
	for {
		sg := s.recvq.dequeue()
		if sg == nil {
			break
		}
		sg.next = wakeHead
		wakeHead = sg
	}
	for {
		sg := s.sendq.dequeue()
		if sg == nil {
			break
		}
		sg.next = wakeHead
		wakeHead = sg
	}

	if !smpEnabled {
		for sg := wakeHead; sg != nil; {
			next := sg.next
			sg.next = nil
			goreadyLockedWakeLocal(unsafe.Pointer(sg.g), false)
			sg = next
		}
		EnableInterrupts(irq)
		return
	}

	atomic.StoreUint32(&s.lock, 0)

	if wakeHead != nil {
		schedulerSpinAcquire()
		var wakeMask uint32
		for sg := wakeHead; sg != nil; {
			next := sg.next
			sg.next = nil
			_, wt := goreadyLockedWakeLocal(unsafe.Pointer(sg.g), false)
			if wt >= 0 {
				wakeMask |= uint32(1) << uint32(wt)
			}
			sg = next
		}
		schedulerSpinRelease()
		EnableInterrupts(irq)
		if wakeMask != 0 {
			for core := uint32(0); core < maxCores; core++ {
				if (wakeMask & (uint32(1) << core)) != 0 {
					wakeCore(core)
				}
			}
		}
	} else {
		EnableInterrupts(irq)
	}
}

func channelLen(c _channel) int {
	if c.state == nil || c.capacity == 0 {
		return 0
	}
	return int(atomic.LoadUint32(&c.state.qcount))
}

func channelCap(c _channel) int {
	return c.capacity
}

func channelRange(c _channel, dst unsafe.Pointer) bool {
	return channelReceive(c, dst, true)
}

// channelSend4 is the register-passed fast path for 4-byte non-pointer channel
// elements (int32, uint32, float32, and 32-bit int/uint/uintptr). It avoids
// caller stack allocas, type-descriptor metadata lookups, generic copy dispatch,
// and write barriers, while remaining 100% compatible with select/reflect.
//
//go:nowritebarrier
func channelSend4(s *_chanState, capInt int, val uint32) {
	channelMustNotBeInInterrupt()

	if s == nil {
		gopark(unsafe.Pointer(getg()))
		return
	}

	capU := uint32(capInt)
	irq := s.lockChan()

	if s.closed != 0 {
		s.unlockChan(irq)
		panic(errChanSendClosed)
	}

	// Fast path 1: empty channel with a waiting receiver.
	if s.qcount == 0 {
		if sg := s.recvq.dequeue(); sg != nil {
			if sg.elem != nil {
				*(*uint32)(sg.elem) = val
			}
			sg.flags |= sudogFlagSuccess
			s.unlockAndWakePeer(irq, sg.g, capU == 0)
			return
		}
	}

	// Fast path 2: space available in buffered channel ring.
	if s.qcount < capU {
		*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = val
		s.sendx++
		if s.sendx == capU {
			s.sendx = 0
		}
		s.qcount++
		s.unlockChan(irq)
		return
	}

	// Slow path: park using g.chanVal4 (zero heap allocation).
	g := getg()
	g.chanVal4 = val
	sg := &g.chanSudog
	*sg = sudog{g: g, elem: unsafe.Pointer(&g.chanVal4)}
	s.sendq.enqueue(sg)
	chanPark(s, irq, g)

	if sg.flags&sudogFlagSuccess == 0 {
		panic(errChanSendClosed)
	}
}

// channelReceive4 is the register-passed blocking receive fast path for 4-byte
// non-pointer channel elements (used by both <-ch and for v := range ch).
//
//go:nowritebarrier
func channelReceive4(s *_chanState, capInt int) (uint32, bool) {
	channelMustNotBeInInterrupt()

	if s == nil {
		gopark(unsafe.Pointer(getg()))
		return 0, false
	}

	capU := uint32(capInt)
	irq := s.lockChan()

	if s.closed != 0 && s.qcount == 0 {
		s.unlockChan(irq)
		return 0, false
	}

	// Fast path 1: buffered channel has at least one queued element.
	if s.qcount > 0 {
		val := *(*uint32)(unsafe.Add(s.buf(), uintptr(s.recvx)<<2))
		s.recvx++
		if s.recvx == capU {
			s.recvx = 0
		}
		s.qcount--

		if sg := s.sendq.dequeue(); sg != nil {
			*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = *(*uint32)(sg.elem)
			s.sendx++
			if s.sendx == capU {
				s.sendx = 0
			}
			s.qcount++
			sg.flags |= sudogFlagSuccess
			s.unlockAndWakePeer(irq, sg.g, false)
			return val, true
		}

		s.unlockChan(irq)
		return val, true
	}

	// Fast path 2: unbuffered (or empty buffered) with a waiting sender.
	if sg := s.sendq.dequeue(); sg != nil {
		val := *(*uint32)(sg.elem)
		sg.flags |= sudogFlagSuccess
		s.unlockAndWakePeer(irq, sg.g, capU == 0)
		return val, true
	}

	// Slow path: park using g.chanVal4 (zero heap allocation).
	g := getg()
	g.chanVal4 = 0
	sg := &g.chanSudog
	*sg = sudog{g: g, elem: unsafe.Pointer(&g.chanVal4)}
	s.recvq.enqueue(sg)
	chanPark(s, irq, g)

	if sg.flags&sudogFlagSuccess == 0 {
		return 0, false
	}
	return g.chanVal4, true
}

// channelTrySend4 is the register-passed, ISR-safe fast path for 1-case
// non-blocking `select { case ch <- val: default: }` on 4-byte non-pointer
// channels. Avoids stack arrays, metadata lookups, and write barriers.
//
//go:nowritebarrier
func channelTrySend4(s *_chanState, capInt int, val uint32) bool {
	if s == nil {
		return false
	}
	capU := uint32(capInt)
	irq := s.lockChan()

	if s.closed != 0 {
		s.unlockChan(irq)
		panic(errChanSendClosed)
	}

	if s.qcount == 0 {
		if sg := s.recvq.dequeue(); sg != nil {
			if sg.elem != nil {
				*(*uint32)(sg.elem) = val
			}
			sg.flags |= sudogFlagSuccess
			s.unlockAndWakePeerISR(irq, sg.g, capU == 0, InInterrupt())
			return true
		}
	}

	if s.qcount < capU {
		*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = val
		s.sendx++
		if s.sendx == capU {
			s.sendx = 0
		}
		s.qcount++
		s.unlockChan(irq)
		return true
	}

	s.unlockChan(irq)
	return false
}

// channelTryRecv4 is the register-passed, ISR-safe fast path for 1-case
// non-blocking `select { case v, ok := <-ch: default: }` on 4-byte non-pointer
// channels. Returns (val, status): 0=default (not ready), 1=closed (ok=false),
// 2=received (ok=true).
//
//go:nowritebarrier
func channelTryRecv4(s *_chanState, capInt int) (uint32, uint8) {
	if s == nil {
		return 0, 0
	}
	capU := uint32(capInt)
	irq := s.lockChan()

	if s.qcount > 0 {
		val := *(*uint32)(unsafe.Add(s.buf(), uintptr(s.recvx)<<2))
		s.recvx++
		if s.recvx == capU {
			s.recvx = 0
		}
		s.qcount--

		if sg := s.sendq.dequeue(); sg != nil {
			*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = *(*uint32)(sg.elem)
			s.sendx++
			if s.sendx == capU {
				s.sendx = 0
			}
			s.qcount++
			sg.flags |= sudogFlagSuccess
			s.unlockAndWakePeerISR(irq, sg.g, false, InInterrupt())
			return val, 2
		}

		s.unlockChan(irq)
		return val, 2
	}

	if sg := s.sendq.dequeue(); sg != nil {
		val := *(*uint32)(sg.elem)
		sg.flags |= sudogFlagSuccess
		s.unlockAndWakePeerISR(irq, sg.g, capU == 0, InInterrupt())
		return val, 2
	}

	if s.closed != 0 {
		s.unlockChan(irq)
		return 0, 1
	}

	s.unlockChan(irq)
	return 0, 0
}

// channelTrySend is the ISR-safe fast path for 1-case non-blocking select sends
// on arbitrary element types.
//
//go:nowritebarrier
func channelTrySend(c _channel, elem unsafe.Pointer) bool {
	s := c.state
	if s == nil {
		return false
	}
	irq := s.lockChan()
	done, closedSend, peer, preferLocal := selectExecLocked(c, true, elem, nil)
	if !done {
		s.unlockChan(irq)
		return false
	}
	if closedSend {
		s.unlockChan(irq)
		panic(errChanSendClosed)
	}
	if peer != nil {
		s.unlockAndWakePeerISR(irq, peer, preferLocal, InInterrupt())
	} else {
		s.unlockChan(irq)
	}
	return true
}

// channelTryRecv is the ISR-safe fast path for 1-case non-blocking select
// receives on arbitrary element types.
//
//go:nowritebarrier
func channelTryRecv(c _channel, elem unsafe.Pointer, recvOkOut *bool) bool {
	s := c.state
	if s == nil {
		return false
	}
	irq := s.lockChan()
	done, _, peer, preferLocal := selectExecLocked(c, false, elem, recvOkOut)
	if !done {
		s.unlockChan(irq)
		return false
	}
	if peer != nil {
		s.unlockAndWakePeerISR(irq, peer, preferLocal, InInterrupt())
	} else {
		s.unlockChan(irq)
	}
	return true
}

//go:inline
//go:nowritebarrier
func selectCaseReady(c _channel, send bool) bool {
	s := c.state
	if s == nil {
		return false
	}
	if send {
		if s.closed != 0 {
			return true
		}
		if c.capacity == 0 {
			return s.recvq.first != nil && s.recvq.hasLiveWaiter()
		}
		return s.qcount < uint32(c.capacity)
	}
	if s.closed != 0 {
		return true
	}
	if c.capacity == 0 {
		return s.sendq.first != nil && s.sendq.hasLiveWaiter()
	}
	return s.qcount > 0
}

// selectCaseMightBeReady is a lock-free pre-filter for SMP non-blocking
// multi-case select. It skips channels that are clearly full/empty without
// acquiring their spinlocks; any candidate is re-verified under s.lockChan().
//
//go:inline
//go:nowritebarrier
func selectCaseMightBeReady(c _channel, send bool) bool {
	s := c.state
	if s == nil {
		return false
	}
	if s.closed != 0 {
		return true
	}
	if send {
		if c.capacity == 0 {
			return s.recvq.first != nil
		}
		return atomic.LoadUint32(&s.qcount) < uint32(c.capacity)
	}
	if c.capacity == 0 {
		return s.sendq.first != nil
	}
	return atomic.LoadUint32(&s.qcount) > 0
}

// lockSelectChannels locks every distinct non-nil channel in cc in ascending
// state-pointer order, storing the sorted case indices in order (only needed
// when smpEnabled && len(cc) > 2). On single-core (!smp) builds, masking
// interrupts once makes the entire select atomic.
//
//go:nowritebarrier
func lockSelectChannels(cc []_channel, order []int) uint32 {
	if !smpEnabled {
		return DisableInterrupts()
	}
	n := len(cc)
	if n == 1 {
		s := cc[0].state
		if s == nil {
			return DisableInterrupts()
		}
		return s.lockChan()
	}
	if n == 2 {
		s0 := cc[0].state
		s1 := cc[1].state
		if s0 == s1 {
			if s0 == nil {
				return DisableInterrupts()
			}
			return s0.lockChan()
		}
		if s0 == nil {
			return s1.lockChan()
		}
		if s1 == nil {
			return s0.lockChan()
		}
		if uintptr(unsafe.Pointer(s0)) > uintptr(unsafe.Pointer(s1)) {
			s0, s1 = s1, s0
		}
		for {
			irq := DisableInterrupts()
			if atomic.CompareAndSwapUint32(&s0.lock, 0, 1) {
				if atomic.CompareAndSwapUint32(&s1.lock, 0, 1) {
					return irq
				}
				atomic.StoreUint32(&s0.lock, 0)
				EnableInterrupts(irq)
				for atomic.LoadUint32(&s1.lock) != 0 {
				}
			} else {
				EnableInterrupts(irq)
				for atomic.LoadUint32(&s0.lock) != 0 {
				}
			}
		}
	}
	for i := 0; i < n; i++ {
		order[i] = i
	}
	// Insertion sort by uintptr(c.state) (n is small, typically 3..8).
	for i := 1; i < n; i++ {
		idx := order[i]
		key := uintptr(unsafe.Pointer(cc[idx].state))
		j := i - 1
		for j >= 0 && uintptr(unsafe.Pointer(cc[order[j]].state)) > key {
			order[j+1] = order[j]
			j--
		}
		order[j+1] = idx
	}
	for {
		irq := DisableInterrupts()
		var prev *_chanState
		acquired := -1
		var contended *_chanState
		for i := 0; i < n; i++ {
			s := cc[order[i]].state
			if s == nil || s == prev {
				continue
			}
			if !atomic.CompareAndSwapUint32(&s.lock, 0, 1) {
				contended = s
				break
			}
			acquired = i
			prev = s
		}
		if contended == nil {
			return irq
		}
		// Release already-acquired locks and re-enable interrupts while spinning
		// so STW IPIs are always serviced immediately.
		prev = nil
		for i := acquired; i >= 0; i-- {
			s := cc[order[i]].state
			if s == nil || s == prev {
				continue
			}
			atomic.StoreUint32(&s.lock, 0)
			prev = s
		}
		EnableInterrupts(irq)
		for atomic.LoadUint32(&contended.lock) != 0 {
		}
	}
}

//go:inline
//go:nowritebarrier
func releaseSelectLocksSMP(cc []_channel, order []int) {
	n := len(cc)
	if n == 1 {
		if s := cc[0].state; s != nil {
			atomic.StoreUint32(&s.lock, 0)
		}
		return
	}
	if n == 2 {
		s0 := cc[0].state
		s1 := cc[1].state
		if s0 != nil {
			atomic.StoreUint32(&s0.lock, 0)
		}
		if s1 != nil && s1 != s0 {
			atomic.StoreUint32(&s1.lock, 0)
		}
		return
	}
	var prev *_chanState
	for i := len(order) - 1; i >= 0; i-- {
		s := cc[order[i]].state
		if s == nil || s == prev {
			continue
		}
		atomic.StoreUint32(&s.lock, 0)
		prev = s
	}
}

//go:inline
//go:nowritebarrier
func unlockSelectChannels(cc []_channel, order []int, irq uint32) {
	if smpEnabled {
		releaseSelectLocksSMP(cc, order)
	}
	EnableInterrupts(irq)
}

//go:nowritebarrier
func parkAndUnlockSelectChannels(cc []_channel, order []int, irq uint32, g *goroutine) {
	if !smpEnabled {
		g.state = goroutineParked
		parkSwitchLocked(g, irq, -1, -1)
		return
	}
	schedulerSpinAcquire()
	g.state = goroutineParked
	releaseSelectLocksSMP(cc, order)
	parkSwitchLocked(g, irq, -1, -1)
}

// selectExecLocked attempts to execute a single select case atomically while
// c.state's lock (and IRQ mask) is held.
//
// Returns:
//   - done=false if the case is not ready (e.g., buffer full/empty with no live
//     waiter, or a multi-select waiter was claimed concurrently on another core).
//   - done=true, closedSend=true if a send targeted a closed channel (caller
//     must unlock and panic with errChanSendClosed).
//   - done=true, closedSend=false if the data transfer completed; peer (if
//     non-nil) must be woken after unlocking.
//
//go:inline
//go:nowritebarrier
func selectExecLocked(c _channel, isSend bool, elem unsafe.Pointer, recvOkOut *bool) (done bool, closedSend bool, peer *goroutine, preferLocal bool) {
	s := c.state
	if s == nil {
		return false, false, nil, false
	}
	capU := uint32(c.capacity)
	elemSize, hasPtrs := s.ensureMeta(c)
	fast4 := elemSize == 4 && !hasPtrs

	if isSend {
		if s.closed != 0 {
			return true, true, nil, false
		}
		if s.qcount == 0 {
			if sg := s.recvq.dequeue(); sg != nil {
				if sg.elem != nil {
					if fast4 {
						*(*uint32)(sg.elem) = *(*uint32)(elem)
					} else if elemSize > 0 {
						chanCopyElem(sg.elem, elem, elemSize, hasPtrs)
					}
				}
				sg.flags |= sudogFlagSuccess
				return true, false, sg.g, capU == 0
			}
		}
		if s.qcount < capU {
			if fast4 {
				*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = *(*uint32)(elem)
			} else if elemSize > 0 {
				chanCopyElem(s.slot(s.sendx), elem, elemSize, hasPtrs)
			}
			s.sendx++
			if s.sendx == capU {
				s.sendx = 0
			}
			s.qcount++
			return true, false, nil, false
		}
		return false, false, nil, false
	}

	// Receive case.
	if s.qcount > 0 {
		if fast4 {
			if elem != nil {
				*(*uint32)(elem) = *(*uint32)(unsafe.Add(s.buf(), uintptr(s.recvx)<<2))
			}
		} else if elemSize > 0 {
			slotPtr := s.slot(s.recvx)
			if elem != nil {
				chanCopyElem(elem, slotPtr, elemSize, hasPtrs)
			}
			if gcEnabled && hasPtrs {
				chanZeroFast(slotPtr, elemSize)
			}
		}
		s.recvx++
		if s.recvx == capU {
			s.recvx = 0
		}
		s.qcount--

		var wakePeer *goroutine
		if sg := s.sendq.dequeue(); sg != nil {
			if fast4 {
				*(*uint32)(unsafe.Add(s.buf(), uintptr(s.sendx)<<2)) = *(*uint32)(sg.elem)
			} else if elemSize > 0 {
				chanCopyElem(s.slot(s.sendx), sg.elem, elemSize, hasPtrs)
			}
			s.sendx++
			if s.sendx == capU {
				s.sendx = 0
			}
			s.qcount++
			sg.flags |= sudogFlagSuccess
			wakePeer = sg.g
		}
		if recvOkOut != nil {
			*recvOkOut = true
		}
		return true, false, wakePeer, false
	}

	if sg := s.sendq.dequeue(); sg != nil {
		if elem != nil {
			if fast4 {
				*(*uint32)(elem) = *(*uint32)(sg.elem)
			} else if elemSize > 0 {
				chanCopyElem(elem, sg.elem, elemSize, hasPtrs)
			}
		}
		sg.flags |= sudogFlagSuccess
		if recvOkOut != nil {
			*recvOkOut = true
		}
		return true, false, sg.g, capU == 0
	}

	if s.closed != 0 {
		if elem != nil {
			if fast4 {
				*(*uint32)(elem) = 0
			} else if elemSize > 0 {
				chanZeroFast(elem, elemSize)
			}
		}
		if recvOkOut != nil {
			*recvOkOut = false
		}
		return true, false, nil, false
	}

	return false, false, nil, false
}

//go:inline
//go:nowritebarrier
func unlockSelectChannelsAndWake(cc []_channel, order []int, irq uint32, peer *goroutine, preferLocal bool, inISR bool) {
	if peer == nil {
		unlockSelectChannels(cc, order, irq)
		return
	}
	if !smpEnabled {
		resched, _ := goreadyLockedWakeLocal(unsafe.Pointer(peer), preferLocal && !inISR)
		EnableInterrupts(irq)
		if inISR && resched {
			gosched()
		}
		return
	}
	releaseSelectLocksSMP(cc, order)
	if !inISR && preferLocal && peer.pinnedCore < 0 &&
		peer.state == goroutineParked && peer.activeCore < 0 {
		slot := &cpus[coreID()]
		if slot.localWake == nil && atomic.LoadUint32(&slot.isIdle) == 0 {
			slot.localWake = peer
			EnableInterrupts(irq)
			return
		}
	}
	schedulerSpinAcquire()
	resched, wakeTarget := goreadyLockedWakeLocal(unsafe.Pointer(peer), preferLocal && !inISR)
	schedulerSpinRelease()
	EnableInterrupts(irq)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	if inISR && resched {
		gosched()
	}
}

//go:nowritebarrier
func channelSelect(chanArr *_channel, sendArr *bool, elemArr *unsafe.Pointer, readyArr *int, waiterArr unsafe.Pointer, count int, hasDefault bool, recvOkOut *bool) int {
	if count == 0 {
		if hasDefault {
			return -1
		}
		channelMustNotBeInInterrupt()
		gopark(unsafe.Pointer(getg()))
		return -1
	}

	cc := unsafe.Slice(chanArr, count)
	ss := unsafe.Slice(sendArr, count)
	elems := unsafe.Slice(elemArr, count)

	// Non-blocking multi-case select (hasDefault == true, including ISR context).
	// Never registers sudogs, so on SMP we probe channels individually under a
	// single lock (with a lock-free pre-filter) instead of sorting & locking all
	// channels simultaneously.
	if hasDefault {
		start := 0
		if count > 1 {
			start = int(cheaprandn(uint32(count)))
		}
		if !smpEnabled {
			irq := DisableInterrupts()
			for step := 0; step < count; step++ {
				i := start + step
				if i >= count {
					i -= count
				}
				done, closedSend, peer, preferLocal := selectExecLocked(cc[i], ss[i], elems[i], recvOkOut)
				if !done {
					continue
				}
				if closedSend {
					EnableInterrupts(irq)
					panic(errChanSendClosed)
				}
				if peer != nil {
					inISR := InInterrupt()
					resched, _ := goreadyLockedWakeLocal(unsafe.Pointer(peer), preferLocal && !inISR)
					EnableInterrupts(irq)
					if inISR && resched {
						gosched()
					}
				} else {
					EnableInterrupts(irq)
				}
				return i
			}
			EnableInterrupts(irq)
			return -1
		}

		// SMP non-blocking multi-case select: lock only candidate channels one at a time.
		for step := 0; step < count; step++ {
			i := start + step
			if i >= count {
				i -= count
			}
			c := cc[i]
			if !selectCaseMightBeReady(c, ss[i]) {
				continue
			}
			s := c.state
			irq := s.lockChan()
			done, closedSend, peer, preferLocal := selectExecLocked(c, ss[i], elems[i], recvOkOut)
			if !done {
				s.unlockChan(irq)
				continue
			}
			if closedSend {
				s.unlockChan(irq)
				panic(errChanSendClosed)
			}
			if peer != nil {
				s.unlockAndWakePeerISR(irq, peer, preferLocal, InInterrupt())
			} else {
				s.unlockChan(irq)
			}
			return i
		}
		return -1
	}

	channelMustNotBeInInterrupt()

	var order []int
	if smpEnabled && count > 2 {
		order = unsafe.Slice(readyArr, count)
	}

	// Pass 1: Lock all distinct channels in ascending address order so the
	// readiness check, atomic transfer, and blocking-select registration are
	// completely race-free.
	irq := lockSelectChannels(cc, order)

	// Pick a random starting offset so every ready case has uniform selection
	// probability when multiple cases are ready simultaneously.
	start := 0
	if count > 1 {
		start = int(cheaprandn(uint32(count)))
	}

	for {
		chosen := -1
		readyCount := 0
		for step := 0; step < count; step++ {
			i := start + step
			if i >= count {
				i -= count
			}
			if selectCaseReady(cc[i], ss[i]) {
				readyCount++
				if readyCount == 1 || cheaprandn(uint32(readyCount)) == 0 {
					chosen = i
				}
			}
		}

		if chosen < 0 {
			break
		}

		done, closedSend, peer, preferLocal := selectExecLocked(cc[chosen], ss[chosen], elems[chosen], recvOkOut)
		if !done {
			// A multi-select waiter on cc[chosen] was claimed concurrently on
			// another core and pruned by dequeue(); rescan under the same locks.
			continue
		}
		if closedSend {
			unlockSelectChannels(cc, order, irq)
			panic(errChanSendClosed)
		}
		unlockSelectChannelsAndWake(cc, order, irq, peer, preferLocal, false)
		return chosen
	}

	// Pass 2: Blocking select — register stack-allocated sudogs with elem
	// pointers on all non-nil channels while still holding all locks, then park
	// with zero busy-spinning. The waker transfers the element directly into or
	// out of waiters[winner].elem before waking us.
	donePtr := (*uint32)(waiterArr)
	*donePtr = 0
	waiters := unsafe.Slice(
		(*sudog)(unsafe.Add(waiterArr, unsafe.Sizeof(uintptr(0)))),
		count,
	)

	g := getg()
	anyRegistered := false
	for step := 0; step < count; step++ {
		i := start + step
		if i >= count {
			i -= count
		}
		c := cc[i]
		if c.state == nil {
			waiters[i] = sudog{}
			continue
		}
		anyRegistered = true
		waiters[i] = sudog{
			g:          g,
			elem:       elems[i],
			selectDone: donePtr,
		}
		if ss[i] {
			c.state.sendq.enqueue(&waiters[i])
		} else {
			c.state.recvq.enqueue(&waiters[i])
		}
	}

	if !anyRegistered {
		// All cases are nil channels -> block forever.
		unlockSelectChannels(cc, order, irq)
		gopark(unsafe.Pointer(g))
		return -1
	}

	parkAndUnlockSelectChannels(cc, order, irq, g)

	// Unlink every non-winning sudog and inspect the winning case's outcome.
	winner := -1
	if !smpEnabled {
		irq = DisableInterrupts()
		for i := 0; i < count; i++ {
			if waiters[i].flags&sudogFlagWon != 0 {
				winner = i
			}
			if waiters[i].flags&sudogFlagInList != 0 {
				c := cc[i]
				if ss[i] {
					c.state.sendq.remove(&waiters[i])
				} else {
					c.state.recvq.remove(&waiters[i])
				}
			}
		}
		EnableInterrupts(irq)
	} else {
		for i := 0; i < count; i++ {
			if waiters[i].flags&sudogFlagWon != 0 {
				winner = i
				break
			}
		}
		for i := 0; i < count; i++ {
			if i == winner {
				continue
			}
			c := cc[i]
			if c.state == nil {
				continue
			}
			s := c.state
			irq2 := s.lockChan()
			if waiters[i].flags&sudogFlagInList != 0 {
				if ss[i] {
					s.sendq.remove(&waiters[i])
				} else {
					s.recvq.remove(&waiters[i])
				}
			}
			s.unlockChan(irq2)
		}
	}

	if winner < 0 {
		return -1
	}
	success := waiters[winner].flags&sudogFlagSuccess != 0
	if ss[winner] {
		if !success {
			panic(errChanSendClosed)
		}
		return winner
	}
	if success {
		if recvOkOut != nil {
			*recvOkOut = true
		}
	} else {
		if elems[winner] != nil && cc[winner].state != nil {
			s := cc[winner].state
			irq2 := s.lockChan()
			elemSize, _ := s.ensureMeta(cc[winner])
			s.unlockChan(irq2)
			if elemSize > 0 {
				chanZeroFast(elems[winner], elemSize)
			}
		}
		if recvOkOut != nil {
			*recvOkOut = false
		}
	}
	return winner
}

//go:inline
func channelIsNil(c _channel) bool {
	return c.state == nil
}
