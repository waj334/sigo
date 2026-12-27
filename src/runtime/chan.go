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

// _selectRecvWaiter is stack-allocated by ChanSelectOpLowering (4 words per
// select case) and linked into _chanState.selectRecvHead while a blocking
// select is waiting on an unbuffered receive case.
type _selectRecvWaiter struct {
	claimed *uint32
	prev    *_selectRecvWaiter
	next    *_selectRecvWaiter
	inList  uintptr
}

type _chanState struct {
	rindex int
	windex int
	count  int

	mu     mutex
	notify uint32

	// Used only for capacity == 0 rendezvous channels.
	//
	// full means a sender has placed a value in the inline handoff slot and is
	// waiting for a receiver to consume it. sendSeq/deliveredSeq let a sender
	// distinguish:
	//
	//   - my value was received, even if the channel was closed afterward
	//   - channel was closed before my value was received
	sendSeq        uint32
	deliveredSeq   uint32
	recvWaiting    int
	recvReserved   int
	selectRecvHead *_selectRecvWaiter
	root           unsafe.Pointer

	closed bool
	full   bool
	manual bool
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

func (s *_chanState) buf() unsafe.Pointer {
	return unsafe.Add(unsafe.Pointer(s), chanStateBufOffset)
}

func (s *_chanState) wait() {
	st := condEnqueue(&s.notify)
	s.mu.unlock()
	condPark(&s.notify, st)
	s.mu.lock()
}

func (s *_chanState) broadcast() {
	condWake(&s.notify, true)
}

func (s *_chanState) hasUnclaimedSelectRecv() bool {
	for w := s.selectRecvHead; w != nil; w = w.next {
		if atomic.LoadUint32(w.claimed) == 0 {
			return true
		}
	}
	return false
}

func (s *_chanState) claimSelectRecv() bool {
	for w := s.selectRecvHead; w != nil; w = w.next {
		if atomic.CompareAndSwapUint32(w.claimed, 0, 1) {
			return true
		}
	}
	return false
}

func (s *_chanState) addSelectRecvWaiter(w *_selectRecvWaiter) {
	w.prev = nil
	w.next = s.selectRecvHead
	if s.selectRecvHead != nil {
		s.selectRecvHead.prev = w
	}
	s.selectRecvHead = w
	w.inList = 1
}

func (s *_chanState) removeSelectRecvWaiter(w *_selectRecvWaiter) {
	if w.prev != nil {
		w.prev.next = w.next
	} else {
		s.selectRecvHead = w.next
	}
	if w.next != nil {
		w.next.prev = w.prev
	}
	w.prev = nil
	w.next = nil
	w.inList = 0
}

// chanCopyToHeap copies n bytes from src into dst inside a heap-allocated
// _chanState buffer and runs the incremental GC insertion write barrier if a
// mark cycle is active.
//
//go:nowritebarrier
func chanCopyToHeap(dst, src unsafe.Pointer, n uintptr) {
	memcpy(dst, src, n)
	if !gcBarrierActive() {
		return
	}

	d := uintptr(dst)
	if d+n <= gc.heapBase || d >= gc.heapEnd {
		return
	}

	start := (d + gcWordSize - 1) &^ (gcWordSize - 1)
	end := (d + n) &^ (gcWordSize - 1)
	if start >= end {
		return
	}

	if gcBarrierTryLock() {
		for addr := start; addr < end; addr += gcWordSize {
			val := *(*uintptr)(unsafe.Pointer(addr))
			if child := gc.findObject(val); child != nil {
				gc.shade(child)
			}
		}
		gcMu.unlock()
	} else {
		for addr := start; addr < end; addr += gcWordSize {
			gcQueueBarrier(*(*uintptr)(unsafe.Pointer(addr)))
		}
	}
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
	if elemSize > 0 {
		if capacity == 0 {
			// One rendezvous slot. This is not channel capacity; it is only the
			// temporary handoff storage between a blocked sender and receiver.
			bufSize = elemSize
		} else {
			bufSize = elemSize * uintptr(capacity)
		}
	}

	var state *_chanState
	if bufSize == 0 {
		state = (*_chanState)(alloc(unsafe.Sizeof(_chanState{})))
	} else {
		state = (*_chanState)(alloc(chanStateBufOffset + bufSize))
	}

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
	if elemSize > 0 {
		if capacity == 0 {
			bufSize = elemSize
		} else {
			bufSize = elemSize * uintptr(capacity)
		}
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
	state.manual = true
	if hasPtrs && bufSize > 0 {
		state.root = gcAddRootRange(uintptr(state.buf()), bufSize)
	}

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
	if !c.state.manual {
		panic(plainError("mem.FreeChan: channel was not allocated by mem.MakeChan"))
	}
	if checkWaiters {
		c.state.mu.lock()
		hasWaiters := c.state.recvWaiting > 0 || c.state.selectRecvHead != nil || c.state.full
		c.state.mu.unlock()
		if hasWaiters {
			panic(plainError("mem.FreeChan: channel still has active waiters"))
		}
	}
	if c.state.root != nil {
		gcRemoveRootRange(c.state.root)
		c.state.root = nil
	}
	c.state.manual = false
	cFree(unsafe.Pointer(c.state))
}

func channelMustNotBeInInterrupt() {
	if InInterrupt() {
		panic(errChanInInterrupt)
	}
}

func channelElemSize(c _channel) uintptr {
	channelType := (*_channelTypeData)(c.chanType.data)
	return uintptr(channelType.elementType.size)
}

func channelSend(c _channel, val unsafe.Pointer) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		// Send on nil channel blocks forever.
		for {
			gosched()
		}
	}

	s := c.state
	s.mu.lock()

	var closedErr bool
	if c.capacity == 0 {
		closedErr = channelSendUnbuffered(c, val)
	} else {
		closedErr = channelSendBuffered(c, val)
	}

	s.mu.unlock()
	if closedErr {
		panic(errChanSendClosed)
	}
}

func channelSendBuffered(c _channel, val unsafe.Pointer) bool {
	s := c.state
	elemSize := channelElemSize(c)

	if s.closed {
		return true
	}

	for s.count == c.capacity {
		if s.closed {
			return true
		}

		s.wait()
	}

	if s.closed {
		return true
	}

	if elemSize > 0 {
		dst := unsafe.Add(s.buf(), uintptr(s.windex)*elemSize)
		chanCopyToHeap(dst, val, elemSize)
	}

	s.windex = (s.windex + 1) % c.capacity
	s.count++

	// Wake receivers.
	s.broadcast()
	return false
}

func channelSendUnbuffered(c _channel, val unsafe.Pointer) bool {
	s := c.state
	elemSize := channelElemSize(c)

	if s.closed {
		return true
	}

	// Only one sender may occupy the rendezvous slot at a time.
	for s.full {
		if s.closed {
			return true
		}

		s.wait()
	}

	if s.closed {
		return true
	}

	s.sendSeq++
	mySeq := s.sendSeq

	if elemSize > 0 {
		chanCopyToHeap(s.buf(), val, elemSize)
	}
	s.full = true

	// Consume one select-sender reservation if present; otherwise mark one
	// waiting select-receiver as claimed so another select-sender on a sibling
	// channel of the same select does not double-claim that receiver.
	if s.recvReserved > 0 {
		s.recvReserved--
	} else if s.recvWaiting == 0 {
		s.claimSelectRecv()
	}

	// Wake receivers.
	s.broadcast()

	// A zero-capacity send does not complete until a receiver consumes the
	// value. Test delivery by sequence number, not by s.full alone: once our
	// value is taken, another sender may refill the slot before we run again,
	// and waiting on that value would block us until it is received too.
	for int32(s.deliveredSeq-mySeq) < 0 && s.full && !s.closed {
		s.wait()
	}

	// If a receiver consumed this sender's value, the send succeeds even if
	// another sender already advanced deliveredSeq or another goroutine closed
	// the channel before this sender reacquired the lock.
	if int32(s.deliveredSeq-mySeq) >= 0 {
		return false
	}

	// Otherwise the channel was closed before rendezvous completed.
	return true
}

// channelReceive receives one value from c. When an element is received and
// dst is non-nil, the element is copied directly into dst while holding the
// channel lock, avoiding any heap allocation on the receive path.
func channelReceive(c _channel, dst unsafe.Pointer, block bool) bool {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		if !block {
			return false
		}

		// Receive from nil channel blocks forever.
		for {
			gosched()
		}
	}

	s := c.state
	s.mu.lock()

	var ok bool
	if c.capacity == 0 {
		ok = channelReceiveUnbuffered(c, dst, block)
	} else {
		ok = channelReceiveBuffered(c, dst, block)
	}

	s.mu.unlock()
	return ok
}

// channelReceiveReflect is used only by reflect.Value.Recv / TryRecv, which
// require a heap-allocated element pointer for dynamic Value boxing.
func channelReceiveReflect(c _channel, block bool) (unsafe.Pointer, bool) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		if !block {
			return nil, false
		}

		for {
			gosched()
		}
	}

	s := c.state
	s.mu.lock()

	var out unsafe.Pointer
	var ok bool
	if c.capacity == 0 {
		out, ok = channelReceiveUnbufferedAlloc(c, block)
	} else {
		out, ok = channelReceiveBufferedAlloc(c, block)
	}

	s.mu.unlock()
	return out, ok
}

func channelReceiveBuffered(c _channel, dst unsafe.Pointer, block bool) bool {
	s := c.state
	elemSize := channelElemSize(c)

	for s.count == 0 {
		if s.closed {
			return false
		}

		if !block {
			return false
		}

		s.wait()
	}

	if elemSize > 0 {
		src := unsafe.Add(s.buf(), uintptr(s.rindex)*elemSize)
		// Copy out while holding the channel lock so a woken sender cannot
		// overwrite this ring slot before our caller loads the value.
		if dst != nil {
			memcpy(dst, src, elemSize)
		}
		memset(src, 0, elemSize)
	}

	s.rindex = (s.rindex + 1) % c.capacity
	s.count--

	// Wake blocked senders.
	s.broadcast()

	return true
}

func channelReceiveBufferedAlloc(c _channel, block bool) (unsafe.Pointer, bool) {
	s := c.state
	elemSize := channelElemSize(c)

	for s.count == 0 {
		if s.closed || !block {
			return nil, false
		}
		s.wait()
	}

	var out unsafe.Pointer
	if elemSize > 0 {
		src := unsafe.Add(s.buf(), uintptr(s.rindex)*elemSize)
		out = alloc(elemSize)
		memcpy(out, src, elemSize)
		memset(src, 0, elemSize)
	} else {
		out = unsafe.Pointer(&zeroChanElem)
	}

	s.rindex = (s.rindex + 1) % c.capacity
	s.count--
	s.broadcast()
	return out, true
}

func channelReceiveUnbuffered(c _channel, dst unsafe.Pointer, block bool) bool {
	s := c.state
	elemSize := channelElemSize(c)

	if !s.full {
		if s.closed {
			return false
		}

		if !block {
			return false
		}

		s.recvWaiting++

		for !s.full && !s.closed {
			s.wait()
		}

		s.recvWaiting--
		if s.recvReserved > s.recvWaiting {
			s.recvReserved = s.recvWaiting
		}
	}

	if !s.full {
		// Closed while waiting.
		return false
	}

	// Copy out while holding the channel lock so the woken sender (or next
	// sender) cannot overwrite the handoff slot before our caller loads it.
	if elemSize > 0 {
		src := s.buf()
		if dst != nil {
			memcpy(dst, src, elemSize)
		}
		memset(src, 0, elemSize)
	}

	s.deliveredSeq = s.sendSeq
	s.full = false

	// Wake the sender that completed rendezvous, plus any other senders that
	// were waiting for the rendezvous slot.
	s.broadcast()

	return true
}

func channelReceiveUnbufferedAlloc(c _channel, block bool) (unsafe.Pointer, bool) {
	s := c.state
	elemSize := channelElemSize(c)

	if !s.full {
		if s.closed || !block {
			return nil, false
		}
		s.recvWaiting++
		for !s.full && !s.closed {
			s.wait()
		}
		s.recvWaiting--
		if s.recvReserved > s.recvWaiting {
			s.recvReserved = s.recvWaiting
		}
	}

	if !s.full {
		return nil, false
	}

	var out unsafe.Pointer
	if elemSize > 0 {
		src := s.buf()
		out = alloc(elemSize)
		memcpy(out, src, elemSize)
		memset(src, 0, elemSize)
	} else {
		out = unsafe.Pointer(&zeroChanElem)
	}

	s.deliveredSeq = s.sendSeq
	s.full = false
	s.broadcast()
	return out, true
}

func channelClose(c _channel) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		panic(errChanCloseNil)
	}

	s := c.state
	s.mu.lock()

	if s.closed {
		s.mu.unlock()
		panic(errChanCloseClosed)
	}

	s.closed = true

	if c.capacity == 0 {
		// If a sender was waiting for rendezvous completion, cancel that
		// pending handoff. The sender will wake and panic.
		s.full = false
	}

	s.broadcast()
	s.mu.unlock()
}

func channelLen(c _channel) int {
	if c.state == nil {
		return 0
	}

	if c.capacity == 0 {
		// Go's len on an unbuffered channel is always zero.
		return 0
	}

	s := c.state
	s.mu.lock()
	n := s.count
	s.mu.unlock()
	return n
}

func channelCap(c _channel) int {
	return c.capacity
}

func channelRange(c _channel, dst unsafe.Pointer) bool {
	return channelReceive(c, dst, true)
}

func channelSelectUnregister(cc []_channel, waiters []_selectRecvWaiter) {
	for i := range cc {
		if waiters[i].inList != 0 {
			s := cc[i].state
			s.mu.lock()
			s.removeSelectRecvWaiter(&waiters[i])
			s.mu.unlock()
		}
	}
}

// channelSelectCommit reserves a receiver for a select's unbuffered send
// case. claimed is the select's own receive-waiter flag, or nil while it has
// none registered. A registered select claims itself before it reserves a
// receiver: otherwise two selects that each send to the other could claim
// each other's waiters at once, then both block sending with neither left
// to receive. If a sender has already claimed it, the select must take that
// receive instead, so the commit fails.
func channelSelectCommit(c _channel, send bool, claimed *uint32) bool {
	if !send || c.capacity != 0 {
		return true
	}

	s := c.state
	s.mu.lock()
	if s.closed {
		s.mu.unlock()
		return true
	}
	if !s.full {
		if claimed != nil && !atomic.CompareAndSwapUint32(claimed, 0, 1) {
			s.mu.unlock()
			return false
		}
		if s.recvWaiting > s.recvReserved {
			s.recvReserved++
			s.mu.unlock()
			return true
		}
		if s.claimSelectRecv() {
			s.mu.unlock()
			return true
		}
		if claimed != nil {
			atomic.StoreUint32(claimed, 0)
		}
	}
	s.mu.unlock()
	return false
}

func channelSelect(chanArr *_channel, sendArr *bool, readyArr *int, waiterArr unsafe.Pointer, count int, hasDefault bool) int {
	channelMustNotBeInInterrupt()

	cc := unsafe.Slice(chanArr, count)
	ss := unsafe.Slice(sendArr, count)
	rdy := unsafe.Slice(readyArr, count)

	var claimedPtr *uint32
	registered := false
	var waiters []_selectRecvWaiter

	for {
		readyCount := 0

		for i := range cc {
			c := cc[i]
			if c.state == nil {
				continue
			}

			s := c.state
			s.mu.lock()

			send := ss[i]

			if send {
				if s.closed {
					// A send on a closed channel is immediately selected and
					// then panics when the send operation runs.
					rdy[readyCount] = i
					readyCount++
				} else if c.capacity == 0 {
					// Unbuffered send is ready if an unclaimed direct or
					// blocking-select receiver is waiting.
					if !s.full && (s.recvWaiting > s.recvReserved || s.hasUnclaimedSelectRecv()) {
						rdy[readyCount] = i
						readyCount++
					}
				} else if s.count < c.capacity {
					rdy[readyCount] = i
					readyCount++
				}
			} else {
				if c.capacity == 0 {
					if s.full || s.closed {
						rdy[readyCount] = i
						readyCount++
					}
				} else {
					if s.count > 0 || s.closed {
						rdy[readyCount] = i
						readyCount++
					}
				}
			}

			s.mu.unlock()
		}

		if readyCount > 0 {
			chosen := rdy[0]
			if readyCount > 1 {
				chosen = rdy[randn(uint32(readyCount))]
			}
			var self *uint32
			if registered {
				self = claimedPtr
			}
			if !channelSelectCommit(cc[chosen], ss[chosen], self) {
				continue
			}
			if registered {
				channelSelectUnregister(cc, waiters)
			}
			return chosen
		}

		if hasDefault {
			if registered {
				channelSelectUnregister(cc, waiters)
			}
			return -1
		}

		if !registered {
			claimedPtr = (*uint32)(waiterArr)
			*claimedPtr = 0
			waiters = unsafe.Slice(
				(*_selectRecvWaiter)(unsafe.Add(waiterArr, unsafe.Sizeof(uintptr(0)))),
				count,
			)
			for i := range cc {
				waiters[i] = _selectRecvWaiter{}
				if !ss[i] && cc[i].state != nil && cc[i].capacity == 0 {
					waiters[i].claimed = claimedPtr
					s := cc[i].state
					s.mu.lock()
					s.addSelectRecvWaiter(&waiters[i])
					s.mu.unlock()
				}
			}
			registered = true
		} else if atomic.LoadUint32(claimedPtr) != 0 {
			// A sender claimed us (or placed s.full), or another receiver stole
			// s.full before we ran. Yield once if the select-sender is still on
			// its way into channelSendUnbuffered; only clear claimed if none of
			// our unbuffered receive channels became full.
			gosched()
			anyFull := false
			for i := range cc {
				if !ss[i] && cc[i].state != nil && cc[i].capacity == 0 {
					s := cc[i].state
					s.mu.lock()
					if s.full || s.closed {
						anyFull = true
					}
					s.mu.unlock()
					if anyFull {
						break
					}
				}
			}
			if !anyFull {
				atomic.StoreUint32(claimedPtr, 0)
			}
			continue
		}

		gosched()
	}
}

//go:inline
func channelIsNil(c _channel) bool {
	return c.state == nil
}
