package runtime

import (
	"sync"
	"unsafe"
)

type _channel struct {
	capacity int
	chanType *_type
	state    *_chanState
}

type _chanState struct {
	buffer unsafe.Pointer

	rindex int
	windex int
	count  int

	cond *sync.Cond
	mu   sync.Mutex

	closed bool

	// Used only for capacity == 0 rendezvous channels.
	//
	// full means a sender has placed a value in buffer and is waiting for a
	// receiver to consume it. sendSeq/deliveredSeq let a sender distinguish:
	//
	//   - my value was received, even if the channel was closed afterward
	//   - channel was closed before my value was received
	//
	full              bool
	sendSeq           uint32
	deliveredSeq      uint32
	recvWaiting       int
	selectRecvWaiting int
}

var zeroChanElem byte

func channelMake(T *_type, capacity int) _channel {
	if capacity < 0 {
		panic(plainError("makechan: size out of range"))
	}

	channelType := (*_channelTypeData)(T.data)
	elemSize := uintptr(channelType.elementType.size)
	if elemSize > 0 && uintptr(capacity) > (^uintptr(0)>>1)/elemSize {
		panic(plainError("makechan: size out of range"))
	}

	var buffer unsafe.Pointer
	if elemSize > 0 {
		if capacity == 0 {
			// One rendezvous slot. This is not channel capacity; it is only the
			// temporary handoff storage between a blocked sender and receiver.
			buffer = alloc(elemSize)
		} else {
			buffer = alloc(elemSize * uintptr(capacity))
		}
	}

	state := &_chanState{
		buffer: buffer,
	}

	state.cond = sync.NewCond(&state.mu)

	return _channel{
		capacity: capacity,
		chanType: T,
		state:    state,
	}
}

func channelMustNotBeInInterrupt() {
	if InInterrupt() {
		panic(plainError("channel operation from interrupt context"))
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
	s.cond.L.Lock()

	var closedErr bool
	if c.capacity == 0 {
		closedErr = channelSendUnbuffered(c, val)
	} else {
		closedErr = channelSendBuffered(c, val)
	}

	s.cond.L.Unlock()
	if closedErr {
		panic(plainError("send on closed channel"))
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

		s.cond.Wait()
	}

	if s.closed {
		return true
	}

	if elemSize > 0 {
		dst := unsafe.Add(s.buffer, uintptr(s.windex)*elemSize)
		memcpy(dst, val, elemSize)
	}

	s.windex = (s.windex + 1) % c.capacity
	s.count++

	// Wake receivers.
	s.cond.Broadcast()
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

		s.cond.Wait()
	}

	if s.closed {
		return true
	}

	s.sendSeq++
	mySeq := s.sendSeq

	if elemSize > 0 {
		memcpy(s.buffer, val, elemSize)
	}
	s.full = true

	// Wake receivers.
	s.cond.Broadcast()

	// A zero-capacity send does not complete until a receiver consumes the
	// value.
	for s.full && !s.closed {
		s.cond.Wait()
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

func channelReceive(c _channel, block bool) (unsafe.Pointer, bool) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		if !block {
			return nil, false
		}

		// Receive from nil channel blocks forever.
		for {
			gosched()
		}
	}

	s := c.state
	s.cond.L.Lock()

	var result unsafe.Pointer
	var ok bool

	if c.capacity == 0 {
		result, ok = channelReceiveUnbuffered(c, block)
	} else {
		result, ok = channelReceiveBuffered(c, block)
	}

	s.cond.L.Unlock()
	return result, ok
}

func channelReceiveBuffered(c _channel, block bool) (unsafe.Pointer, bool) {
	s := c.state
	elemSize := channelElemSize(c)

	for s.count == 0 {
		if s.closed {
			return nil, false
		}

		if !block {
			return nil, false
		}

		s.cond.Wait()
	}

	var out unsafe.Pointer
	if elemSize > 0 {
		src := unsafe.Add(s.buffer, uintptr(s.rindex)*elemSize)
		// Copy out while holding the channel lock so a woken sender cannot
		// overwrite this ring slot before our caller loads the value.
		out = alloc(elemSize)
		memcpy(out, src, elemSize)
	} else {
		out = unsafe.Pointer(&zeroChanElem)
	}

	s.rindex = (s.rindex + 1) % c.capacity
	s.count--

	// Wake blocked senders.
	s.cond.Broadcast()

	return out, true
}

func channelReceiveUnbuffered(c _channel, block bool) (unsafe.Pointer, bool) {
	s := c.state
	elemSize := channelElemSize(c)

	if !s.full {
		if s.closed {
			return nil, false
		}

		if !block {
			return nil, false
		}

		s.recvWaiting++

		for !s.full && !s.closed {
			s.cond.Wait()
		}

		s.recvWaiting--
	}

	if !s.full {
		// Closed while waiting.
		return nil, false
	}

	// Copy out while holding the channel lock so the woken sender (or next
	// sender) cannot overwrite s.buffer before our caller loads the value.
	var out unsafe.Pointer
	if elemSize > 0 {
		out = alloc(elemSize)
		memcpy(out, s.buffer, elemSize)
	} else {
		out = unsafe.Pointer(&zeroChanElem)
	}

	s.deliveredSeq = s.sendSeq
	s.full = false

	// Wake the sender that completed rendezvous, plus any other senders that
	// were waiting for the rendezvous slot.
	s.cond.Broadcast()

	return out, true
}

func channelClose(c _channel) {
	channelMustNotBeInInterrupt()

	if c.state == nil {
		panic(plainError("close of nil channel"))
	}

	s := c.state
	s.cond.L.Lock()

	if s.closed {
		s.cond.L.Unlock()
		panic(plainError("close of closed channel"))
	}

	s.closed = true

	if c.capacity == 0 {
		// If a sender was waiting for rendezvous completion, cancel that
		// pending handoff. The sender will wake and panic.
		s.full = false
	}

	s.cond.Broadcast()
	s.cond.L.Unlock()
}

func channelLen(c _channel) int {
	if c.state == nil {
		return 0
	}

	s := c.state
	s.cond.L.Lock()

	var n int
	if c.capacity == 0 {
		// Go's len on an unbuffered channel is always zero.
		n = 0
	} else {
		n = s.count
	}

	s.cond.L.Unlock()
	return n
}

func channelCap(c _channel) int {
	return c.capacity
}

func channelRange(c _channel) (unsafe.Pointer, bool) {
	return channelReceive(c, true)
}

func channelSelect(chanArr *_channel, sendArr *bool, readyArr *int, count int, hasDefault bool) int {
	channelMustNotBeInInterrupt()

	cc := unsafe.Slice(chanArr, count)
	ss := unsafe.Slice(sendArr, count)
	rdy := unsafe.Slice(readyArr, count)

	registered := false
	unregister := func() {
		if !registered {
			return
		}
		for i := range cc {
			if !ss[i] && cc[i].state != nil && cc[i].capacity == 0 {
				s := cc[i].state
				s.cond.L.Lock()
				s.selectRecvWaiting--
				s.cond.L.Unlock()
			}
		}
		registered = false
	}

	for {
		readyCount := 0

		for i := range cc {
			c := cc[i]
			if c.state == nil {
				continue
			}

			s := c.state
			s.cond.L.Lock()

			send := ss[i]

			if send {
				if s.closed {
					// A send on a closed channel is immediately selected and
					// then panics when the send operation runs.
					rdy[readyCount] = i
					readyCount++
				} else if c.capacity == 0 {
					// Unbuffered send is ready if a receiver (direct or in
					// another blocking select) is waiting.
					if (s.recvWaiting+s.selectRecvWaiting) > 0 && !s.full {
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

			s.cond.L.Unlock()
		}

		if readyCount == 1 {
			unregister()
			return rdy[0]
		}

		if readyCount > 1 {
			unregister()
			return rdy[randn(uint32(readyCount))]
		}

		if hasDefault {
			unregister()
			return -1
		}

		if !registered {
			for i := range cc {
				if !ss[i] && cc[i].state != nil && cc[i].capacity == 0 {
					s := cc[i].state
					s.cond.L.Lock()
					s.selectRecvWaiting++
					s.cond.L.Unlock()
				}
			}
			registered = true
		}

		gosched()
	}
}

func channelIsNil(c _channel) bool {
	return c.state == nil
}
