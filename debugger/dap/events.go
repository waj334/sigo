package dap

import "sync"

// eventQueue hands GDB's events to one goroutine in the order GDB sent
// them, without ever blocking the reader: a "continued" handled after the
// "stopped" that followed it would leave the session running with the
// target halted.
type eventQueue struct {
	mu     sync.Mutex
	queue  []*Message
	closed bool
	ready  chan struct{}
}

func newEventQueue() *eventQueue {
	return &eventQueue{ready: make(chan struct{}, 1)}
}

func (q *eventQueue) push(m *Message) {
	q.mu.Lock()
	q.queue = append(q.queue, m)
	q.mu.Unlock()
	q.signal()
}

// close ends run once the events queued so far are handled.
func (q *eventQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	q.signal()
}

func (q *eventQueue) signal() {
	select {
	case q.ready <- struct{}{}:
	default:
	}
}

// run calls handle for each event, in order, until the queue is closed
// and empty.
func (q *eventQueue) run(handle func(*Message)) {
	for {
		q.mu.Lock()
		batch, closed := q.queue, q.closed
		q.queue = nil
		q.mu.Unlock()
		for _, m := range batch {
			handle(m)
		}
		if len(batch) == 0 {
			if closed {
				return
			}
			<-q.ready
		}
	}
}
