package net

import (
	"time"
)

const (
	timerServiceInterval = 250 * time.Millisecond
)

var (
	opChan   chan operation
	rxNotify chan struct{}
)

type operation struct {
	fn   func()
	done chan struct{}
}

func init() {
	opChan = make(chan operation, 1)
	rxNotify = make(chan struct{}, 1)

	// Init the LWIP stack.
	lwipInit()
}

func queueOperation(fn func()) {
	op := operation{
		fn:   fn,
		done: make(chan struct{}, 1),
	}

	// Submit the operation to the queue.
	opChan <- op

	// Park this goroutine until this operation is processed.
	<-op.done
}

//sigo:stacksize 16384
func Poll() {
	ticker := time.NewTicker(timerServiceInterval)
	for {
		// Service pending operations before anything else.
		select {
		case op := <-opChan:
			op.fn()
			op.done <- struct{}{}
			continue
		default:
		}

		// Service lwip timers on each tick.
		select {
		case <-ticker.C:
			lwipSysCheckTimeouts()
			continue
		default:
		}

		// Drain one frame per interface per iteration so that opChan and the
		// timer check are visited between every frame (feedFrame can block via
		// goNetifLinkoutput → SendEthernet waiting for TX credits).
		drained := false
		for _, ni := range interfaces {
			select {
			case frame := <-ni.rx:
				ni.feedFrame(frame)
				frame.Release()
				drained = true
			default:
			}
		}
		if drained {
			continue
		}

		// Nothing ready: park until an operation, timer tick, or RX frame arrives.
		select {
		case op := <-opChan:
			op.fn()
			op.done <- struct{}{}
		case <-ticker.C:
			lwipSysCheckTimeouts()
		case <-rxNotify:
		}
	}
}
