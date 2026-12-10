package lwip

import (
	"fmt"
	"net/device"
	"sync"
	"sync/atomic"
	"time"
)

const timerServiceInterval = 250 * time.Millisecond

var (
	initOnce    sync.Once
	pollStarted atomic.Uint32
	opChan      chan operation
	rxNotify    chan struct{}
	interfaces  []*NetInterface
)

type operation struct {
	fn   func()
	done chan struct{}
	tcp  *tcpOperation
}

func (op operation) execute() {
	if op.tcp != nil {
		executeTCPOperation(op.tcp)
	} else {
		op.fn()
	}
	op.done <- struct{}{}
}

func ensureInit() {
	initOnce.Do(initCore)
}

func initCore() {
	opChan = make(chan operation, 1)
	rxNotify = make(chan struct{}, 1)
	tcpOperationDone = make(chan struct{}, 1)
	lwipInit()
}

func queueOperation(fn func()) {
	EnsureStartPoll()
	op := operation{
		fn:   fn,
		done: make(chan struct{}, 1),
	}
	opChan <- op
	<-op.done
}

// EnsureStartPoll starts the lwIP background polling goroutine if it is not
// already running. It is idempotent and invoked automatically by
// RegisterNetDevice and by the net package via net.stackEnsureStartPoll.
func EnsureStartPoll() {
	ensureInit()
	if pollStarted.CompareAndSwap(0, 1) {
		//sigo:stacksize 16384
		go pollLoop()
	}
}

// Wake nudges the Poll goroutine if it is parked idle.
func Wake() {
	if rxNotify == nil {
		return
	}
	select {
	case rxNotify <- struct{}{}:
	default:
	}
}

// RegisterNetDevice initializes lwIP if needed, creates an lwIP netif backed by
// dev, brings it up, and starts DHCP. Safe to call multiple times for different
// devices.
func RegisterNetDevice(dev device.NetDevice) *NetInterface {
	ensureInit()
	ni := &NetInterface{
		device: dev,
		rx:     make(chan device.RxFrame, 8),
	}

	dev.SetRxCallback(func(frame device.RxFrame) {
		select {
		case ni.rx <- frame:
			select {
			case rxNotify <- struct{}{}:
			default:
			}
		default:
			frame.Release()
			fmt.Printf("[LWIP] RX drop (ch full), len=%d\n", len(frame.Data))
		}
	})

	queueOperation(func() {
		ni.init()
		interfaces = append(interfaces, ni)
	})

	return ni
}

// Poll drives lwIP operations, timers, and received Ethernet frames on the
// calling goroutine if the background poller has not already been started.
// Calling Poll explicitly is optional because RegisterNetDevice and the net
// stack call EnsureStartPoll automatically.
//
//sigo:stacksize 16384
func Poll() {
	ensureInit()
	if !pollStarted.CompareAndSwap(0, 1) {
		return
	}
	pollLoop()
}

//sigo:stacksize 16384
func pollLoop() {
	ticker := time.NewTicker(timerServiceInterval)
	for {
		select {
		case op := <-opChan:
			op.execute()
			continue
		default:
		}

		select {
		case <-ticker.C:
			lwipSysCheckTimeouts()
			continue
		default:
		}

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

		select {
		case op := <-opChan:
			op.execute()
		case <-ticker.C:
			lwipSysCheckTimeouts()
		case <-rxNotify:
		}
	}
}
