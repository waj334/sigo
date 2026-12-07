package lwip

import (
	"errors"
	"net"
	"nonstandard"
	"sync"
	"time"
	"unsafe"
)

type dnsRequest struct {
	name      string
	nameC     []byte
	addr      [4]byte
	failed    bool
	done      chan struct{}
	abandoned bool
}

type dnsSlot struct {
	mu      sync.Mutex
	inUse   bool
	request dnsRequest
}

const (
	maxDNSSlots       = 8
	defaultDNSTimeout = 5 * time.Second
)

var dnsSlots [maxDNSSlots]dnsSlot

func acquireDNSSlot() int {
	for i := 0; i < maxDNSSlots; i++ {
		dnsSlots[i].mu.Lock()
		if !dnsSlots[i].inUse {
			dnsSlots[i].inUse = true
			dnsSlots[i].request.failed = false
			dnsSlots[i].request.abandoned = false
			dnsSlots[i].request.addr = [4]byte{}
			if dnsSlots[i].request.done == nil {
				dnsSlots[i].request.done = make(chan struct{}, 1)
			} else {
				select {
				case <-dnsSlots[i].request.done:
				default:
				}
			}
			dnsSlots[i].mu.Unlock()
			return i
		}
		dnsSlots[i].mu.Unlock()
	}
	return -1
}

func releaseDNSSlot(idx int) {
	dnsSlots[idx].mu.Lock()
	dnsSlots[idx].inUse = false
	dnsSlots[idx].mu.Unlock()
}

// LookupIPv4 resolves name using lwIP's built-in DNS client.
func LookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	ensureInit()

	timeout := defaultDNSTimeout
	if !deadline.IsZero() {
		timeout = time.Until(deadline)
		if timeout <= 0 {
			return [4]byte{}, net.ErrDNSTimeout
		}
	}

	if dnsGetServerV4(0) == ([4]byte{}) {
		return [4]byte{}, net.ErrDNSNotConfigured
	}

	idx := acquireDNSSlot()
	if idx < 0 {
		return [4]byte{}, errors.New("lwip: DNS slot pool full")
	}

	slot := &dnsSlots[idx]
	req := &slot.request

	needed := len(name) + 1
	if cap(req.nameC) < needed {
		req.nameC = make([]byte, needed)
	} else {
		req.nameC = req.nameC[:needed]
	}
	copy(req.nameC, name)
	req.nameC[len(name)] = 0
	req.name = name

	var addr ipAddr
	var issueErr lwipError
	queueOperation(func() {
		issueErr = dnsGetHostByName(
			unsafe.Pointer(&req.nameC[0]),
			&addr,
			nonstandard.PointerOf(dnsFound),
			unsafe.Pointer(req),
		)
		if issueErr == errOk {
			req.addr = ipAddrGetV4(&addr)
		}
	})

	switch issueErr {
	case errOk:
		ip := req.addr
		releaseDNSSlot(idx)
		return ip, nil
	case errInProgress:
	default:
		releaseDNSSlot(idx)
		return [4]byte{}, net.ErrDNSFailed
	}

	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-req.done:
		slot.mu.Lock()
		ip := req.addr
		failed := req.failed
		slot.mu.Unlock()
		releaseDNSSlot(idx)
		if failed {
			return [4]byte{}, net.ErrDNSNotFound
		}
		return ip, nil

	case <-timer.C:
		slot.mu.Lock()
		select {
		case <-req.done:
			ip := req.addr
			failed := req.failed
			slot.mu.Unlock()
			releaseDNSSlot(idx)
			if failed {
				return [4]byte{}, net.ErrDNSNotFound
			}
			return ip, nil
		default:
			req.abandoned = true
			slot.mu.Unlock()
			return [4]byte{}, net.ErrDNSTimeout
		}
	}
}

//go:export dnsFound dns_found_callback
func dnsFound(name unsafe.Pointer, ipaddr *ipAddr, arg unsafe.Pointer) {
	_ = name
	req := (*dnsRequest)(arg)

	var slot *dnsSlot
	slotIdx := -1
	for i := 0; i < maxDNSSlots; i++ {
		if &dnsSlots[i].request == req {
			slot = &dnsSlots[i]
			slotIdx = i
			break
		}
	}
	if slot == nil {
		return
	}

	slot.mu.Lock()
	if req.abandoned {
		slot.mu.Unlock()
		releaseDNSSlot(slotIdx)
		return
	}

	if ipaddr == nil {
		req.failed = true
	} else {
		req.addr = ipAddrGetV4(ipaddr)
	}
	slot.mu.Unlock()

	select {
	case req.done <- struct{}{}:
	default:
	}
}
