// Package bind exports strong net.stack* definitions backed by net/backend/lwip.
// Import this package for its side effects to select lwIP as the firmware's
// network stack:
//
//	import _ "net/backend/lwip/bind"
package bind

import (
	"net"
	"net/backend/lwip"
	"time"
)

//sigo:export net.stackTCPDial
func stackTCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	return lwip.TCPDial(raddr, laddr, deadline)
}

//sigo:export net.stackTCPListen
func stackTCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	return lwip.TCPListen(laddr)
}

//sigo:export net.stackTCPAccept
func stackTCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	return lwip.TCPAccept(lh, deadline)
}

//sigo:export net.stackTCPRead
func stackTCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	return lwip.TCPRead(h, b, deadline)
}

//sigo:export net.stackTCPWrite
func stackTCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	return lwip.TCPWrite(h, b, deadline)
}

//sigo:export net.stackTCPClose
func stackTCPClose(h uint32) error {
	return lwip.TCPClose(h)
}

//sigo:export net.stackUDPOpen
func stackUDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	return lwip.UDPOpen(raddr, laddr)
}

//sigo:export net.stackUDPReadFrom
func stackUDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	return lwip.UDPReadFrom(h, b, deadline)
}

//sigo:export net.stackUDPWriteTo
func stackUDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	return lwip.UDPWriteTo(h, b, to, deadline)
}

//sigo:export net.stackUDPClose
func stackUDPClose(h uint32) error {
	return lwip.UDPClose(h)
}

//sigo:export net.stackLookupIPv4
func stackLookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	return lwip.LookupIPv4(name, deadline)
}

//sigo:export net.stackEnsureStartPoll
func stackEnsureStartPoll() {
	lwip.EnsureStartPoll()
}

//sigo:export net.stackWake
func stackWake() {
	lwip.Wake()
}
