//go:build !enable_tls

package tls

import (
	"net"
	"time"
)

//sigo:export tls.implDial
//sigo:linkage weak
func implDial(network, addr string, cfg *Config, deadline time.Time) (uint32, error) {
	_, _, _, _ = network, addr, cfg, deadline
	return 0, ErrTLSDisabled
}

//sigo:export tls.implClient
//sigo:linkage weak
func implClient(conn net.Conn, cfg *Config) (uint32, error) {
	_, _ = conn, cfg
	return 0, ErrTLSDisabled
}

//sigo:export tls.implHandshake
//sigo:linkage weak
func implHandshake(h uint32, deadline time.Time) error {
	_, _ = h, deadline
	return ErrTLSDisabled
}

//sigo:export tls.implRead
//sigo:linkage weak
func implRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, ErrTLSDisabled
}

//sigo:export tls.implWrite
//sigo:linkage weak
func implWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, ErrTLSDisabled
}

//sigo:export tls.implClose
//sigo:linkage weak
func implClose(h uint32) error {
	_ = h
	return ErrTLSDisabled
}

//sigo:export tls.implState
//sigo:linkage weak
func implState(h uint32) ConnectionState {
	_ = h
	return ConnectionState{}
}
