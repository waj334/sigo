package net

import (
	"errors"
	"time"
)

// Resolver performs DNS lookups through the active network backend.
//
// A zero Resolver is usable. Configure Timeout to override the default (5s).
type Resolver struct {
	// Timeout is the maximum time a LookupIPv4 call will wait for an answer.
	// Zero means defaultDNSTimeout (5s).
	Timeout time.Duration

	// lookupFn overrides the backend lookup when non-nil (used by tests).
	lookupFn func(name string, timeout time.Duration) ([4]byte, error)
}

const defaultDNSTimeout = 5 * time.Second

// DefaultResolver is the package-level Resolver used by LookupIPv4 and
// by the Dialer when given a hostname.
var DefaultResolver = &Resolver{}

// DNS-related sentinel errors.
var (
	ErrDNSNotConfigured = errors.New("net: no DNS server configured (DHCP not complete?)")
	ErrDNSTimeout       = errors.New("net: DNS lookup timed out")
	ErrDNSNotFound      = errors.New("net: host not found")
	ErrDNSFailed        = errors.New("net: DNS lookup failed")
)

// LookupIPv4 resolves name to a single IPv4 address.
//
// If name is already a dotted-decimal IPv4 literal, it is parsed and returned
// with no DNS traffic. Otherwise the linked network backend's resolver is used.
func (r *Resolver) LookupIPv4(name string) ([4]byte, error) {
	if ip, err := parseIPv4(name); err == nil {
		return ip, nil
	}

	if len(name) == 0 || len(name) > 253 {
		return [4]byte{}, ErrDNSFailed
	}

	timeout := defaultDNSTimeout
	if r != nil && r.Timeout > 0 {
		timeout = r.Timeout
	}

	if r != nil && r.lookupFn != nil {
		return r.lookupFn(name, timeout)
	}
	stackEnsureStartPoll()
	return stackLookupIPv4(name, time.Now().Add(timeout))
}

// LookupIPv4 resolves name to a single IPv4 address using DefaultResolver.
func LookupIPv4(name string) ([4]byte, error) {
	return DefaultResolver.LookupIPv4(name)
}
