package net

import (
	"errors"
	"time"
)

// Dialer contains options for connecting to an address.
type Dialer struct {
	// Timeout is the maximum amount of time a dial will wait for
	// a connect to complete.
	Timeout time.Duration

	// Deadline is the absolute point in time after which dials will fail.
	Deadline time.Time

	// LocalAddr is the local address to use when dialing.
	// If nil, a local address is automatically chosen.
	LocalAddr Addr

	// KeepAlive specifies the interval between keep-alive probes
	// for an active network connection.
	KeepAlive time.Duration

	// Resolver, if non-nil, overrides DefaultResolver for hostname lookups.
	Resolver *Resolver
}

// Dial connects to the address on the named network.
//
// Known networks are "tcp", "tcp4", "udp", and "udp4".
//
// The address has the form "host:port". The host may be a literal IPv4
// address (dotted-decimal) or a hostname; hostnames are resolved via
// the Dialer's Resolver (or DefaultResolver if unset).
func (d *Dialer) Dial(network, address string) (Conn, error) {
	switch network {
	case "tcp", "tcp4":
		raddr, err := d.resolveTCPAddr(network, address)
		if err != nil {
			return nil, err
		}

		var laddr *TCPAddr
		if d.LocalAddr != nil {
			var ok bool
			laddr, ok = d.LocalAddr.(*TCPAddr)
			if !ok {
				return nil, errors.New("net: local address type mismatch")
			}
		}

		return d.DialTCP(network, laddr, raddr)
	case "udp", "udp4":
		raddr, err := d.resolveUDPAddr(network, address)
		if err != nil {
			return nil, err
		}

		var laddr *UDPAddr
		if d.LocalAddr != nil {
			var ok bool
			laddr, ok = d.LocalAddr.(*UDPAddr)
			if !ok {
				return nil, errors.New("net: local address type mismatch")
			}
		}

		return d.DialUDP(network, laddr, raddr)
	default:
		return nil, errors.New("net: unknown network " + network)
	}
}

// resolveTCPAddr is like ResolveTCPAddr but accepts hostnames, falling
// back to DNS via the Dialer's Resolver if the host isn't an IP literal.
func (d *Dialer) resolveTCPAddr(network, address string) (*TCPAddr, error) {
	switch network {
	case "tcp", "tcp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}

	host, port, err := splitHostPort(address)
	if err != nil {
		return nil, err
	}

	ip, err := parseIPv4(host)
	if err != nil {
		ip, err = d.resolver().LookupIPv4(host)
		if err != nil {
			return nil, err
		}
	}

	return &TCPAddr{IP: ip, Port: port}, nil
}

// resolveUDPAddr is the UDP counterpart.
func (d *Dialer) resolveUDPAddr(network, address string) (*UDPAddr, error) {
	switch network {
	case "udp", "udp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}

	host, port, err := splitHostPort(address)
	if err != nil {
		return nil, err
	}

	ip, err := parseIPv4(host)
	if err != nil {
		ip, err = d.resolver().LookupIPv4(host)
		if err != nil {
			return nil, err
		}
	}

	return &UDPAddr{IP: ip, Port: port}, nil
}

// resolver returns d.Resolver or DefaultResolver.
func (d *Dialer) resolver() *Resolver {
	if d.Resolver != nil {
		return d.Resolver
	}
	return DefaultResolver
}

func (d *Dialer) computeDeadline() (deadline time.Time, expired bool) {
	if d.Timeout > 0 {
		deadline = time.Now().Add(d.Timeout)
	}
	if !d.Deadline.IsZero() && (deadline.IsZero() || d.Deadline.Before(deadline)) {
		deadline = d.Deadline
	}
	if !deadline.IsZero() && time.Until(deadline) <= 0 {
		return deadline, true
	}
	return deadline, false
}

// DialTCP connects to the remote TCP address.
func (d *Dialer) DialTCP(network string, laddr, raddr *TCPAddr) (*TCPConn, error) {
	switch network {
	case "tcp", "tcp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}
	if raddr == nil {
		return nil, errors.New("net: nil remote address")
	}

	deadline, expired := d.computeDeadline()
	if expired {
		return nil, errDeadlineExceeded
	}

	stackEnsureStartPoll()
	h, local, err := stackTCPDial(raddr, laddr, deadline)
	if err != nil {
		return nil, err
	}
	if local == (TCPAddr{}) && laddr != nil {
		local = *laddr
	}
	return newTCPConn(h, local, *raddr), nil
}

// DialUDP connects to the remote UDP address.
func (d *Dialer) DialUDP(network string, laddr, raddr *UDPAddr) (*UDPConn, error) {
	switch network {
	case "udp", "udp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}
	if raddr == nil {
		return nil, errors.New("net: nil remote address")
	}

	if _, expired := d.computeDeadline(); expired {
		return nil, errDeadlineExceeded
	}

	stackEnsureStartPoll()
	h, local, err := stackUDPOpen(raddr, laddr)
	if err != nil {
		return nil, err
	}
	if local == (UDPAddr{}) && laddr != nil {
		local = *laddr
	}
	return newUDPConn(h, local, raddr), nil
}

// Dial connects to the address on the named network.
// See Dialer.Dial for details.
func Dial(network, address string) (Conn, error) {
	var d Dialer
	return d.Dial(network, address)
}

// DialTimeout acts like Dial but takes a timeout.
func DialTimeout(network, address string, timeout time.Duration) (Conn, error) {
	d := Dialer{Timeout: timeout}
	return d.Dial(network, address)
}

// Listen announces on the local network address.
//
// The network must be "tcp" or "tcp4". An empty host (for example ":8080")
// listens on all available IPv4 addresses (0.0.0.0).
func Listen(network, address string) (Listener, error) {
	switch network {
	case "tcp", "tcp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}

	var laddr *TCPAddr
	if address == "" {
		laddr = &TCPAddr{}
	} else {
		var err error
		laddr, err = ResolveTCPAddr(network, address)
		if err != nil {
			return nil, err
		}
	}
	return ListenTCP(network, laddr)
}

// ListenTCP acts like Listen for TCP networks.
func ListenTCP(network string, laddr *TCPAddr) (*TCPListener, error) {
	switch network {
	case "tcp", "tcp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}
	if laddr == nil {
		laddr = &TCPAddr{}
	}

	stackEnsureStartPoll()
	h, local, err := stackTCPListen(laddr)
	if err != nil {
		return nil, err
	}
	if local == (TCPAddr{}) {
		local = *laddr
	}
	return newTCPListener(h, local), nil
}

// ListenUDP acts like ListenPacket for UDP networks.
func ListenUDP(network string, laddr *UDPAddr) (*UDPConn, error) {
	switch network {
	case "udp", "udp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}
	if laddr == nil {
		laddr = &UDPAddr{}
	}

	stackEnsureStartPoll()
	h, local, err := stackUDPOpen(nil, laddr)
	if err != nil {
		return nil, err
	}
	if local == (UDPAddr{}) {
		local = *laddr
	}
	return newUDPConn(h, local, nil), nil
}

// ListenPacket announces on the local network address for packet-oriented
// networks ("udp" or "udp4").
func ListenPacket(network, address string) (PacketConn, error) {
	switch network {
	case "udp", "udp4":
	default:
		return nil, errors.New("net: unsupported network: " + network)
	}

	var laddr *UDPAddr
	if address == "" {
		laddr = &UDPAddr{}
	} else {
		var err error
		laddr, err = ResolveUDPAddr(network, address)
		if err != nil {
			return nil, err
		}
	}
	return ListenUDP(network, laddr)
}
