//go:build enable_tls

package tls

import (
	"errors"
	"io"
	"net"
	"os"
	"sync"
	"time"
	"unsafe"
)

const maxMbedSessions = 8

type mbedSession struct {
	ioMu sync.Mutex

	stateMu           sync.Mutex
	inUse             bool
	closed            bool
	gen               uint16
	handshakeComplete bool
	handshakeErr      error
	connState         ConnectionState

	conn       net.Conn
	config     *Config
	serverName string
	sessionKey string

	compiled  *compiledConfig
	raw       unsafe.Pointer
	bioErr    error
	verifyErr error
	peerCerts [][]byte
}

var (
	mbedTableMu  sync.Mutex
	mbedSessions [maxMbedSessions]mbedSession
)

func packMbedHandle(idx int, gen uint16) uint32 {
	return (uint32(gen&0x7FFF) << 16) | uint32(idx&0xFFFF)
}

func lookupMbedSession(h uint32) (*mbedSession, uint16, bool) {
	if h > net.MaxStackHandle {
		return nil, 0, false
	}
	idx := int(h & 0xFFFF)
	gen := uint16((h >> 16) & 0x7FFF)
	if idx < 0 || idx >= maxMbedSessions {
		return nil, 0, false
	}
	return &mbedSessions[idx], gen, true
}

func allocMbedSession(conn net.Conn, cfg *Config, serverName, sessionKey string) (uint32, error) {
	mbedTableMu.Lock()
	defer mbedTableMu.Unlock()

	for i := 0; i < maxMbedSessions; i++ {
		s := &mbedSessions[i]
		s.stateMu.Lock()
		if !s.inUse {
			s.gen = (s.gen + 1) & 0x7FFF
			if s.gen == 0 {
				s.gen = 1
			}
			s.inUse = true
			s.closed = false
			s.handshakeComplete = false
			s.handshakeErr = nil
			s.connState = ConnectionState{}
			s.conn = conn
			s.config = cfg
			s.serverName = serverName
			s.sessionKey = sessionKey
			s.compiled = nil
			s.raw = nil
			s.bioErr = nil
			s.verifyErr = nil
			s.peerCerts = nil
			gen := s.gen
			s.stateMu.Unlock()
			return packMbedHandle(i, gen), nil
		}
		s.stateMu.Unlock()
	}
	return 0, errors.New("tls: session table full")
}

func (s *mbedSession) isClosedForGen(gen uint16) bool {
	s.stateMu.Lock()
	bad := !s.inUse || s.gen != gen || s.closed
	s.stateMu.Unlock()
	return bad
}

func (s *mbedSession) isHandshakeCompleteForGen(gen uint16) bool {
	s.stateMu.Lock()
	done := s.inUse && s.gen == gen && !s.closed && s.handshakeComplete
	s.stateMu.Unlock()
	return done
}

func (s *mbedSession) setHandshakeErr(err error) {
	s.stateMu.Lock()
	s.handshakeErr = err
	s.stateMu.Unlock()
}

func (s *mbedSession) saveSessionLocked() {
	if s.config == nil || s.config.SessionCache == nil || s.sessionKey == "" || s.raw == nil {
		return
	}
	if data, ok := sigoSessionSave(s.raw); ok && len(data) > 0 {
		s.config.SessionCache.Put(s.sessionKey, &ClientSessionState{ticket: data})
	}
}

func (s *mbedSession) freeNativeLocked() {
	if s.raw != nil {
		sigoConnFree(s.raw)
		s.raw = nil
	}
	if s.compiled != nil {
		s.compiled.release()
		s.compiled = nil
	}
	s.peerCerts = nil
}

//sigo:export tls.implDial
//sigo:linkage weak
func implDial(network, addr string, cfg *Config, deadline time.Time) (uint32, error) {
	ensureMbedInit()

	var d net.Dialer
	if !deadline.IsZero() {
		d.Deadline = deadline
	}
	rawConn, err := d.Dial(network, addr)
	if err != nil {
		return 0, err
	}

	if cfg == nil {
		cfg = &Config{}
	}
	serverName := cfg.ServerName
	if serverName == "" {
		serverName = extractHost(addr)
	}

	h, err := allocMbedSession(rawConn, cfg, serverName, addr)
	if err != nil {
		_ = rawConn.Close()
		return 0, err
	}

	if err := implHandshake(h, deadline); err != nil {
		_ = implClose(h)
		return 0, err
	}

	if !deadline.IsZero() {
		if err := rawConn.SetDeadline(time.Time{}); err != nil {
			_ = implClose(h)
			return 0, err
		}
	}

	return h, nil
}

//sigo:export tls.implClient
//sigo:linkage weak
func implClient(conn net.Conn, cfg *Config) (uint32, error) {
	ensureMbedInit()
	if cfg == nil {
		cfg = &Config{}
	}
	sessionKey := cfg.ServerName
	if conn != nil && conn.RemoteAddr() != nil {
		remote := conn.RemoteAddr().String()
		if sessionKey != "" {
			sessionKey = sessionKey + "@" + remote
		} else {
			sessionKey = remote
		}
	}
	return allocMbedSession(conn, cfg, cfg.ServerName, sessionKey)
}

//sigo:export tls.implHandshake
//sigo:linkage weak
func implHandshake(h uint32, deadline time.Time) error {
	ensureMbedInit()
	s, gen, ok := lookupMbedSession(h)
	if !ok {
		return ErrClosed
	}

	s.ioMu.Lock()
	defer s.ioMu.Unlock()

	if s.isClosedForGen(gen) {
		return ErrClosed
	}

	s.stateMu.Lock()
	if s.handshakeComplete {
		s.stateMu.Unlock()
		return nil
	}
	if s.handshakeErr != nil {
		err := s.handshakeErr
		s.stateMu.Unlock()
		return err
	}
	conn := s.conn
	cfg := s.config
	serverName := s.serverName
	sessionKey := s.sessionKey
	s.stateMu.Unlock()

	if conn == nil {
		err := ErrClosed
		s.setHandshakeErr(err)
		return err
	}

	if !deadline.IsZero() {
		if err := conn.SetDeadline(deadline); err != nil {
			s.setHandshakeErr(err)
			return err
		}
	}

	if rc := sigoEnsureSeeded(); rc != sigoTLSOK {
		err := mapTLSError(rc, 0, 0, true)
		s.setHandshakeErr(err)
		return err
	}

	cc, err := cfg.acquireCompiled(serverName)
	if err != nil {
		s.setHandshakeErr(err)
		return err
	}
	s.compiled = cc

	raw := sigoConnNew(cc.raw, serverName, unsafe.Pointer(s))
	if raw == nil {
		s.compiled.release()
		s.compiled = nil
		err = mapTLSError(sigoTLSErrAlloc, 0, 0, true)
		s.setHandshakeErr(err)
		return err
	}
	s.raw = raw

	if cfg.SessionCache != nil && sessionKey != "" {
		if cs, ok := cfg.SessionCache.Get(sessionKey); ok && cs != nil && len(cs.ticket) > 0 {
			_ = sigoSessionLoad(s.raw, cs.ticket)
		}
	}

	var timeToken uint64
	if cfg.Time != nil {
		timeToken = pushTimeOverride(cfg.Time)
		defer popTimeOverride(timeToken)
	}

	s.bioErr = nil
	s.verifyErr = nil
	s.peerCerts = nil

	var rc int32
	for {
		rc = sigoHandshake(s.raw)
		if rc != sigoTLSErrWantRead && rc != sigoTLSErrWantWrite {
			break
		}
	}

	s.peerCerts = nil

	if rc != sigoTLSOK {
		var herr error
		if s.verifyErr != nil {
			herr = s.verifyErr
		} else if (rc == sigoTLSErrTimeout || rc == sigoTLSErrIO) && s.bioErr != nil {
			herr = s.bioErr
		} else {
			herr = mapTLSError(rc, sigoLastError(s.raw), sigoVerifyResult(s.raw), true)
		}
		s.setHandshakeErr(herr)
		return herr
	}

	state := ConnectionState{
		Version:            sigoVersion(s.raw),
		HandshakeComplete:  true,
		CipherSuite:        sigoCipherSuite(s.raw),
		NegotiatedProtocol: sigoALPN(s.raw),
		ServerName:         serverName,
	}

	s.stateMu.Lock()
	s.handshakeComplete = true
	s.connState = state
	s.stateMu.Unlock()

	s.saveSessionLocked()
	return nil
}

//sigo:export tls.implRead
//sigo:linkage weak
func implRead(h uint32, b []byte, deadline time.Time) (int, error) {
	ensureMbedInit()
	s, gen, ok := lookupMbedSession(h)
	if !ok {
		return 0, ErrClosed
	}

	if !s.isHandshakeCompleteForGen(gen) {
		if err := implHandshake(h, deadline); err != nil {
			return 0, err
		}
	}

	if len(b) == 0 {
		if s.isClosedForGen(gen) {
			return 0, ErrClosed
		}
		return 0, nil
	}

	s.ioMu.Lock()
	defer s.ioMu.Unlock()

	if s.isClosedForGen(gen) || s.raw == nil || s.conn == nil {
		return 0, ErrClosed
	}

	if err := s.conn.SetReadDeadline(deadline); err != nil {
		return 0, err
	}

	for {
		s.bioErr = nil
		n, rc := sigoRead(s.raw, b)

		if sigoTakeNewSessionTicket(s.raw) {
			s.saveSessionLocked()
		}

		switch rc {
		case sigoTLSOK:
			return n, nil
		case sigoTLSErrWantRead, sigoTLSErrWantWrite:
			continue
		case sigoTLSEOF:
			return 0, io.EOF
		case sigoTLSErrTimeout:
			if s.bioErr != nil {
				return 0, s.bioErr
			}
			return 0, os.ErrDeadlineExceeded
		case sigoTLSErrIO:
			if s.bioErr != nil {
				return 0, s.bioErr
			}
			return 0, mapTLSError(rc, sigoLastError(s.raw), 0, false)
		default:
			return 0, mapTLSError(rc, sigoLastError(s.raw), 0, false)
		}
	}
}

//sigo:export tls.implWrite
//sigo:linkage weak
func implWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	ensureMbedInit()
	s, gen, ok := lookupMbedSession(h)
	if !ok {
		return 0, ErrClosed
	}

	if !s.isHandshakeCompleteForGen(gen) {
		if err := implHandshake(h, deadline); err != nil {
			return 0, err
		}
	}

	if len(b) == 0 {
		if s.isClosedForGen(gen) {
			return 0, ErrClosed
		}
		return 0, nil
	}

	s.ioMu.Lock()
	defer s.ioMu.Unlock()

	if s.isClosedForGen(gen) || s.raw == nil || s.conn == nil {
		return 0, ErrClosed
	}

	if err := s.conn.SetWriteDeadline(deadline); err != nil {
		return 0, err
	}

	total := 0
	for total < len(b) {
		s.bioErr = nil
		n, rc := sigoWrite(s.raw, b[total:])

		switch rc {
		case sigoTLSOK:
			total += n
			if n == 0 {
				return total, io.ErrShortWrite
			}
		case sigoTLSErrWantRead, sigoTLSErrWantWrite:
			continue
		case sigoTLSErrTimeout:
			if s.bioErr != nil {
				return total, s.bioErr
			}
			return total, os.ErrDeadlineExceeded
		case sigoTLSErrIO:
			if s.bioErr != nil {
				return total, s.bioErr
			}
			return total, mapTLSError(rc, sigoLastError(s.raw), 0, false)
		default:
			return total, mapTLSError(rc, sigoLastError(s.raw), 0, false)
		}
	}

	return total, nil
}

//sigo:export tls.implClose
//sigo:linkage weak
func implClose(h uint32) error {
	s, gen, ok := lookupMbedSession(h)
	if !ok {
		return nil
	}

	s.stateMu.Lock()
	if !s.inUse || s.gen != gen || s.closed {
		s.stateMu.Unlock()
		return nil
	}
	s.closed = true
	completed := s.handshakeComplete
	conn := s.conn
	s.stateMu.Unlock()

	if s.ioMu.TryLock() {
		if s.raw != nil && completed {
			_ = sigoCloseNotify(s.raw)
		}
		s.freeNativeLocked()
		s.stateMu.Lock()
		s.conn = nil
		s.config = nil
		s.inUse = false
		s.stateMu.Unlock()
		s.ioMu.Unlock()

		if conn != nil {
			return conn.Close()
		}
		return nil
	}

	var closeErr error
	if conn != nil {
		closeErr = conn.Close()
	}

	s.ioMu.Lock()
	s.freeNativeLocked()
	s.stateMu.Lock()
	s.conn = nil
	s.config = nil
	s.inUse = false
	s.stateMu.Unlock()
	s.ioMu.Unlock()

	return closeErr
}

//sigo:export tls.implState
//sigo:linkage weak
func implState(h uint32) ConnectionState {
	s, gen, ok := lookupMbedSession(h)
	if !ok {
		return ConnectionState{}
	}
	s.stateMu.Lock()
	if !s.inUse || s.gen != gen {
		s.stateMu.Unlock()
		return ConnectionState{}
	}
	state := s.connState
	s.stateMu.Unlock()
	return state
}
