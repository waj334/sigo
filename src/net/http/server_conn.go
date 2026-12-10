package http

import (
	"io"
	"net"
	"time"
)

const maxServerDrain = 4096

var (
	errMalformedRequest = commonError("http: malformed request")
	ErrBodyNotAllowed   = commonError("http: response status does not allow a body")
	ErrContentLength    = commonError("http: wrote more than declared Content-Length")
)

// A worker owns every object passed to a handler, across requests and sockets.
// Body reads never overwrite input: request/header strings remain stable until
// the handler returns, even if it streams a body larger than the input buffer.
type serverConn struct {
	server       *Server
	conn         net.Conn // Assigned/cleared under server.mu; worker owns I/O.
	jobs         chan net.Conn
	input        []byte
	pending      []byte
	readErr      error
	requestStart time.Time
	request      Request
	body         serverBody
	response     serverResponse
	scratch      [1024]byte
}

func (c *serverConn) run() {
	defer c.server.wg.Done()
	for {
		select {
		case conn := <-c.jobs:
			c.serveConnection(conn)
			conn.Close()
			c.request = Request{}
			c.body = serverBody{}
			c.response.reset(nil, nil)
			c.pending, c.readErr = nil, nil
			c.server.mu.Lock()
			c.conn = nil
			c.server.mu.Unlock()
			select {
			case c.server.available <- c:
			case <-c.server.doneChan:
				return
			}
		case <-c.server.doneChan:
			return
		}
	}
}

func (c *serverConn) serveConnection(conn net.Conn) {
	c.pending, c.readErr = nil, nil
	for count := 0; ; count++ {
		c.server.mu.Lock()
		closed := c.server.closed
		c.server.mu.Unlock()
		if closed {
			return
		}
		c.request = Request{}
		c.body = serverBody{owner: c, conn: conn}
		c.response.reset(conn, &c.request)
		if err := c.readRequest(conn, count); err != nil {
			if err != io.EOF && !isServerTimeout(err) {
				code := 400
				if err == ErrHeadersTooLarge || err == ErrTooManyHeaders {
					code = 431
				}
				c.reject(code)
			}
			return
		}
		s := c.server
		if s.ReadTimeout > 0 || s.ReadHeaderTimeout > 0 || (count > 0 && s.IdleTimeout > 0) {
			var deadline time.Time
			if s.ReadTimeout > 0 {
				deadline = c.requestStart.Add(s.ReadTimeout)
			}
			if conn.SetReadDeadline(deadline) != nil {
				return
			}
		}
		if s.WriteTimeout > 0 {
			if conn.SetWriteDeadline(time.Now().Add(s.WriteTimeout)) != nil {
				return
			}
		}
		if expect := c.request.Header.Get("Expect"); expect != "" {
			if !equalFoldASCII(expect, "100-continue") || c.request.ProtoMinor == 0 {
				c.reject(417)
				return
			}
			c.body.expectContinue = c.body.remaining != 0
		}
		h := s.Handler
		if h == nil {
			h = DefaultServeMux
		}
		h.ServeHTTP(&c.response, &c.request)
		// Drain small unread bodies, preserving any pipelined request bytes.
		// Large or Expect-gated unread bodies close rather than blocking a
		// handler that deliberately answered without consuming the body.
		if c.body.expectContinue || !c.drainBody() {
			c.response.closeAfter = true
		}
		if c.response.finish() != nil || c.response.closeAfter {
			return
		}
		c.pending = c.body.prefetch
		if s.WriteTimeout > 0 && conn.SetWriteDeadline(time.Time{}) != nil {
			return
		}
	}
}

func isServerTimeout(err error) bool {
	e, ok := err.(net.Error)
	return ok && e.Timeout()
}

func (c *serverConn) reject(status int) {
	c.response.closeAfter = true
	c.response.WriteHeader(status)
	c.response.finish()
}

func (c *serverConn) drainBody() bool {
	if c.body.err != nil || c.body.remaining > maxServerDrain {
		return false
	}
	total := 0
	for c.body.remaining != 0 {
		n, err := c.body.Read(c.scratch[:])
		total += n
		if err == io.EOF {
			return true
		}
		if err != nil || total > maxServerDrain || n == 0 {
			return false
		}
	}
	return true
}

func (c *serverConn) readRequest(conn net.Conn, count int) error {
	c.requestStart = time.Now()
	n := copy(c.input, c.pending)
	c.pending = nil
	s := c.server
	headerTimeout := s.ReadHeaderTimeout
	if headerTimeout <= 0 {
		headerTimeout = s.ReadTimeout
	}
	idle := count > 0 && n == 0 && s.IdleTimeout > 0
	if idle {
		if err := conn.SetReadDeadline(c.requestStart.Add(s.IdleTimeout)); err != nil {
			return err
		}
	} else if headerTimeout > 0 {
		if err := conn.SetReadDeadline(c.requestStart.Add(headerTimeout)); err != nil {
			return err
		}
	}
	for {
		if end := findDoubleCRLF(c.input[:n]); end >= 0 {
			end += 4
			if err := parseServerRequest(c.input[:end], &c.request); err != nil {
				return err
			}
			c.body.prefetch = c.input[end:n]
			c.body.remaining = c.request.ContentLength
			c.request.Body = &c.body
			return nil
		}
		if c.readErr != nil {
			if n == 0 {
				return c.readErr
			}
			if c.readErr == io.EOF {
				return ErrUnexpectedEOF
			}
			return c.readErr
		}
		if n == len(c.input) {
			return ErrHeadersTooLarge
		}
		m, err := conn.Read(c.input[n:])
		c.readErr = err
		n += m
		if m == 0 && err == nil {
			return io.ErrNoProgress
		}
		if idle && m > 0 {
			idle = false
			c.requestStart = time.Now()
			var deadline time.Time
			if headerTimeout > 0 {
				deadline = c.requestStart.Add(headerTimeout)
			}
			if err := conn.SetReadDeadline(deadline); err != nil {
				return err
			}
		}
	}
}

func validHTTPToken(s string) bool {
	if s == "" {
		return false
	}
	for i := range s {
		b := s[i]
		if b >= '0' && b <= '9' || b >= 'A' && b <= 'Z' || b >= 'a' && b <= 'z' {
			continue
		}
		switch b {
		case '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~':
		default:
			return false
		}
	}
	return true
}

func validHTTPValue(s string) bool {
	for i := range s {
		if s[i] < ' ' && s[i] != '\t' || s[i] == 127 {
			return false
		}
	}
	return true
}

func hasHTTPToken(value, token string) bool {
	for len(value) > 0 {
		n := 0
		for n < len(value) && value[n] != ',' {
			n++
		}
		if equalFoldASCII(bytesToString(trimOWS(unsafeStringToBytes(value[:n]))), token) {
			return true
		}
		if n == len(value) {
			break
		}
		value = value[n+1:]
	}
	return false
}

func parseServerRequest(buf []byte, r *Request) error {
	end := indexCRLF(buf)
	if end < 0 {
		return errMalformedRequest
	}
	line := buf[:end]
	first := indexByte(line, ' ')
	if first <= 0 {
		return errMalformedRequest
	}
	second := indexByte(line[first+1:], ' ')
	if second <= 0 {
		return errMalformedRequest
	}
	second += first + 1
	r.Method = bytesToString(line[:first])
	r.Path = bytesToString(line[first+1 : second])
	r.Proto = bytesToString(line[second+1:])
	if !validHTTPToken(r.Method) || (r.Proto != "HTTP/1.1" && r.Proto != "HTTP/1.0") {
		return errMalformedRequest
	}
	if r.Path[0] != '/' && !(r.Path == "*" && r.Method == MethodOptions) {
		return errMalformedRequest
	}
	for i := range r.Path {
		if r.Path[i] <= ' ' || r.Path[i] == 127 || r.Path[i] == '#' {
			return errMalformedRequest
		}
	}
	r.ProtoMajor, r.ProtoMinor = 1, int(r.Proto[7]-'0')
	r.Close = r.ProtoMinor == 0
	var host, length, encoding, closeConn, keepAlive bool
	for pos := end + 2; pos < len(buf)-2; {
		n := indexCRLF(buf[pos:])
		if n <= 0 {
			return errMalformedRequest
		}
		line := buf[pos : pos+n]
		colon := indexByte(line, ':')
		if colon <= 0 {
			return errMalformedRequest
		}
		name := bytesToString(line[:colon])
		value := bytesToString(trimOWS(line[colon+1:]))
		if !validHTTPToken(name) || !validHTTPValue(value) {
			return errMalformedRequest
		}
		switch {
		case equalFoldASCII(name, "Host"):
			if host || value == "" {
				return errMalformedRequest
			}
			for i := range value {
				if value[i] <= ' ' || value[i] == ',' || value[i] == '/' || value[i] == '\\' {
					return errMalformedRequest
				}
			}
			host, r.Host = true, value
		case equalFoldASCII(name, "Content-Length"):
			v, ok := parseUint64(unsafeStringToBytes(value))
			if length || !ok || int64(v) < 0 {
				return errMalformedRequest
			}
			length, r.ContentLength = true, int64(v)
		case equalFoldASCII(name, "Transfer-Encoding"):
			if encoding || !equalFoldASCII(value, "chunked") || r.ProtoMinor == 0 {
				return errMalformedRequest
			}
			encoding = true
		case equalFoldASCII(name, "Connection"):
			closeConn = closeConn || hasHTTPToken(value, "close")
			keepAlive = keepAlive || hasHTTPToken(value, "keep-alive")
		}
		if err := r.Header.add(name, value); err != nil {
			return err
		}
		pos += n + 2
	}
	if (!host && r.ProtoMinor == 1) || (length && encoding) {
		return errMalformedRequest
	}
	if encoding {
		r.ContentLength = -1
	}
	r.Close = closeConn || (r.Close && !keepAlive)
	return nil
}
