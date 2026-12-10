package http

import (
	"io"
	"net"
)

// Common status codes for embedded handlers.
const (
	StatusOK                          = 200
	StatusCreated                     = 201
	StatusAccepted                    = 202
	StatusNoContent                   = 204
	StatusMovedPermanently            = 301
	StatusFound                       = 302
	StatusNotModified                 = 304
	StatusBadRequest                  = 400
	StatusUnauthorized                = 401
	StatusForbidden                   = 403
	StatusNotFound                    = 404
	StatusMethodNotAllowed            = 405
	StatusRequestTimeout              = 408
	StatusConflict                    = 409
	StatusRequestEntityTooLarge       = 413
	StatusExpectationFailed           = 417
	StatusRequestHeaderFieldsTooLarge = 431
	StatusInternalServerError         = 500
	StatusNotImplemented              = 501
	StatusServiceUnavailable          = 503
)

func StatusText(code int) string {
	switch code {
	case 100:
		return "Continue"
	case 101:
		return "Switching Protocols"
	case 102:
		return "Processing"
	case 103:
		return "Early Hints"
	case 200:
		return "OK"
	case 201:
		return "Created"
	case 202:
		return "Accepted"
	case 204:
		return "No Content"
	case 301:
		return "Moved Permanently"
	case 302:
		return "Found"
	case 304:
		return "Not Modified"
	case 400:
		return "Bad Request"
	case 401:
		return "Unauthorized"
	case 403:
		return "Forbidden"
	case 404:
		return "Not Found"
	case 405:
		return "Method Not Allowed"
	case 408:
		return "Request Timeout"
	case 409:
		return "Conflict"
	case 413:
		return "Request Entity Too Large"
	case 417:
		return "Expectation Failed"
	case 431:
		return "Request Header Fields Too Large"
	case 500:
		return "Internal Server Error"
	case 501:
		return "Not Implemented"
	case 503:
		return "Service Unavailable"
	}
	return ""
}

type serverResponse struct {
	conn       net.Conn
	request    *Request
	header     Header
	committed  Header
	writer     bufWriter
	status     int
	length     int64
	written    int64
	n          int
	sent       bool
	chunked    bool
	closeAfter bool
	err        error
	buffer     [1024]byte
	output     [1024]byte
	number     [20]byte
}

func (w *serverResponse) reset(conn net.Conn, r *Request) {
	// Keep buffers in place: no pointers to per-request local variables escape.
	w.conn, w.request = conn, r
	w.header, w.committed = Header{}, Header{}
	w.writer = bufWriter{buf: w.output[:], conn: conn}
	w.status, w.n, w.written, w.length = 0, 0, 0, -1
	w.sent, w.chunked, w.closeAfter, w.err = false, false, false, nil
}

func (w *serverResponse) Header() *Header { return &w.header }

func (w *serverResponse) WriteHeader(code int) {
	if w.status != 0 || w.err != nil {
		return
	}
	if code < 100 || code > 999 {
		panic("http: invalid response status code")
	}
	if code < 200 {
		// Protocol upgrades require hijacking, which this server doesn't expose.
		if code == 101 {
			code = 501
		} else {
			for i := uint8(0); i < w.header.n; i++ {
				p := w.header.pairs[i]
				if !validHTTPToken(p.name) || !validHTTPValue(p.value) {
					w.err = errMalformedRequest
					return
				}
			}
			w.writeStatus(code)
			for i := uint8(0); i < w.header.n; i++ {
				p := w.header.pairs[i]
				if equalFoldASCII(p.name, "Content-Length") || equalFoldASCII(p.name, "Transfer-Encoding") {
					continue
				}
				w.writer.WriteString(p.name)
				w.writer.WriteString(": ")
				w.writer.WriteString(p.value)
				w.writer.WriteString("\r\n")
			}
			w.writer.WriteString("\r\n")
			w.err = w.writer.Flush()
			return
		}
	}
	w.status, w.committed = code, w.header
	w.closeAfter = w.closeAfter || w.request.Close || hasHTTPToken(w.committed.Get("Connection"), "close")
	if cl := w.committed.Get("Content-Length"); cl != "" {
		n, ok := parseUint64(unsafeStringToBytes(cl))
		if !ok || int64(n) < 0 {
			w.err = ErrBadContentLength
		} else {
			w.length = int64(n)
		}
	}
	// The server chooses transfer framing; callers cannot inject another
	// transfer coding or combine it with a declared Content-Length.
	if w.committed.Get("Transfer-Encoding") != "" {
		w.err = errMalformedRequest
	}
	for i := uint8(0); i < w.committed.n; i++ {
		p := w.committed.pairs[i]
		if !validHTTPToken(p.name) || !validHTTPValue(p.value) {
			w.err = errMalformedRequest
		}
	}
}

func (w *serverResponse) bodyAllowed() bool { return w.status != 204 && w.status != 304 }

func (w *serverResponse) Flush() {
	if w.status == 0 {
		w.WriteHeader(200)
	}
	if !w.sent {
		if w.sendHeaders(false) != nil {
			return
		}
	}
	if w.request.Method != MethodHead && w.bodyAllowed() && w.err == nil {
		w.sendBody(w.buffer[:w.n])
	}
	w.n = 0
}

func (w *serverResponse) Write(p []byte) (int, error) {
	if w.status == 0 {
		w.WriteHeader(200)
	}
	if w.err != nil {
		return 0, w.err
	}
	if !w.bodyAllowed() {
		return 0, ErrBodyNotAllowed
	}
	if w.length >= 0 && int64(len(p)) > w.length-w.written {
		return 0, ErrContentLength
	}
	if w.request.Method == MethodHead {
		w.written += int64(len(p))
		return len(p), nil
	}
	if !w.sent && len(p) <= len(w.buffer)-w.n {
		w.n += copy(w.buffer[w.n:], p)
		w.written += int64(len(p))
		return len(p), nil
	}
	if !w.sent {
		if err := w.sendHeaders(false); err != nil {
			return 0, err
		}
		if err := w.sendBody(w.buffer[:w.n]); err != nil {
			return 0, err
		}
		w.n = 0
	}
	if err := w.sendBody(p); err != nil {
		return 0, err
	}
	w.written += int64(len(p))
	return len(p), nil
}

func (w *serverResponse) writeStatus(code int) {
	if w.request.ProtoMinor == 0 && w.request.ProtoMajor == 1 {
		w.writer.WriteString("HTTP/1.0 ")
	} else {
		w.writer.WriteString("HTTP/1.1 ")
	}
	n := writeUint(w.number[:], uint64(code))
	w.writer.Write(w.number[:n])
	w.writer.WriteByte(' ')
	w.writer.WriteString(StatusText(code))
	w.writer.WriteString("\r\n")
}

func (w *serverResponse) sendHeaders(final bool) error {
	if w.err != nil {
		return w.err
	}
	w.sent = true
	if final && w.length < 0 && w.bodyAllowed() {
		w.length = w.written
	}
	if w.length < 0 && w.bodyAllowed() && w.request.Method != MethodHead {
		if w.request.ProtoMinor == 1 {
			w.chunked = true
		} else {
			w.closeAfter = true
		}
	}
	w.writeStatus(w.status)
	for i := uint8(0); i < w.committed.n; i++ {
		p := w.committed.pairs[i]
		if equalFoldASCII(p.name, "Content-Length") || equalFoldASCII(p.name, "Connection") {
			continue
		}
		w.writer.WriteString(p.name)
		w.writer.WriteString(": ")
		w.writer.WriteString(p.value)
		w.writer.WriteString("\r\n")
	}
	if w.bodyAllowed() && w.length >= 0 {
		w.writer.WriteString("Content-Length: ")
		n := writeUint(w.number[:], uint64(w.length))
		w.writer.Write(w.number[:n])
		w.writer.WriteString("\r\n")
	} else if w.chunked {
		w.writer.WriteString("Transfer-Encoding: chunked\r\n")
	}
	if w.closeAfter {
		w.writer.WriteString("Connection: close\r\n")
	} else if w.request.ProtoMinor == 0 {
		w.writer.WriteString("Connection: keep-alive\r\n")
	}
	w.writer.WriteString("\r\n")
	w.err = w.writer.Flush()
	return w.err
}

func (w *serverResponse) sendBody(p []byte) error {
	if len(p) == 0 {
		return nil
	}
	if w.chunked {
		pos := len(w.number) - 2
		w.number[pos], w.number[pos+1] = '\r', '\n'
		for n := len(p); n > 0; n >>= 4 {
			pos--
			w.number[pos] = "0123456789abcdef"[n&15]
		}
		w.err = serverWriteAll(w.conn, w.number[pos:])
		if w.err != nil {
			return w.err
		}
	}
	w.err = serverWriteAll(w.conn, p)
	if w.err == nil && w.chunked {
		w.err = serverWriteAll(w.conn, unsafeStringToBytes("\r\n"))
	}
	return w.err
}

func (w *serverResponse) finish() error {
	if w.status == 0 {
		w.WriteHeader(200)
	}
	if w.err != nil {
		return w.err
	}
	if !w.sent {
		if err := w.sendHeaders(true); err != nil {
			return err
		}
		if w.request.Method != MethodHead && w.bodyAllowed() {
			if err := w.sendBody(w.buffer[:w.n]); err != nil {
				return err
			}
		}
	}
	if w.chunked {
		w.err = serverWriteAll(w.conn, unsafeStringToBytes("0\r\n\r\n"))
	}
	if w.length >= 0 && w.written != w.length && w.bodyAllowed() && w.request.Method != MethodHead {
		w.closeAfter = true
	}
	return w.err
}

func serverWriteAll(conn net.Conn, p []byte) error {
	for len(p) > 0 {
		n, err := conn.Write(p)
		if err != nil {
			return err
		}
		if n <= 0 || n > len(p) {
			return io.ErrShortWrite
		}
		p = p[n:]
	}
	return nil
}
