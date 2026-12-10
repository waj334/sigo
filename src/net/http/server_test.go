package http

import (
	"bytes"
	"io"
	"net"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// A deterministic transport lets allocation measurements exclude TCP wrappers,
// scheduling notifications, and OS buffers. It can fragment both reads/writes.
type serverTestConn struct {
	input       string
	pos, repeat int
	readSize    int
	writeSize   int
	output      [32768]byte
	n           int
	discard     bool
	closed      bool
	closeMu     sync.Mutex
	finished    chan struct{}
}

func (c *serverTestConn) Read(p []byte) (int, error) {
	if c.pos == len(c.input) && c.repeat > 1 {
		c.pos, c.repeat = 0, c.repeat-1
	}
	if c.pos == len(c.input) {
		return 0, io.EOF
	}
	if c.readSize > 0 && len(p) > c.readSize {
		p = p[:c.readSize]
	}
	n := copy(p, c.input[c.pos:])
	c.pos += n
	return n, nil
}

func (c *serverTestConn) Write(p []byte) (int, error) {
	if c.writeSize > 0 && len(p) > c.writeSize {
		p = p[:c.writeSize]
	}
	if !c.discard {
		if len(p) > len(c.output)-c.n {
			return 0, io.ErrShortWrite
		}
		copy(c.output[c.n:], p)
	}
	c.n += len(p)
	return len(p), nil
}

func (c *serverTestConn) Close() error {
	c.closeMu.Lock()
	c.closed = true
	if c.finished != nil {
		select {
		case c.finished <- struct{}{}:
		default:
		}
	}
	c.closeMu.Unlock()
	return nil
}
func (c *serverTestConn) LocalAddr() net.Addr              { return nil }
func (c *serverTestConn) RemoteAddr() net.Addr             { return nil }
func (c *serverTestConn) SetDeadline(time.Time) error      { return nil }
func (c *serverTestConn) SetReadDeadline(time.Time) error  { return nil }
func (c *serverTestConn) SetWriteDeadline(time.Time) error { return nil }

type serverTestHandler struct {
	count int
	mode  string
	bad   bool
	data  [2051]byte
	body  [4096]byte
}

func (h *serverTestHandler) ServeHTTP(w ResponseWriter, r *Request) {
	h.count++
	w.Header().Set("X-Test", "yes")
	switch h.mode {
	case "echo":
		total := 0
		for {
			n, err := r.Body.Read(h.body[total:])
			total += n
			if err == io.EOF {
				break
			}
			if err != nil || n == 0 || total == len(h.body) {
				h.bad = true
				return
			}
		}
		if r.Header.Get("X-Borrowed") != "stable" {
			h.bad = true
		}
		w.Write(h.body[:total])
	case "stream":
		w.Write(h.data[:])
		w.Write(h.data[:])
	case "flush":
		w.Write(unsafeStringToBytes("one"))
		w.(Flusher).Flush()
		w.Write(unsafeStringToBytes("two"))
	case "length":
		w.Header().Set("Content-Length", "4")
		w.Write(unsafeStringToBytes("test"))
	case "short":
		w.Header().Set("Content-Length", "8")
		w.Write(unsafeStringToBytes("test"))
	case "over":
		w.Header().Set("Content-Length", "2")
		_, err := w.Write(unsafeStringToBytes("test"))
		h.bad = err != ErrContentLength
	case "empty":
		w.WriteHeader(204)
		_, err := w.Write(unsafeStringToBytes("bad"))
		h.bad = err != ErrBodyNotAllowed
	case "invalid":
		w.Header().Set("X-Injected", "x\r\nBad: yes")
		w.WriteHeader(200)
	case "informational":
		w.WriteHeader(103)
		w.Write(unsafeStringToBytes("ok"))
	default:
		w.Write(unsafeStringToBytes("ok"))
		// Headers freeze at the first Write/WriteHeader, even while buffered.
		w.Header().Set("X-Too-Late", "ignored")
	}
}

func TestServerKeepAlivePipelineAndPartialIO(t *testing.T) {
	var handler serverTestHandler
	var s Server
	var c serverTestConn
	var input [512]byte
	w := serverConn{server: &s, input: input[:]}
	s.Handler = &handler
	c.input = "GET /first HTTP/1.1\r\nHost: test\r\n\r\nGET /second HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\nGET /ignored HTTP/1.1\r\nHost: test\r\n\r\n"
	c.writeSize = 3
	w.serveConnection(&c)
	if handler.count != 2 {
		t.Fatalf("handler calls: %d", handler.count)
	}
	expect := "HTTP/1.1 200 OK\r\nX-Test: yes\r\nContent-Length: 2\r\n\r\nokHTTP/1.1 200 OK\r\nX-Test: yes\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
	if string(c.output[:c.n]) != expect {
		t.Fatalf("response: %q", c.output[:c.n])
	}
	// Read one byte at a time to split every CRLF and header delimiter.
	handler.count, c.pos, c.n, c.readSize = 0, 0, 0, 1
	w.serveConnection(&c)
	if handler.count != 2 || string(c.output[:c.n]) != expect {
		t.Fatalf("fragmented request: %d %q", handler.count, c.output[:c.n])
	}
}

func TestServerBodiesAndBorrowedHeaders(t *testing.T) {
	requests := []string{
		"POST / HTTP/1.1\r\nHost: test\r\nX-Borrowed: stable\r\nContent-Length: 5\r\n\r\nhello",
		"POST / HTTP/1.1\r\nHost: test\r\nX-Borrowed: stable\r\nTransfer-Encoding: chunked\r\n\r\n2;ext=yes\r\nhe\r\n3\r\nllo\r\n0\r\nX-Trailer: discarded\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: test\r\nX-Borrowed: stable\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\nhello",
	}
	for _, request := range requests {
		var handler serverTestHandler
		handler.mode = "echo"
		s := Server{Handler: &handler}
		var input [128]byte
		w := serverConn{server: &s, input: input[:]}
		c := serverTestConn{input: request + "GET /next HTTP/1.1\r\nHost: test\r\nX-Borrowed: stable\r\nConnection: close\r\n\r\n", readSize: 7}
		w.serveConnection(&c)
		if handler.bad || handler.count != 2 || !bytes.Contains(c.output[:c.n], unsafeStringToBytes("\r\n\r\nhelloHTTP/1.1 200")) {
			t.Fatalf("body framing: %d %t %q", handler.count, handler.bad, c.output[:c.n])
		}
		if strings.Contains(request, "Expect:") && !bytes.HasPrefix(c.output[:c.n], unsafeStringToBytes("HTTP/1.1 100 Continue\r\n\r\n")) {
			t.Fatal("missing 100 Continue")
		}
	}
}

func TestServerRejectsAmbiguousAndOversizedRequests(t *testing.T) {
	requests := []string{
		"GET / HTTP/1.1\r\n\r\n",
		"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx",
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\nx",
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: -1\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
		"GET / HTTP/1.1\r\nHost: a\r\nBad Name: x\r\n\r\n",
		"GET / HTTP/1.1\r\nHost: a\r\nX: a\x00b\r\n\r\n",
		"GET / HTTP/2.0\r\nHost: a\r\n\r\n",
		"GET / HTTP/1.1\r\nHost: a\r\n folded\r\n\r\n",
	}
	for _, request := range requests {
		var handler serverTestHandler
		s := Server{Handler: &handler}
		var input [256]byte
		w := serverConn{server: &s, input: input[:]}
		c := serverTestConn{input: request}
		w.serveConnection(&c)
		if handler.count != 0 || !bytes.HasPrefix(c.output[:c.n], unsafeStringToBytes("HTTP/1.1 400 ")) {
			t.Fatalf("accepted %q: %d %q", request, handler.count, c.output[:c.n])
		}
	}
	var s Server
	var input [32]byte
	w := serverConn{server: &s, input: input[:]}
	c := serverTestConn{input: "GET / HTTP/1.1\r\nHost: a-very-long-host-name\r\n\r\n"}
	w.serveConnection(&c)
	if !bytes.HasPrefix(c.output[:c.n], unsafeStringToBytes("HTTP/1.1 431 ")) {
		t.Fatalf("oversized headers: %q", c.output[:c.n])
	}
}

func TestServerResponseFraming(t *testing.T) {
	tests := []struct{ mode, method, version, expected string }{
		{"", "HEAD", "1.1", "Content-Length: 2\r\n"},
		{"empty", "GET", "1.1", "204 No Content"},
		{"length", "GET", "1.1", "Content-Length: 4\r\n"},
		{"short", "GET", "1.1", "Content-Length: 8\r\n"},
		{"over", "GET", "1.1", "Content-Length: 2\r\n"},
		{"stream", "GET", "1.1", "Transfer-Encoding: chunked\r\n"},
		{"stream", "GET", "1.0", "Connection: close\r\n"},
		{"flush", "GET", "1.1", "3\r\none\r\n3\r\ntwo\r\n0\r\n\r\n"},
		{"invalid", "GET", "1.1", ""},
		{"informational", "GET", "1.1", "103 Early Hints\r\nX-Test: yes\r\n\r\nHTTP/1.1 200"},
	}
	for _, tc := range tests {
		h := serverTestHandler{mode: tc.mode}
		for i := range h.data {
			h.data[i] = 'x'
		}
		s := Server{Handler: &h}
		var input [512]byte
		w := serverConn{server: &s, input: input[:]}
		c := serverTestConn{input: tc.method + " / HTTP/" + tc.version + "\r\nHost: test\r\n\r\n"}
		w.serveConnection(&c)
		if h.bad || h.count != 1 || !bytes.Contains(c.output[:c.n], unsafeStringToBytes(tc.expected)) {
			t.Fatalf("mode %s: %d %t %q", tc.mode, h.count, h.bad, c.output[:c.n])
		}
		if tc.mode == "invalid" && c.n != 0 {
			t.Fatal("invalid response header reached the wire")
		}
		if tc.method == "HEAD" || tc.mode == "empty" {
			end := findDoubleCRLF(c.output[:c.n]) + 4
			if end != c.n {
				t.Fatalf("unexpected response body: %q", c.output[end:c.n])
			}
		}
		if tc.mode == "stream" && tc.version == "1.1" && (!bytes.HasSuffix(c.output[:c.n], unsafeStringToBytes("\r\n0\r\n\r\n")) || bytes.Count(c.output[:c.n], unsafeStringToBytes("803\r\n")) != 2) {
			t.Fatal("incorrect streamed chunks")
		}
	}
}

func TestServerUnreadBodiesAndInvalidChunks(t *testing.T) {
	requests := []string{
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 3\r\n\r\nabc",
		"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\nZ\r\nabc\r\n0\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXX0\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nContent-Length: 1\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 5000\r\n\r\n",
		"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nExpect: 100-continue\r\n\r\n",
	}
	for i, request := range requests {
		var h serverTestHandler
		s := Server{Handler: &h}
		var input [512]byte
		w := serverConn{server: &s, input: input[:]}
		c := serverTestConn{input: request + "GET /next HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n"}
		w.serveConnection(&c)
		want := 1
		if i < 2 {
			want = 2
		}
		if h.count != want {
			t.Fatalf("case %d: served %d want %d", i, h.count, want)
		}
	}
}

func TestServerNoAllocAfterWarmup(t *testing.T) {
	var h serverTestHandler
	s := Server{Handler: &h}
	var input [512]byte
	w := serverConn{server: &s, input: input[:]}
	c := serverTestConn{discard: true, readSize: 7}
	var before, after runtime.MemStats
	for _, mode := range []string{"", "echo", "stream", "flush"} {
		h.mode = mode
		c.input = "GET / HTTP/1.1\r\nHost: test\r\n\r\n"
		if mode == "echo" {
			c.input = "POST / HTTP/1.1\r\nHost: test\r\nX-Borrowed: stable\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n"
		}
		c.pos, c.repeat = 0, 1
		w.serveConnection(&c)
		c.pos, c.repeat = 0, 100
		h.count = 0
		runtime.ReadMemStats(&before)
		w.serveConnection(&c)
		runtime.ReadMemStats(&after)
		if after.TotalAlloc != before.TotalAlloc {
			t.Errorf("mode %s: allocated %d bytes for 100 requests", mode, after.TotalAlloc-before.TotalAlloc)
		}
		if h.count != 100 || h.bad {
			t.Fatalf("mode %s: handled %d bad %t", mode, h.count, h.bad)
		}
	}
}

type serverTestListener struct {
	connections chan net.Conn
	closed      chan struct{}
	once        sync.Once
}

func (l *serverTestListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.connections:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}
func (l *serverTestListener) Close() error   { l.once.Do(func() { close(l.closed) }); return nil }
func (l *serverTestListener) Addr() net.Addr { return nil }

func TestServerWorkerReuseAndClose(t *testing.T) {
	l := serverTestListener{connections: make(chan net.Conn), closed: make(chan struct{})}
	var h serverTestHandler
	s := Server{Handler: &h, MaxConnections: 1, MaxHeaderBytes: 256}
	done := make(chan error, 1)
	go func() { done <- s.Serve(&l) }()
	// Each EOF releases the same persistent worker to serve the next socket.
	var conns [3]serverTestConn
	for i := range conns {
		conns[i].input = "GET / HTTP/1.1\r\nHost: test\r\n\r\n"
		conns[i].finished = make(chan struct{}, 1)
		select {
		case l.connections <- &conns[i]:
		case <-time.After(time.Second):
			t.Fatal("worker did not become available")
		}
		select {
		case <-conns[i].finished:
		case <-time.After(time.Second):
			t.Fatal("connection did not finish")
		}
	}
	s.Close()
	select {
	case err := <-done:
		if err != ErrServerClosed {
			t.Fatalf("Serve returned %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Close did not stop Serve")
	}
	if h.count != len(conns) {
		t.Fatalf("handled %d connections", h.count)
	}
	for i := range conns {
		if !conns[i].closed {
			t.Fatalf("connection %d not closed", i)
		}
	}
	if err := s.ListenAndServe(); err != ErrServerClosed {
		t.Fatalf("ListenAndServe after Close: %v", err)
	}
}

type serverBlockingConn struct {
	serverTestConn
	reading             chan struct{}
	stopped             chan struct{}
	readOnce, closeOnce sync.Once
}

func (c *serverBlockingConn) Read([]byte) (int, error) {
	c.readOnce.Do(func() { close(c.reading) })
	<-c.stopped
	return 0, net.ErrClosed
}

func (c *serverBlockingConn) Close() error {
	c.closeOnce.Do(func() { close(c.stopped) })
	return nil
}

func TestServerCloseInterruptsActiveConnection(t *testing.T) {
	l := serverTestListener{connections: make(chan net.Conn), closed: make(chan struct{})}
	s := Server{MaxConnections: 1}
	done := make(chan error, 1)
	go func() { done <- s.Serve(&l) }()
	c := serverBlockingConn{reading: make(chan struct{}), stopped: make(chan struct{})}
	select {
	case l.connections <- &c:
	case <-time.After(time.Second):
		t.Fatal("accept blocked")
	}
	select {
	case <-c.reading:
	case <-time.After(time.Second):
		t.Fatal("worker did not read")
	}
	// The sole worker is blocked in Read and Serve is waiting for a free slot.
	s.Close()
	select {
	case err := <-done:
		if err != ErrServerClosed {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("Close did not unblock active I/O")
	}
}

func TestServerIntegerFormatting(t *testing.T) {
	var buf [20]byte
	values := []struct {
		n    uint64
		text string
	}{
		{0, "0"}, {9, "9"}, {10, "10"}, {100, "100"},
		{18446744073709551615, "18446744073709551615"},
	}
	for _, value := range values {
		n := writeUint(buf[:], value.n)
		if string(buf[:n]) != value.text {
			t.Fatalf("decimal %d: %q", value.n, buf[:n])
		}
		buf[0] = 255
		if n := writeUint(buf[:len(value.text)-1], value.n); n != 0 || buf[0] != 255 {
			t.Fatal("short formatting buffer was modified")
		}
	}
}

type serverDeadlineConn struct {
	serverTestConn
	expiredDeadline               bool
	readDeadlines, writeDeadlines int
}

func (c *serverDeadlineConn) Read(p []byte) (int, error) {
	if c.pos == len(c.input) && c.repeat > 1 {
		// The idle wait exceeds ReadTimeout, but is below IdleTimeout.
		time.Sleep(20 * time.Millisecond)
	}
	return c.serverTestConn.Read(p)
}

func (c *serverDeadlineConn) SetReadDeadline(t time.Time) error {
	c.readDeadlines++
	if !t.IsZero() && t.Before(time.Now()) {
		c.expiredDeadline = true
	}
	return nil
}

func (c *serverDeadlineConn) SetWriteDeadline(t time.Time) error {
	c.writeDeadlines++
	return nil
}

func TestServerDeadlinesAfterIdle(t *testing.T) {
	var h serverTestHandler
	s := Server{Handler: &h, ReadTimeout: 10 * time.Millisecond, ReadHeaderTimeout: time.Second, IdleTimeout: time.Second, WriteTimeout: time.Second}
	var input [256]byte
	w := serverConn{server: &s, input: input[:]}
	var c serverDeadlineConn
	c.input, c.repeat = "GET / HTTP/1.1\r\nHost: test\r\n\r\n", 2
	w.serveConnection(&c)
	if c.expiredDeadline || h.count != 2 || c.readDeadlines < 4 || c.writeDeadlines < 4 {
		t.Fatalf("deadlines: expired %t, requests %d, read %d write %d", c.expiredDeadline, h.count, c.readDeadlines, c.writeDeadlines)
	}
}
