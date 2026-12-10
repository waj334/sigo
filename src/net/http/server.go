package http

import (
	"errors"
	"net"
	"sync"
	"time"
)

// ErrServerClosed is returned by Serve and ListenAndServe after Close.
var ErrServerClosed = errors.New("http: Server closed")

// ResponseWriter interface is used by an HTTP handler to construct an HTTP response.
type ResponseWriter interface {
	Header() *Header
	Write([]byte) (int, error)
	WriteHeader(statusCode int)
}

// Flusher is implemented by server ResponseWriters. Flush sends buffered
// headers and body bytes, selecting streaming framing when length is unknown.
type Flusher interface {
	Flush()
}

// A Handler responds to an HTTP request.
type Handler interface {
	ServeHTTP(ResponseWriter, *Request)
}

// The HandlerFunc type is an adapter to allow the use of ordinary functions as HTTP handlers.
type HandlerFunc func(ResponseWriter, *Request)

// ServeHTTP calls f(w, r).
func (f HandlerFunc) ServeHTTP(w ResponseWriter, r *Request) {
	f(w, r)
}

// ServeMux is an HTTP request multiplexer.
type ServeMux struct {
	handlers map[string]Handler
}

// NewServeMux allocates and returns a new ServeMux.
func NewServeMux() *ServeMux {
	return &ServeMux{handlers: make(map[string]Handler)}
}

// DefaultServeMux is the default ServeMux used by Serve.
var DefaultServeMux = &ServeMux{}

func (mux *ServeMux) Handle(pattern string, handler Handler) {
	if mux.handlers == nil {
		mux.handlers = make(map[string]Handler)
	}
	mux.handlers[pattern] = handler
}

func (mux *ServeMux) HandleFunc(pattern string, handler func(ResponseWriter, *Request)) {
	mux.Handle(pattern, HandlerFunc(handler))
}

func (mux *ServeMux) ServeHTTP(w ResponseWriter, r *Request) {
	path := r.Path
	for i := range path {
		if path[i] == '?' {
			path = path[:i]
			break
		}
	}
	if mux.handlers != nil {
		if h, ok := mux.handlers[path]; ok {
			h.ServeHTTP(w, r)
			return
		}
	}
	w.WriteHeader(404)
}

func Handle(pattern string, handler Handler) {
	DefaultServeMux.Handle(pattern, handler)
}

func HandleFunc(pattern string, handler func(ResponseWriter, *Request)) {
	DefaultServeMux.HandleFunc(pattern, handler)
}

// A Server defines parameters for running an HTTP server.
type Server struct {
	Addr              string
	Handler           Handler
	ReadTimeout       time.Duration
	ReadHeaderTimeout time.Duration
	WriteTimeout      time.Duration
	IdleTimeout       time.Duration
	// MaxHeaderBytes bounds the request line and headers. Zero uses 4096.
	// The header table also limits requests and responses to 24 fields.
	MaxHeaderBytes int
	// MaxConnections bounds simultaneous connections and persistent workers.
	// Zero uses four. Each worker allocates its buffers once when Serve starts.
	MaxConnections int

	tlsConfig any
	doneChan  chan struct{}
	mu        sync.Mutex
	closed    bool
	listener  net.Listener
	workers   []serverConn
	available chan *serverConn
	wg        sync.WaitGroup
}

func (s *Server) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	if s.doneChan != nil {
		close(s.doneChan)
	}
	l := s.listener
	n := len(s.workers)
	s.mu.Unlock()
	if l != nil {
		l.Close()
	}
	for i := 0; i < n; i++ {
		s.mu.Lock()
		c := s.workers[i].conn
		s.mu.Unlock()
		if c != nil {
			c.Close()
		}
	}
	return nil
}

func (s *Server) ListenAndServe() error {
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return ErrServerClosed
	}
	addr := s.Addr
	if addr == "" {
		addr = ":80"
	}
	l, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	return s.Serve(l)
}

// Serve accepts HTTP/1.0 and HTTP/1.1 connections until Close or an accept
// error. It owns l and closes it on return. A Server serves only once.
//
// Workers, requests, headers, and buffers are reused across connections. The
// HTTP codec allocates no memory on successful request paths, including
// streamed bodies, after Serve has initialized its workers.
// Request chunk-size and trailer lines are bounded to 256 bytes each. Small
// unread bodies are drained; unread bodies over 4096 bytes close the connection.
// Handlers must not retain the Request, ResponseWriter, or borrowed strings
// after ServeHTTP returns. Listener/Conn implementations and handlers may
// allocate; configured deadlines may also allocate in the transport.
func (s *Server) Serve(l net.Listener) error {
	if l == nil {
		return errServerListener
	}
	s.mu.Lock()
	if s.closed || s.listener != nil {
		closed := s.closed
		s.mu.Unlock()
		l.Close()
		if closed {
			return ErrServerClosed
		}
		return errServerRunning
	}
	n := s.MaxConnections
	if n <= 0 {
		n = 4
	}
	headerBytes := s.MaxHeaderBytes
	if headerBytes <= 0 {
		headerBytes = 4096
	}
	s.listener = l
	s.doneChan = make(chan struct{})
	s.available = make(chan *serverConn, n)
	s.workers = make([]serverConn, n)
	for i := range s.workers {
		w := &s.workers[i]
		w.server = s
		w.input = make([]byte, headerBytes)
		w.jobs = make(chan net.Conn)
		s.available <- w
	}
	s.wg.Add(n)
	s.mu.Unlock()
	for i := range s.workers {
		go s.workers[i].run()
	}
	defer s.wg.Wait()
	defer s.Close()
	var retry time.Duration
	for {
		var w *serverConn
		select {
		case w = <-s.available:
		case <-s.doneChan:
			return ErrServerClosed
		}
		c, err := l.Accept()
		if err != nil {
			s.mu.Lock()
			closed := s.closed
			s.mu.Unlock()
			if closed {
				return ErrServerClosed
			}
			if ne, ok := err.(net.Error); ok && ne.Temporary() {
				s.available <- w
				if retry == 0 {
					retry = 5 * time.Millisecond
				} else if retry < time.Second {
					retry *= 2
				}
				time.Sleep(retry)
				continue
			}
			return err
		}
		retry = 0
		s.mu.Lock()
		if s.closed {
			s.mu.Unlock()
			c.Close()
			return ErrServerClosed
		}
		w.conn = c
		s.mu.Unlock()
		select {
		case w.jobs <- c:
		case <-s.doneChan:
			c.Close()
			return ErrServerClosed
		}
	}
}

var (
	errServerListener = errors.New("http: nil listener")
	errServerRunning  = errors.New("http: server already serving")
)

func ListenAndServe(addr string, handler Handler) error {
	srv := &Server{Addr: addr, Handler: handler}
	return srv.ListenAndServe()
}

// Serve serves HTTP on l with handler, or DefaultServeMux if handler is nil.
func Serve(l net.Listener, handler Handler) error {
	srv := &Server{Handler: handler}
	return srv.Serve(l)
}
