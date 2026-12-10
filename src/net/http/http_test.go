package http

import (
	"io"
	"net"
	"strings"
	"testing"
	"time"
)

func TestClientGetOverHostSocket(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}
	defer ln.Close()

	go func() {
		conn, aerr := ln.Accept()
		if aerr != nil {
			return
		}
		defer conn.Close()
		var reqBuf [512]byte
		_, _ = conn.Read(reqBuf[:])
		_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 11\r\n\r\nhello world"))
	}()

	var c Client
	resp, err := c.GetURL("http://" + ln.Addr().String() + "/test")
	if err != nil {
		t.Fatalf("GetURL: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		t.Fatalf("StatusCode = %d, want 200", resp.StatusCode)
	}
	body, err := io.ReadAll(&resp.Body)
	if err != nil {
		t.Fatalf("ReadAll: %v", err)
	}
	if !strings.EqualFold(string(body), "hello world") {
		t.Fatalf("body = %q, want %q", string(body), "hello world")
	}
}

func TestClientGetFromServerOverHostSocket(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	var mux ServeMux
	mux.HandleFunc("/hello", func(w ResponseWriter, r *Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.Write(unsafeStringToBytes("hello world"))
	})
	s := Server{Handler: &mux, ReadHeaderTimeout: time.Second, WriteTimeout: time.Second, MaxConnections: 2}
	done := make(chan error, 1)
	go func() { done <- s.Serve(l) }()
	defer s.Close()
	var c Client
	defer c.CloseIdleConnections()
	// The same socket handles multiple requests; the mux ignores query strings.
	for i := 0; i < 3; i++ {
		resp, err := c.GetURL("http://" + l.Addr().String() + "/hello?count=1")
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(&resp.Body)
		resp.Body.Close()
		if err != nil || resp.StatusCode != 200 || string(body) != "hello world" || resp.Header.Get("Content-Type") != "text/plain" {
			t.Fatalf("response: %d %q %v", resp.StatusCode, body, err)
		}
	}
	c.CloseIdleConnections()
	s.Close()
	select {
	case err := <-done:
		if err != ErrServerClosed {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("server did not stop")
	}
}
