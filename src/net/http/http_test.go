package http

import (
	"io"
	"net"
	"strings"
	"testing"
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
