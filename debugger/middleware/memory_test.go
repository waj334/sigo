package middleware

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// TestMemoryAccessInStubSizedPieces checks reads and writes against a server
// that behaves like SiGo's GDB stub: it answers an m packet with at most 256
// bytes and refuses an M packet of more.
func TestMemoryAccessInStubSizedPieces(t *testing.T) {
	const limit = 256
	mem := make([]byte, 4096)
	for i := range mem {
		mem[i] = byte(i * 7)
	}
	ourSide, stubSide := net.Pipe()
	defer ourSide.Close()
	defer stubSide.Close()
	go func() {
		stub := rsp.NewConn(stubSide)
		stub.SetNoAck(true)
		for {
			ev, err := stub.ReadEvent()
			if err != nil {
				return
			}
			pkt := ev.String()
			var addr, n int
			switch {
			case strings.HasPrefix(pkt, "m"):
				fmt.Sscanf(pkt, "m%x,%x", &addr, &n)
				n = min(n, limit)
				_ = stub.SendPacketString(rsp.EncodeHex(mem[addr : addr+n]))
			case strings.HasPrefix(pkt, "M"):
				head, data, _ := strings.Cut(pkt, ":")
				fmt.Sscanf(head, "M%x,%x", &addr, &n)
				b, _ := rsp.DecodeHex(data)
				if n > limit || len(b) != n {
					_ = stub.SendPacketString("E01")
					continue
				}
				copy(mem[addr:], b)
				_ = stub.SendPacketString("OK")
			}
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	h := NewHandler(nil)
	h.upstream = rsp.NewConn(ourSide)
	h.upstream.SetNoAck(true)
	h.upCh = make(chan rxEvent, 8)
	go pumpConn(ctx, h.upstream, h.upCh)

	got, err := h.readMemoryContext(ctx, 100, 1000)
	if err != nil {
		t.Fatalf("1000-byte read: %v", err)
	}
	if !bytes.Equal(got, mem[100:1100]) {
		t.Fatal("1000-byte read returned the wrong bytes")
	}

	zeros := make([]byte, 700)
	if err := h.writeMemoryContext(ctx, 2000, zeros); err != nil {
		t.Fatalf("700-byte write: %v", err)
	}
	if !bytes.Equal(mem[2000:2700], zeros) || mem[1999] == 0 && mem[2700] == 0 {
		t.Fatal("700-byte write changed the wrong bytes")
	}
}
