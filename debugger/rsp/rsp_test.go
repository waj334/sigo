package rsp

import (
	"bytes"
	"errors"
	"net"
	"testing"
)

func TestBinaryEscapeRoundTripAllBytes(t *testing.T) {
	raw := make([]byte, 256)
	for i := range raw {
		raw[i] = byte(i)
	}

	escaped := EscapeBinary(raw)
	for _, forbidden := range []byte{ByteStart, ByteEnd, ByteRLE} {
		if bytes.IndexByte(escaped, forbidden) >= 0 {
			t.Fatalf("escaped output still contains forbidden byte 0x%02x", forbidden)
		}
	}

	got := UnescapeBinary(escaped)
	if !bytes.Equal(got, raw) {
		t.Fatalf("UnescapeBinary(EscapeBinary(raw)) mismatch")
	}
}

func TestExpandRLEAndDecodeHex(t *testing.T) {
	// ' ' (ASCII 32) repeats previous char (32 - 29) = 3 additional times -> 4 total '0's.
	// '"' (ASCII 34) repeats previous char (34 - 29) = 5 additional times -> 6 total 'f's.
	expanded, err := ExpandRLE([]byte("120* f*\"34"))
	if err != nil {
		t.Fatalf("ExpandRLE failed: %v", err)
	}
	const want = "120000ffffff34"
	if string(expanded) != want {
		t.Fatalf("ExpandRLE = %q, want %q", string(expanded), want)
	}

	decoded, err := DecodeHex("0* 0* ")
	if err != nil {
		t.Fatalf("DecodeHex with RLE failed: %v", err)
	}
	if !bytes.Equal(decoded, []byte{0, 0, 0, 0}) {
		t.Fatalf("DecodeHex = %x, want 00000000", decoded)
	}

	// Malformed RLE cases: leading '*', trailing '*', repeat < 32, '#' or '$' repeat.
	for _, bad := range []string{"* ", "0*", "0*\x1f", "0*$", "0*#"} {
		if _, err := ExpandRLE([]byte(bad)); !errors.Is(err, ErrInvalidRLE) {
			t.Fatalf("ExpandRLE(%q) error = %v, want ErrInvalidRLE", bad, err)
		}
	}
}

func TestULEHelpers(t *testing.T) {
	if s := EncodeULE32(0x12345678); s != "78563412" {
		t.Fatalf("EncodeULE32 = %q, want 78563412", s)
	}
	v32, err := DecodeULE32("78563412")
	if err != nil || v32 != 0x12345678 {
		t.Fatalf("DecodeULE32 = 0x%x, err=%v", v32, err)
	}

	if s := EncodeULE64(0x0102030405060708); s != "0807060504030201" {
		t.Fatalf("EncodeULE64 = %q, want 0807060504030201", s)
	}
	v64, err := DecodeULE64("0807060504030201")
	if err != nil || v64 != 0x0102030405060708 {
		t.Fatalf("DecodeULE64 = 0x%x, err=%v", v64, err)
	}
}

func TestConnAckNackNoAckAndInterrupt(t *testing.T) {
	c1, c2 := net.Pipe()
	defer c1.Close()
	defer c2.Close()

	server := NewConn(c2)

	errCh := make(chan error, 1)
	go func() {
		// 1. Expect packet after initial bad checksum + resync + valid retry.
		ev, err := server.ReadEvent()
		if err != nil {
			errCh <- err
			return
		}
		if ev.Kind != EventPacket || ev.String() != "qSupported" {
			errCh <- errors.New("unexpected first packet: " + ev.String())
			return
		}
		if err := server.SendPacketString("QStartNoAckMode+"); err != nil {
			errCh <- err
			return
		}

		// 2. QStartNoAckMode transition.
		ev, err = server.ReadEvent()
		if err != nil {
			errCh <- err
			return
		}
		if ev.String() != "QStartNoAckMode" {
			errCh <- errors.New("expected QStartNoAckMode, got " + ev.String())
			return
		}
		if err := server.SendPacketString("OK"); err != nil {
			errCh <- err
			return
		}
		server.SetNoAck(true)

		// 3. Out-of-band Ctrl-C (0x03) followed by no-ack packet.
		ev, err = server.ReadEvent()
		if err != nil {
			errCh <- err
			return
		}
		if ev.Kind != EventInterrupt {
			errCh <- errors.New("expected EventInterrupt")
			return
		}

		ev, err = server.ReadEvent()
		if err != nil {
			errCh <- err
			return
		}
		if ev.Kind != EventPacket || ev.String() != "g" {
			errCh <- errors.New("expected g packet, got " + ev.String())
			return
		}
		errCh <- server.SendPacketString("00000000")
	}()

	// Send a packet with bad checksum -> server must reply '-'.
	if _, err := c1.Write([]byte("$qSupported#00")); err != nil {
		t.Fatal(err)
	}
	var ackBuf [1]byte
	if _, err := c1.Read(ackBuf[:]); err != nil {
		t.Fatal(err)
	}
	if ackBuf[0] != ByteNack {
		t.Fatalf("expected NACK '-', got %q", ackBuf[0])
	}

	// Send truncated packet "$junk" immediately resynced by valid "$qSupported#37".
	validQSup := append([]byte("$junk"), FormatPacketString("qSupported")...)
	if _, err := c1.Write(validQSup); err != nil {
		t.Fatal(err)
	}
	if _, err := c1.Read(ackBuf[:]); err != nil {
		t.Fatal(err)
	}
	if ackBuf[0] != ByteAck {
		t.Fatalf("expected ACK '+', got %q", ackBuf[0])
	}

	client := NewConn(c1)
	rep, err := client.ReadEvent()
	if err != nil {
		t.Fatal(err)
	}
	if rep.String() != "QStartNoAckMode+" {
		t.Fatalf("got %q, want QStartNoAckMode+", rep.String())
	}

	// Test NACK retransmission from server: write '-' directly and verify server resends.
	if _, err := c1.Write([]byte{ByteNack}); err != nil {
		t.Fatal(err)
	}
	resent, err := client.ReadEvent()
	if err != nil {
		t.Fatal(err)
	}
	if resent.String() != "QStartNoAckMode+" {
		t.Fatalf("retransmitted = %q, want QStartNoAckMode+", resent.String())
	}

	// Switch to QStartNoAckMode.
	if err := client.SendPacketString("QStartNoAckMode"); err != nil {
		t.Fatal(err)
	}
	okEv, err := client.ReadEvent()
	if err != nil || okEv.String() != "OK" {
		t.Fatalf("QStartNoAckMode reply = %q, err=%v", okEv.String(), err)
	}
	client.SetNoAck(true)

	// Send Ctrl-C (0x03) and a no-ack packet.
	if err := client.SendInterrupt(); err != nil {
		t.Fatal(err)
	}
	if err := client.SendPacketString("g"); err != nil {
		t.Fatal(err)
	}
	gRep, err := client.ReadEvent()
	if err != nil || gRep.String() != "00000000" {
		t.Fatalf("g reply = %q, err=%v", gRep.String(), err)
	}

	if err := <-errCh; err != nil {
		t.Fatalf("server goroutine error: %v", err)
	}
}
