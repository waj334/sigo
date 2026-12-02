package base64

import (
	"bytes"
	"io"
	"runtime"
	"testing"
)

func TestRFC4648VectorsAndModes(t *testing.T) {
	vectors := []struct {
		raw    string
		std    string
		rawStd string
	}{
		{"", "", ""},
		{"f", "Zg==", "Zg"},
		{"fo", "Zm8=", "Zm8"},
		{"foo", "Zm9v", "Zm9v"},
		{"foob", "Zm9vYg==", "Zm9vYg"},
		{"fooba", "Zm9vYmE=", "Zm9vYmE"},
		{"foobar", "Zm9vYmFy", "Zm9vYmFy"},
		{"\xfb\xff\xbf", "+/+/", "+/+/"},
	}

	for _, tc := range vectors {
		if got := StdEncoding.EncodeToString([]byte(tc.raw)); got != tc.std {
			t.Fatalf("Std EncodeToString(%q) = %q, want %q", tc.raw, got, tc.std)
		}
		if got := RawStdEncoding.EncodeToString([]byte(tc.raw)); got != tc.rawStd {
			t.Fatalf("RawStd EncodeToString(%q) = %q, want %q", tc.raw, got, tc.rawStd)
		}
		dec, err := StdEncoding.DecodeString(tc.std)
		if err != nil || string(dec) != tc.raw {
			t.Fatalf("Std DecodeString(%q) = (%q, %v), want %q", tc.std, dec, err, tc.raw)
		}
		decRaw, err := RawStdEncoding.DecodeString(tc.rawStd)
		if err != nil || string(decRaw) != tc.raw {
			t.Fatalf("RawStd DecodeString(%q) = (%q, %v), want %q", tc.rawStd, decRaw, err, tc.raw)
		}
	}

	// URL-safe check on high-bit bytes.
	if got := URLEncoding.EncodeToString([]byte{0xfb, 0xff, 0xbf}); got != "-_-_" {
		t.Fatalf("URLEncoding = %q, want -_-_", got)
	}

	// Whitespace (CR/LF) inside encoded input must be ignored.
	decWS, err := StdEncoding.DecodeString("Zm9v\r\nYmFy\n")
	if err != nil || string(decWS) != "foobar" {
		t.Fatalf("CRLF decode = (%q, %v), want foobar", decWS, err)
	}

	// Strict mode must reject non-zero trailing pad bits ("Zh==" has low bits set).
	if _, err := StdEncoding.Strict().DecodeString("Zh=="); err == nil {
		t.Fatalf("expected Strict() to reject non-zero pad bits")
	}
	if _, err := StdEncoding.DecodeString("Z==="); err == nil {
		t.Fatalf("expected 1-char padded quantum to fail")
	}
}

func TestStreamEncoderAndDecoder(t *testing.T) {
	payload := []byte("embedded zero-allocation base64 streaming payload 0123456789!")
	var buf bytes.Buffer
	enc := NewEncoder(StdEncoding, &buf)
	for i := 0; i < len(payload); i += 5 {
		end := i + 5
		if end > len(payload) {
			end = len(payload)
		}
		if _, err := enc.Write(payload[i:end]); err != nil {
			t.Fatalf("Write: %v", err)
		}
	}
	if err := enc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	dec := NewDecoder(StdEncoding, &buf)
	got, err := io.ReadAll(dec)
	if err != nil {
		t.Fatalf("ReadAll: %v", err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatalf("roundtrip = %q, want %q", got, payload)
	}
}

var (
	b64MemBefore runtime.MemStats
	b64MemAfter  runtime.MemStats
	b64Raw       = []byte("0123456789abcdef0123456789abcdef01234567")
	b64EncBuf    [128]byte
	b64DecBuf    [128]byte
)

func TestZeroAllocEncodeDecode(t *testing.T) {
	encSlice := StdEncoding.AppendEncode(b64EncBuf[:0], b64Raw)
	if _, err := StdEncoding.AppendDecode(b64DecBuf[:0], encSlice); err != nil {
		t.Fatalf("warmup decode: %v", err)
	}

	runtime.ReadMemStats(&b64MemBefore)
	for i := 0; i < 200; i++ {
		out := StdEncoding.AppendEncode(b64EncBuf[:0], b64Raw)
		dec, err := StdEncoding.AppendDecode(b64DecBuf[:0], out)
		if err != nil || len(dec) != len(b64Raw) {
			t.Fatalf("iter %d failed: len=%d err=%v", i, len(dec), err)
		}
	}
	runtime.ReadMemStats(&b64MemAfter)

	if d := b64MemAfter.TotalAlloc - b64MemBefore.TotalAlloc; d != 0 {
		t.Fatalf("AppendEncode/AppendDecode allocated %d bytes (%d allocs)", d, b64MemAfter.Mallocs-b64MemBefore.Mallocs)
	}
}
