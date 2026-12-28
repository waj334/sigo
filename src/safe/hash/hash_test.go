//sigo:safe
package hash_test

import (
	sbytes "safe/bytes"
	"safe/hash"
	"testing"
)

func TestCRC32AndFNV1a(t *testing.T) {
	// Standard IEEE CRC-32 test vector: "123456789" -> 0xCBF43926
	vec := sbytes.FromString("123456789")
	got := hash.ChecksumIEEE(vec)
	if got != 0xCBF43926 {
		t.Fatalf("ChecksumIEEE(\"123456789\") = 0x%08x, want 0xcbf43926", got)
	}

	// Streaming update matches one-shot
	h := hash.NewCRC32()
	h.Update(sbytes.FromString("1234"))
	h.Update(sbytes.FromString("56789"))
	if h.Sum() != 0xCBF43926 {
		t.Fatalf("streaming CRC32 = 0x%08x, want 0xcbf43926", h.Sum())
	}

	// Standard FNV-1a 32-bit vector: "foobar" -> 0xBF9CF968
	if f32 := hash.SumFNV1a32(sbytes.FromString("foobar")); f32 != 0xBF9CF968 {
		t.Fatalf("FNV1a32(\"foobar\") = 0x%08x, want 0xbf9cf968", f32)
	}

	// Standard FNV-1a 64-bit vector: "foobar" -> 0x85944171F73967E8
	if f64 := hash.SumFNV1a64(sbytes.FromString("foobar")); f64 != 0x85944171F73967E8 {
		t.Fatalf("FNV1a64(\"foobar\") = 0x%016x, want 0x85944171f73967e8", f64)
	}
}
