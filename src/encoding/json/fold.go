package json

import (
	"unicode"
	"unicode/utf8"
)

// bytesEqualStr reports whether b and s contain identical bytes without
// allocating a temporary string.
func bytesEqualStr(b []byte, s string) bool {
	if len(b) != len(s) {
		return false
	}
	for i := 0; i < len(s); i++ {
		if b[i] != s[i] {
			return false
		}
	}
	return true
}

// fnvHashStr computes a 32-bit FNV-1a hash of s.
func fnvHashStr(s string) uint32 {
	var h uint32 = 2166136261
	for i := 0; i < len(s); i++ {
		h ^= uint32(s[i])
		h *= 16777619
	}
	return h
}

// fnvHashBytes computes a 32-bit FNV-1a hash of b.
func fnvHashBytes(b []byte) uint32 {
	var h uint32 = 2166136261
	for i := 0; i < len(b); i++ {
		h ^= uint32(b[i])
		h *= 16777619
	}
	return h
}

// equalFoldBytes reports whether UTF-8 byte slice b and string s match under
// Unicode simple case-folding without allocating.
func equalFoldBytes(b []byte, s string) bool {
	bi, si := 0, 0
	for bi < len(b) && si < len(s) {
		cb := b[bi]
		cs := s[si]
		if cb < utf8.RuneSelf && cs < utf8.RuneSelf {
			if cb != cs {
				lb := cb
				if lb >= 'A' && lb <= 'Z' {
					lb += 'a' - 'A'
				}
				ls := cs
				if ls >= 'A' && ls <= 'Z' {
					ls += 'a' - 'A'
				}
				if lb != ls {
					// ASCII 'K'/'k' and 'S'/'s' never fold to another ASCII letter,
					// and both bytes here are < 0x80 so Kelvin/long-s cannot apply.
					return false
				}
			}
			bi++
			si++
			continue
		}

		rb, wb := utf8.DecodeRune(b[bi:])
		rs, ws := utf8.DecodeRuneInString(s[si:])
		bi += wb
		si += ws
		if rb == rs {
			continue
		}
		if !runesEqualFold(rb, rs) {
			return false
		}
	}
	return bi == len(b) && si == len(s)
}

func runesEqualFold(r1, r2 rune) bool {
	if r1 == r2 {
		return true
	}
	if r2 < r1 {
		r1, r2 = r2, r1
	}
	if r2 < utf8.RuneSelf {
		return r1 >= 'A' && r1 <= 'Z' && r2 == r1+('a'-'A')
	}
	for f := unicode.SimpleFold(r1); f != r1; f = unicode.SimpleFold(f) {
		if f == r2 {
			return true
		}
	}
	return false
}
