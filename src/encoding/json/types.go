package json

import (
	"errors"
	"strconv"
)

// Marshaler is implemented by types that emit their own valid JSON encoding.
type Marshaler interface {
	MarshalJSON() ([]byte, error)
}

// Unmarshaler is implemented by types that parse their own JSON representation.
type Unmarshaler interface {
	UnmarshalJSON([]byte) error
}

// RawMessage holds verbatim pre-encoded JSON bytes.
type RawMessage []byte

func (m RawMessage) MarshalJSON() ([]byte, error) {
	if m == nil {
		return []byte("null"), nil
	}
	return m, nil
}

func (m *RawMessage) UnmarshalJSON(data []byte) error {
	if m == nil {
		return errors.New("json.RawMessage: UnmarshalJSON on nil pointer")
	}
	if cap(*m) >= len(data) {
		dst := (*m)[:len(data)]
		copy(dst, data)
		*m = dst
		return nil
	}
	dup := make([]byte, len(data))
	copy(dup, data)
	*m = dup
	return nil
}

// Number preserves the exact textual digits of a decoded JSON number.
type Number string

func (n Number) String() string { return string(n) }

func (n Number) Float64() (float64, error) {
	return strconv.ParseFloat(string(n), 64)
}

func (n Number) Int64() (int64, error) {
	return strconv.ParseInt(string(n), 10, 64)
}

// Delim represents one of the four structural JSON delimiter tokens: '[', ']', '{', or '}'.
type Delim rune

func (d Delim) String() string {
	return string(rune(d))
}

// Token holds a decoded token returned by Decoder.Token (Delim, bool, float64,
// Number, string, or nil).
type Token any

// TokenKind classifies a zero-allocation RawToken read from a stream.
type TokenKind uint8

const (
	TokenInvalid TokenKind = iota
	TokenObjectStart
	TokenObjectEnd
	TokenArrayStart
	TokenArrayEnd
	TokenNull
	TokenBool
	TokenNumber
	TokenString
)

// RawToken is a value-typed token view borrowing directly from Decoder's
// internal buffer without interface boxing or heap allocation.
type RawToken struct {
	Kind      TokenKind
	Raw       []byte
	Unescaped []byte
	Bool      bool
	Offset    int64
}
