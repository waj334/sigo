// Package encoding declares standard byte and text serialization interfaces
// shared across binary and textual codecs.
package encoding

// BinaryMarshaler serializes a receiver into a newly returned byte slice.
type BinaryMarshaler interface {
	MarshalBinary() (data []byte, err error)
}

// BinaryUnmarshaler populates a receiver from its serialized byte form.
type BinaryUnmarshaler interface {
	UnmarshalBinary(data []byte) error
}

// BinaryAppender appends a receiver's binary representation onto b.
type BinaryAppender interface {
	AppendBinary(b []byte) ([]byte, error)
}

// TextMarshaler serializes a receiver into UTF-8 text.
type TextMarshaler interface {
	MarshalText() (text []byte, err error)
}

// TextUnmarshaler populates a receiver from UTF-8 text.
type TextUnmarshaler interface {
	UnmarshalText(text []byte) error
}

// TextAppender appends a receiver's UTF-8 text representation onto b.
type TextAppender interface {
	AppendText(b []byte) ([]byte, error)
}
