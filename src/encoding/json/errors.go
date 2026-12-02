// Package json implements RFC 8259 JSON serialization and deserialization
// engineered for minimal memory footprint and zero steady-state heap
// allocations on embedded targets.
package json

import (
	"reflect"
	"strconv"
)

// SyntaxError describes a malformed JSON input byte stream at Offset.
type SyntaxError struct {
	msg    string
	Offset int64
}

func (e *SyntaxError) Error() string { return e.msg }

// UnmarshalTypeError reports a JSON value incompatible with the target Go type.
type UnmarshalTypeError struct {
	Value  string
	Type   reflect.Type
	Offset int64
	Struct string
	Field  string
}

func (e *UnmarshalTypeError) Error() string {
	typeStr := "<nil>"
	if e.Type != nil {
		typeStr = e.Type.String()
	}
	if e.Struct != "" || e.Field != "" {
		return "json: cannot unmarshal " + e.Value + " into Go struct field " + e.Struct + "." + e.Field + " of type " + typeStr
	}
	return "json: cannot unmarshal " + e.Value + " into Go value of type " + typeStr
}

// InvalidUnmarshalError indicates a nil or non-pointer destination passed to Unmarshal.
type InvalidUnmarshalError struct {
	Type reflect.Type
}

func (e *InvalidUnmarshalError) Error() string {
	if e.Type == nil {
		return "json: Unmarshal(nil)"
	}
	if e.Type.Kind() != reflect.Pointer {
		return "json: Unmarshal(non-pointer " + e.Type.String() + ")"
	}
	return "json: Unmarshal(nil " + e.Type.String() + ")"
}

// UnsupportedTypeError reports attempting to serialize an unsupported Go type
// such as chan, func, or complex numbers.
type UnsupportedTypeError struct {
	Type reflect.Type
}

func (e *UnsupportedTypeError) Error() string {
	if e.Type == nil {
		return "json: unsupported type: <nil>"
	}
	return "json: unsupported type: " + e.Type.String()
}

// UnsupportedValueError reports attempting to serialize an invalid runtime
// value such as NaN, Inf, or cyclic pointer structures.
type UnsupportedValueError struct {
	Value reflect.Value
	Str   string
}

func (e *UnsupportedValueError) Error() string {
	return "json: unsupported value: " + e.Str
}

// MarshalerError wraps an error returned by MarshalJSON or MarshalText/AppendText.
type MarshalerError struct {
	Type       reflect.Type
	Err        error
	sourceFunc string
}

func (e *MarshalerError) Error() string {
	fn := e.sourceFunc
	if fn == "" {
		fn = "MarshalJSON"
	}
	typeStr := "<nil>"
	if e.Type != nil {
		typeStr = e.Type.String()
	}
	errMsg := "<nil>"
	if e.Err != nil {
		errMsg = e.Err.Error()
	}
	return "json: error calling " + fn + " for type " + typeStr + ": " + errMsg
}

func (e *MarshalerError) Unwrap() error { return e.Err }

func newSyntaxError(msg string, offset int) *SyntaxError {
	return &SyntaxError{
		msg:    msg,
		Offset: int64(offset),
	}
}

func describeInvalidByte(c byte) string {
	if c >= 0x20 && c < 0x7F {
		return "'" + string(c) + "'"
	}
	return "'\\x" + hexByteString(c) + "'"
}

func hexByteString(b byte) string {
	const hex = "0123456789abcdef"
	var out [2]byte
	out[0] = hex[b>>4]
	out[1] = hex[b&0x0F]
	return strconv.Itoa(int(b))[0:0] + string(out[:])
}
