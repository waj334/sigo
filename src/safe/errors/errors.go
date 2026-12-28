//sigo:safe
package errors

// Err is a zero-allocation, fixed-size value error suitable for --gc=none and
// strict safety builds. The zero value (OK) represents no error.
type Err struct {
	Module uint16
	Code   uint16
	Msg    string
}

// OK is the zero value representing success.
var OK = Err{}

// Standard error module identifiers. User packages should start at ModUser.
const (
	ModNone        uint16 = 0
	ModCommon      uint16 = 1
	ModIO          uint16 = 2
	ModSync        uint16 = 3
	ModStrconv     uint16 = 4
	ModBinary      uint16 = 5
	ModCollections uint16 = 6
	ModJSON        uint16 = 7
	ModUser        uint16 = 0x1000
)

// Common sentinel errors.
var (
	ErrInvalidArg    = Err{Module: ModCommon, Code: 1, Msg: "invalid argument"}
	ErrOutOfRange    = Err{Module: ModCommon, Code: 2, Msg: "index out of range"}
	ErrFull          = Err{Module: ModCommon, Code: 3, Msg: "buffer full"}
	ErrEmpty         = Err{Module: ModCommon, Code: 4, Msg: "buffer empty"}
	ErrClosed        = Err{Module: ModCommon, Code: 5, Msg: "closed"}
	ErrBusy          = Err{Module: ModCommon, Code: 6, Msg: "resource busy"}
	ErrOverflow      = Err{Module: ModCommon, Code: 7, Msg: "overflow"}
	ErrSyntax        = Err{Module: ModCommon, Code: 8, Msg: "invalid syntax"}
	ErrEOF           = Err{Module: ModIO, Code: 1, Msg: "EOF"}
	ErrUnexpectedEOF = Err{Module: ModIO, Code: 2, Msg: "unexpected EOF"}
	ErrShortBuffer   = Err{Module: ModIO, Code: 3, Msg: "short buffer"}
	ErrShortWrite    = Err{Module: ModIO, Code: 4, Msg: "short write"}
)

// New constructs a value Err with a static message.
//
//sigo:inline
func New(module, code uint16, msg string) Err {
	return Err{Module: module, Code: code, Msg: msg}
}

// OK reports whether e represents success (no error).
//
//sigo:inline
func (e Err) OK() bool {
	return e.Module == 0 && e.Code == 0
}

// Failed reports whether e represents an error.
//
//sigo:inline
func (e Err) Failed() bool {
	return !e.OK()
}

// Is reports whether e has the same (Module, Code) identity as target.
//
//sigo:inline
func (e Err) Is(target Err) bool {
	return e.Module == target.Module && e.Code == target.Code
}

// Error returns e's static message string (or "ok" when e.OK()).
func (e Err) Error() string {
	if e.OK() {
		return "ok"
	}
	if len(e.Msg) == 0 {
		return "error"
	}
	return e.Msg
}

// Result pairs a value of type T with a zero-allocation Err.
type Result[T any] struct {
	Val T
	Err Err
}

// Ok wraps a successful value into a Result[T].
//
//sigo:inline
func Ok[T any](v T) Result[T] {
	return Result[T]{Val: v}
}

// Fail wraps an error into a Result[T].
//
//sigo:inline
func Fail[T any](err Err) Result[T] {
	return Result[T]{Err: err}
}

// IsOK reports whether r holds a valid value without error.
//
//sigo:inline
func (r Result[T]) IsOK() bool {
	return r.Err.OK()
}

// Unwrap returns r.Val or panics with r.Err.Error() if r failed.
func (r Result[T]) Unwrap() T {
	if r.Err.Failed() {
		panic(r.Err.Error())
	}
	return r.Val
}

// UnwrapOr returns r.Val if r.IsOK(), otherwise fallback.
//
//sigo:inline
func (r Result[T]) UnwrapOr(fallback T) T {
	if r.Err.OK() {
		return r.Val
	}
	return fallback
}
