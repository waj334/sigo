//sigo:safe
package strconv_test

import (
	"mem"
	sbytes "safe/bytes"
	"safe/errors"
	"safe/strconv"
	"testing"
)

func TestFormatAndParse(t *testing.T) {
	var buf [32]byte

	n, err := strconv.FormatInt(mem.BorrowSliceMut(buf[:]), -123456, 10)
	if err.Failed() || !sbytes.Equal(mem.BorrowSlice(buf[:n]), sbytes.FromString("-123456")) {
		t.Fatalf("FormatInt failed: n=%d err=%s", n, err.Error())
	}

	n, err = strconv.FormatHex(mem.BorrowSliceMut(buf[:]), 0x2a, 4, true)
	if err.Failed() || !sbytes.Equal(mem.BorrowSlice(buf[:n]), sbytes.FromString("002A")) {
		t.Fatalf("FormatHex failed: n=%d err=%s", n, err.Error())
	}

	n, err = strconv.FormatFloat(mem.BorrowSliceMut(buf[:]), -3.14159, 2)
	if err.Failed() || !sbytes.Equal(mem.BorrowSlice(buf[:n]), sbytes.FromString("-3.14")) {
		t.Fatalf("FormatFloat failed: n=%d err=%s", n, err.Error())
	}

	iv, ierr := strconv.ParseInt(sbytes.FromString("-42"), 10, 32)
	if ierr.Failed() || iv != -42 {
		t.Fatalf("ParseInt(-42) = (%d, %s)", iv, ierr.Error())
	}

	uv, uerr := strconv.ParseUint(sbytes.FromString("0xBEEF"), 0, 16)
	if uerr.Failed() || uv != 0xBEEF {
		t.Fatalf("ParseUint(0xBEEF) = (%d, %s)", uv, uerr.Error())
	}

	if _, ovErr := strconv.ParseUint(sbytes.FromString("300"), 10, 8); !ovErr.Is(errors.ErrOverflow) {
		t.Fatalf("expected ErrOverflow for 300 in 8-bit, got %s", ovErr.Error())
	}

	bv, berr := strconv.ParseBool(sbytes.FromString("true"))
	if berr.Failed() || !bv {
		t.Fatal("ParseBool(true) failed")
	}
}
