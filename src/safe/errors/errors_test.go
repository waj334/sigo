//sigo:safe
package errors_test

import (
	"safe/errors"
	"testing"
)

func TestErrAndResult(t *testing.T) {
	if !errors.OK.OK() || errors.OK.Failed() {
		t.Fatal("OK should report OK() == true")
	}
	if errors.OK.Error() != "ok" {
		t.Fatalf("OK.Error() = %q", errors.OK.Error())
	}

	e := errors.New(errors.ModUser, 42, "sensor timeout")
	if e.OK() || !e.Failed() {
		t.Fatal("custom Err should report Failed()")
	}
	if !e.Is(errors.New(errors.ModUser, 42, "other msg")) {
		t.Fatal("Is should match Module + Code")
	}
	if e.Is(errors.ErrEOF) {
		t.Fatal("Is should not match different error")
	}
	if e.Error() != "sensor timeout" {
		t.Fatalf("Error() = %q", e.Error())
	}

	okRes := errors.Ok(uint32(123))
	if !okRes.IsOK() || okRes.Unwrap() != 123 || okRes.UnwrapOr(9) != 123 {
		t.Fatal("Ok Result mismatch")
	}
	failRes := errors.Fail[uint32](errors.ErrEOF)
	if failRes.IsOK() || failRes.UnwrapOr(9) != 9 || !failRes.Err.Is(errors.ErrEOF) {
		t.Fatal("Fail Result mismatch")
	}
}
