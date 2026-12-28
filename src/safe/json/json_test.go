//sigo:safe
package json_test

import (
	"mem"
	sbytes "safe/bytes"
	sio "safe/io"
	sjson "safe/json"
	"testing"
)

func TestJSONEncodeAndPullParse(t *testing.T) {
	// 1. Encode compact JSON into a stack buffer (zero heap alloc)
	var buf [128]byte
	sw := sio.NewSliceWriter(mem.BorrowSliceMut(buf[:]))
	enc := sjson.NewEncoder(&sw)
	enc.BeginObject()
	enc.Key("dev")
	enc.String("stm32")
	enc.Key("hz")
	enc.Uint(480)
	enc.Key("ok")
	enc.Bool(true)
	enc.Key("vals")
	enc.BeginArray()
	enc.Int(-5)
	enc.Null()
	enc.EndArray()
	enc.EndObject()

	if enc.Err().Failed() {
		t.Fatalf("Encoder failed: %s", enc.Err().Error())
	}
	want := sbytes.FromString(`{"dev":"stm32","hz":480,"ok":true,"vals":[-5,null]}`)
	if !sbytes.Equal(sw.Bytes(), want) {
		t.Fatalf("encoded JSON mismatch (len=%d)", sw.Written())
	}

	// 2. Pull-parse the encoded JSON with zero heap allocations
	p := sjson.NewParser(sw.Bytes())
	tok, err := p.Next()
	if err.Failed() || tok.Kind != sjson.TokObjectStart {
		t.Fatal("expected TokObjectStart")
	}

	var sawDev, sawHz, sawOk, sawNeg5, sawNull bool
	for {
		tok, err = p.Next()
		if err.Failed() {
			t.Fatalf("Parser error: %s", err.Error())
		}
		if tok.Kind == sjson.TokEOF {
			break
		}
		if tok.Kind == sjson.TokString {
			if tok.EqualString("dev") {
				val, verr := p.Next()
				if verr.Failed() || val.Kind != sjson.TokString || !val.EqualString("stm32") {
					t.Fatal("dev field mismatch")
				}
				sawDev = true
			} else if tok.EqualString("hz") {
				val, verr := p.Next()
				n, nerr := val.Int64()
				if verr.Failed() || nerr.Failed() || n != 480 {
					t.Fatal("hz field mismatch")
				}
				sawHz = true
			} else if tok.EqualString("ok") {
				val, verr := p.Next()
				b, berr := val.Bool()
				if verr.Failed() || berr.Failed() || !b {
					t.Fatal("ok field mismatch")
				}
				sawOk = true
			}
		} else if tok.Kind == sjson.TokNumber {
			n, nerr := tok.Int64()
			if nerr.OK() && n == -5 {
				sawNeg5 = true
			}
		} else if tok.Kind == sjson.TokNull {
			sawNull = true
		}
	}

	if !sawDev || !sawHz || !sawOk || !sawNeg5 || !sawNull {
		t.Fatal("missing expected JSON tokens")
	}
}
