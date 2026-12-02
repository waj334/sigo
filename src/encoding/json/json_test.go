package json

import (
	"bytes"
	"errors"
	"io"
	"math"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

// Custom marshaler / appender test types.
type hexID uint32

func (h hexID) AppendText(b []byte) ([]byte, error) {
	b = appendStr(b, "0x")
	v := uint32(h)
	if v == 0 {
		return appendByte(b, '0'), nil
	}
	digits := 0
	for tmp := v; tmp > 0; tmp >>= 4 {
		digits++
	}
	for shift := (digits - 1) * 4; shift >= 0; shift -= 4 {
		b = appendByte(b, hexDigits[(v>>uint(shift))&0xF])
	}
	return b, nil
}

func (h *hexID) UnmarshalText(text []byte) error {
	if len(text) < 3 || text[0] != '0' || (text[1] != 'x' && text[1] != 'X') {
		return errors.New("bad hexID prefix")
	}
	var v uint32
	for i := 2; i < len(text); i++ {
		c := text[i]
		v <<= 4
		switch {
		case c >= '0' && c <= '9':
			v |= uint32(c - '0')
		case c >= 'a' && c <= 'f':
			v |= uint32(c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			v |= uint32(c - 'A' + 10)
		default:
			return errors.New("bad hex digit")
		}
	}
	*h = hexID(v)
	return nil
}

type customPair struct {
	A int
	B int
}

func (p customPair) MarshalJSON() ([]byte, error) {
	var b [32]byte
	out := append(b[:0], '[')
	out = strconv.AppendInt(out, int64(p.A), 10)
	out = append(out, ',')
	out = strconv.AppendInt(out, int64(p.B), 10)
	out = append(out, ']')
	res := make([]byte, len(out))
	copy(res, out)
	return res, nil
}

func (p *customPair) UnmarshalJSON(data []byte) error {
	var arr [2]int
	if err := Unmarshal(data, &arr); err != nil {
		return err
	}
	p.A = arr[0]
	p.B = arr[1]
	return nil
}

type customZero struct {
	Sentinel int
}

func (z customZero) IsZero() bool {
	return z.Sentinel == -1
}

type embeddedBase struct {
	BaseID   int    `json:"base_id"`
	Shadowed string `json:"shadowed"`
}

type embeddedPtrMeta struct {
	Firmware string `json:"fw"`
}

type ambigLeft struct {
	Clash int `json:"clash"`
}

type ambigRight struct {
	Clash int `json:"clash"`
}

type complexRecord struct {
	embeddedBase
	*embeddedPtrMeta
	ambigLeft
	ambigRight

	Shadowed   string     `json:"shadowed"` // Dominates embeddedBase.Shadowed
	LiteralHyp string     `json:"-,"`       // Named literally "-"
	Ignored    string     `json:"-"`
	OptEmpty   string     `json:"opt_empty,omitempty"`
	OptZero    customZero `json:"opt_zero,omitzero"`
	QuotedInt  int64      `json:"quoted_int,string"`
	QuotedBool bool       `json:"quoted_bool,string"`
	QuotedStr  string     `json:"quoted_str,string"`
	DeviceID   hexID      `json:"device_id"`
	Pair       customPair `json:"pair"`
	Raw        RawMessage `json:"raw"`
	Binary     []byte     `json:"binary"`
	Fixed      [3]uint8   `json:"fixed"`
	Num        Number     `json:"num"`
	Readings   []float64  `json:"readings"`
}

func TestValidCompactIndentAndEscapes(t *testing.T) {
	validInputs := []string{
		`null`, `true`, `false`, `0`, `-0`, `42`, `-3.14159e+10`, `""`,
		`"hello\n\t\"world\"\/\b\f\u0041\uD83D\uDE80"`,
		`[]`, `{}`, ` [ 1 , [ 2 , { "a" : [ true , null ] } ] ] `,
	}
	for _, s := range validInputs {
		if !Valid([]byte(s)) {
			t.Errorf("Valid(%q) = false, want true", s)
		}
	}

	// Build 80-level nested array (> 64-bit register fast stack) and verify Valid.
	deep := strings.Repeat("[", 80) + "1" + strings.Repeat("]", 80)
	if !Valid([]byte(deep)) {
		t.Fatalf("expected 80-level nested JSON array to be valid")
	}

	invalidInputs := []string{
		``, `   `, `{`, `}`, `[1,]`, `{"a":1,}`, `{"a"}`, `{1:2}`,
		`01`, `-01`, `.5`, `1.`, `1e`, `1e+`, `tru`, `fals`, `nul`,
		"\"raw\nnewline\"", `"bad\xescape"`, `"bad\u123G"`, `true false`,
	}
	for _, s := range invalidInputs {
		if Valid([]byte(s)) {
			t.Errorf("Valid(%q) = true, want false", s)
		}
	}

	// Surrogate pair + lone surrogate unmarshaling.
	var decodedStr string
	if err := Unmarshal([]byte(`"rocket:\uD83D\uDE80 lone:\uD800!"`), &decodedStr); err != nil {
		t.Fatalf("Unmarshal surrogates failed: %v", err)
	}
	if decodedStr != "rocket:🚀 lone:\uFFFD!" {
		t.Fatalf("surrogate decode = %q, want %q", decodedStr, "rocket:🚀 lone:\uFFFD!")
	}

	// Compact & Indent & HTMLEscape.
	var cbuf bytes.Buffer
	if err := Compact(&cbuf, []byte(" { \"a\" : [ 1 , 2 ] , \"html\" : \"<script>&</script>\" } ")); err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if cbuf.String() != `{"a":[1,2],"html":"\u003cscript\u003e\u0026\u003c/script\u003e"}` {
		t.Fatalf("Compact output = %s", cbuf.String())
	}

	var ibuf bytes.Buffer
	if err := Indent(&ibuf, []byte(`{"x":[1,{}],"y":true}`), ">", "  "); err != nil {
		t.Fatalf("Indent failed: %v", err)
	}
	wantIndented := "{\n>  \"x\": [\n>    1,\n>    {}\n>  ],\n>  \"y\": true\n>}"
	if ibuf.String() != wantIndented {
		t.Fatalf("Indent =\n%s\nwant:\n%s", ibuf.String(), wantIndented)
	}
}

func TestStructTagsEmbeddingAndCustomInterfaces(t *testing.T) {
	in := complexRecord{
		embeddedBase:    embeddedBase{BaseID: 7, Shadowed: "inner-ignored"},
		embeddedPtrMeta: &embeddedPtrMeta{Firmware: "v2.4.1"},
		ambigLeft:       ambigLeft{Clash: 1},
		ambigRight:      ambigRight{Clash: 2},
		Shadowed:        "outer-wins",
		LiteralHyp:      "dash-val",
		Ignored:         "secret",
		OptEmpty:        "",
		OptZero:         customZero{Sentinel: -1}, // IsZero() == true -> omitted!
		QuotedInt:       -9001,
		QuotedBool:      true,
		QuotedStr:       "hello",
		DeviceID:        0xCAFE,
		Pair:            customPair{A: 10, B: 20},
		Raw:             RawMessage(`{"nested":true}`),
		Binary:          []byte{1, 2, 3, 4},
		Fixed:           [3]uint8{7, 8, 9},
		Num:             Number("1234567890123456789"),
		Readings:        []float64{1.5, 2.25},
	}

	wire, err := Marshal(&in)
	if err != nil {
		t.Fatalf("Marshal complexRecord failed: %v", err)
	}
	s := string(wire)
	if strings.Contains(s, `"clash"`) {
		t.Fatalf("ambiguous embedded field 'clash' should have been canceled: %s", s)
	}
	if strings.Contains(s, `"secret"`) || strings.Contains(s, `"opt_empty"`) || strings.Contains(s, `"opt_zero"`) {
		t.Fatalf("ignored/omitted fields present in output: %s", s)
	}
	if !strings.Contains(s, `"-":"dash-val"`) || !strings.Contains(s, `"quoted_int":"-9001"`) ||
		!strings.Contains(s, `"quoted_str":"\"hello\""`) || !strings.Contains(s, `"device_id":"0xcafe"`) {
		t.Fatalf("missing expected encoded fields in: %s", s)
	}

	// Unmarshal back (including case-insensitive field key `"BASE_ID"` and auto-allocating *embeddedPtrMeta).
	mutated := strings.Replace(s, `"base_id":7`, `"BASE_ID":77`, 1)
	var out complexRecord
	if err := Unmarshal([]byte(mutated), &out); err != nil {
		t.Fatalf("Unmarshal complexRecord failed: %v", err)
	}
	if out.BaseID != 77 || out.embeddedPtrMeta == nil || out.Firmware != "v2.4.1" {
		t.Fatalf("embedded fields mismatch: BaseID=%d meta=%+v", out.BaseID, out.embeddedPtrMeta)
	}
	if out.Shadowed != "outer-wins" || out.LiteralHyp != "dash-val" || out.QuotedInt != -9001 ||
		!out.QuotedBool || out.QuotedStr != "hello" || out.DeviceID != 0xCAFE {
		t.Fatalf("scalar/tagged fields mismatch: %+v", out)
	}
	if out.Pair != (customPair{A: 10, B: 20}) || string(out.Raw) != `{"nested":true}` ||
		!bytes.Equal(out.Binary, []byte{1, 2, 3, 4}) || out.Fixed != [3]uint8{7, 8, 9} {
		t.Fatalf("composite fields mismatch: %+v", out)
	}
	if i64, err := out.Num.Int64(); err != nil || i64 != 1234567890123456789 {
		t.Fatalf("Number.Int64 = (%d, %v)", i64, err)
	}

	// Verify extreme integer and float formatting/roundtrips (MinInt64, MaxUint64, 0.1+0.2, scientific exponents).
	type numEdge struct {
		MinI int64   `json:"min_i"`
		MaxU uint64  `json:"max_u"`
		Inex float64 `json:"inex"`
		Tiny float64 `json:"tiny"`
		Huge float64 `json:"huge"`
	}
	edgeIn := numEdge{
		MinI: math.MinInt64,
		MaxU: math.MaxUint64,
		Inex: 0.1 + 0.2,
		Tiny: 1e-7,
		Huge: 1e21,
	}
	edgeWire, err := Marshal(&edgeIn)
	if err != nil {
		t.Fatalf("Marshal numEdge failed: %v", err)
	}
	var edgeOut numEdge
	if err := Unmarshal(edgeWire, &edgeOut); err != nil || edgeOut != edgeIn {
		t.Fatalf("numEdge roundtrip mismatch: got %+v (%s), want %+v, err=%v", edgeOut, edgeWire, edgeIn, err)
	}
	if !strings.Contains(string(edgeWire), `"tiny":1e-7`) || !strings.Contains(string(edgeWire), `"huge":1e+21`) {
		t.Fatalf("unexpected scientific exponent formatting: %s", edgeWire)
	}
}

func TestUntypedAnyMapsAndErrorTypes(t *testing.T) {
	var anyVal any
	t.Run("unmarshal_any", func(t *testing.T) {
		doc := `{"flag":true,"count":42,"label":"sensor","items":[1,"two",null,{"nested":false}]}`
		if err := Unmarshal([]byte(doc), &anyVal); err != nil {
			t.Fatalf("Unmarshal into *any failed: %v", err)
		}
		m, ok := anyVal.(map[string]any)
		if !ok {
			t.Fatalf("expected map[string]any, got %T", anyVal)
		}
		if m["flag"] != true || m["count"] != float64(42) || m["label"] != "sensor" {
			t.Fatalf("unexpected map entries: %+v", m)
		}
		items, ok := m["items"].([]any)
		if !ok || len(items) != 4 || items[2] != nil {
			t.Fatalf("unexpected items slice: %+v", m["items"])
		}
	})

	t.Run("marshal_sorted_any", func(t *testing.T) {
		roundtrip, err := Marshal(anyVal)
		if err != nil {
			t.Fatalf("Marshal(anyVal) failed: %v", err)
		}
		wantSorted := `{"count":42,"flag":true,"items":[1,"two",null,{"nested":false}],"label":"sensor"}`
		if string(roundtrip) != wantSorted {
			t.Fatalf("Marshal(anyVal) =\n%s\nwant:\n%s", roundtrip, wantSorted)
		}
	})

	t.Run("int_key_map", func(t *testing.T) {
		intMap := map[int]string{10: "ten", 2: "two"}
		imBytes, err := Marshal(intMap)
		if err != nil || string(imBytes) != `{"10":"ten","2":"two"}` {
			t.Fatalf("Marshal map[int]string = (%s, %v)", imBytes, err)
		}
		var imOut map[int]string
		if err := Unmarshal(imBytes, &imOut); err != nil || imOut[10] != "ten" || imOut[2] != "two" {
			t.Fatalf("Unmarshal map[int]string = (%+v, %v)", imOut, err)
		}
	})

	t.Run("error_types", func(t *testing.T) {
		var i8 int8
		var typeErr *UnmarshalTypeError
		if err := Unmarshal([]byte(`200`), &i8); !errors.As(err, &typeErr) {
			t.Fatalf("expected *UnmarshalTypeError on int8 overflow, got %T (%v)", err, err)
		}
		var invErr *InvalidUnmarshalError
		if err := Unmarshal([]byte(`1`), 123); !errors.As(err, &invErr) {
			t.Fatalf("expected *InvalidUnmarshalError on non-pointer, got %T (%v)", err, err)
		}
		var unsupType *UnsupportedTypeError
		if _, err := Marshal(make(chan int)); !errors.As(err, &unsupType) {
			t.Fatalf("expected *UnsupportedTypeError on chan, got %T (%v)", err, err)
		}
		var unsupVal *UnsupportedValueError
		if _, err := Marshal(math.NaN()); !errors.As(err, &unsupVal) {
			t.Fatalf("expected *UnsupportedValueError on NaN, got %T (%v)", err, err)
		}
	})
}

// oneByteReader delivers at most 1 byte per Read call to stress streaming boundaries.
type oneByteReader struct {
	data []byte
	pos  int
}

func (r *oneByteReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	if len(p) == 0 {
		return 0, nil
	}
	p[0] = r.data[r.pos]
	r.pos++
	return 1, nil
}

func TestStreamEncoderDecoderAndTokens(t *testing.T) {
	var wire bytes.Buffer
	enc := NewEncoder(&wire)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(map[string]string{"tag": "<ok>"}); err != nil {
		t.Fatalf("Encode 1: %v", err)
	}
	if err := enc.Encode(123456); err != nil {
		t.Fatalf("Encode 2: %v", err)
	}
	if !strings.Contains(wire.String(), "<ok>") {
		t.Fatalf("SetEscapeHTML(false) still escaped '<ok>': %s", wire.String())
	}

	// Decode fragmented 1-byte stream with UseNumber() + DisallowUnknownFields().
	dec := NewDecoder(&oneByteReader{data: wire.Bytes()})
	dec.UseNumber()

	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		t.Fatalf("Decode 1: %v", err)
	}
	if m["tag"] != "<ok>" {
		t.Fatalf("Decode 1 got %+v", m)
	}

	var nVal any
	if err := dec.Decode(&nVal); err != nil {
		t.Fatalf("Decode 2: %v", err)
	}
	if num, ok := nVal.(Number); !ok || string(num) != "123456" {
		t.Fatalf("expected Number(123456), got %T (%v)", nVal, nVal)
	}

	// Token() + More() walk over nested JSON.
	tokDec := NewDecoder(&oneByteReader{data: []byte(`{"arr":[true,null,"hi"]}`)})
	tok, err := tokDec.Token()
	if err != nil || tok != Delim('{') {
		t.Fatalf("tok 1 = (%v, %v)", tok, err)
	}
	if !tokDec.More() {
		t.Fatalf("expected More() == true inside object")
	}
	keyTok, err := tokDec.Token()
	if err != nil || keyTok != "arr" {
		t.Fatalf("keyTok = (%v, %v)", keyTok, err)
	}
	arrStart, err := tokDec.Token()
	if err != nil || arrStart != Delim('[') {
		t.Fatalf("arrStart = (%v, %v)", arrStart, err)
	}
	var elems []any
	for tokDec.More() {
		v, err := tokDec.Token()
		if err != nil {
			t.Fatalf("elem Token: %v", err)
		}
		elems = append(elems, v)
	}
	if len(elems) != 3 || elems[0] != true || elems[1] != nil || elems[2] != "hi" {
		t.Fatalf("unexpected token elems: %+v", elems)
	}
	if endArr, err := tokDec.Token(); err != nil || endArr != Delim(']') {
		t.Fatalf("endArr = (%v, %v)", endArr, err)
	}
	if endObj, err := tokDec.Token(); err != nil || endObj != Delim('}') {
		t.Fatalf("endObj = (%v, %v)", endObj, err)
	}

	// DisallowUnknownFields check.
	strictDec := NewDecoder(strings.NewReader(`{"base_id":1,"unexpected":2}`))
	strictDec.DisallowUnknownFields()
	var dst embeddedBase
	if err := strictDec.Decode(&dst); err == nil {
		t.Fatalf("expected DisallowUnknownFields to reject unknown key")
	}
}

// Zero-allocation benchmark fixtures in static .bss memory.
type zeroAllocTelemetry struct {
	Seq     uint32     `json:"seq"`
	TempC   float64    `json:"temp_c"`
	Active  bool       `json:"active"`
	Sensor  string     `json:"sensor"`
	NodeID  hexID      `json:"node_id"`
	Quoted  int        `json:"quoted,string"`
	Samples []int32    `json:"samples"`
	MAC     []byte     `json:"mac"`
	Meta    RawMessage `json:"meta"`
}

type fixedRingBuffer struct {
	buf  [1024]byte
	rPos int
	wPos int
}

func (rb *fixedRingBuffer) reset() {
	rb.rPos = 0
	rb.wPos = 0
}

func (rb *fixedRingBuffer) Write(p []byte) (int, error) {
	if rb.wPos+len(p) > len(rb.buf) {
		rb.rPos = 0
		rb.wPos = 0
	}
	n := copy(rb.buf[rb.wPos:], p)
	rb.wPos += n
	return n, nil
}

func (rb *fixedRingBuffer) Read(p []byte) (int, error) {
	if rb.rPos >= rb.wPos {
		return 0, io.EOF
	}
	n := copy(p, rb.buf[rb.rPos:rb.wPos])
	rb.rPos += n
	return n, nil
}

var (
	jsonMemBefore runtime.MemStats
	jsonMemAfter  runtime.MemStats

	zaOutBuf      [512]byte
	zaStreamTxBuf [512]byte
	zaStreamRxBuf [512]byte
	zaSamplesBack [8]int32
	zaMACBack     [8]byte
	zaMetaBack    [32]byte

	zaSrc = zeroAllocTelemetry{
		Seq:     42,
		TempC:   24.75,
		Active:  true,
		Sensor:  "ambient-01",
		NodeID:  0x1A2B,
		Quoted:  99,
		Samples: []int32{10, 20, 30, 40},
		MAC:     []byte{0xDE, 0xAD, 0xBE, 0xEF},
		Meta:    RawMessage(`{"ok":1}`),
	}
	zaDst zeroAllocTelemetry

	zaRing      fixedRingBuffer
	zaStreamEnc StreamEncoder[*fixedRingBuffer]
	zaStreamDec StreamDecoder[*fixedRingBuffer]

	zaJSONString = `{"seq":42,"temp_c":24.75,"active":true,"sensor":"ambient-01","node_id":"0x1a2b","quoted":"99","samples":[10,20,30,40],"mac":"3q2+7w==","meta":{"ok":1}}`
	zaJSONBytes  = []byte(zaJSONString)
)

func TestZeroAllocHotPaths(t *testing.T) {
	Warmup[zeroAllocTelemetry]()

	// Pre-bind backing arrays on zaDst so slice/base64/RawMessage reuse capacity in place.
	zaDst.Samples = zaSamplesBack[:0]
	zaDst.MAC = zaMACBack[:0]
	zaDst.Meta = zaMetaBack[:0]

	zaRing.reset()
	zaStreamEnc.Init(&zaRing, zaStreamTxBuf[:])
	zaStreamDec.Init(&zaRing, zaStreamRxBuf[:])

	// Single warmup pass to ensure any one-time initialization is complete.
	if _, err := MarshalAppend(zaOutBuf[:0], &zaSrc); err != nil {
		t.Fatalf("warmup MarshalAppend: %v", err)
	}
	if err := UnmarshalStringPtr(zaJSONString, &zaDst); err != nil {
		t.Fatalf("warmup UnmarshalStringPtr: %v", err)
	}

	// 1. Valid == 0 allocations.
	runtime.ReadMemStats(&jsonMemBefore)
	for i := 0; i < 100; i++ {
		if !Valid(zaJSONBytes) {
			t.Fatalf("Valid returned false")
		}
	}
	runtime.ReadMemStats(&jsonMemAfter)
	if d := jsonMemAfter.TotalAlloc - jsonMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("Valid allocated %d bytes (%d allocs)", d, jsonMemAfter.Mallocs-jsonMemBefore.Mallocs)
	}

	// 2. MarshalAppend & AppendMarshal == 0 allocations.
	runtime.ReadMemStats(&jsonMemBefore)
	for i := 0; i < 100; i++ {
		zaSrc.Seq = uint32(i)
		out, err := MarshalAppend(zaOutBuf[:0], &zaSrc)
		if err != nil || len(out) == 0 {
			t.Fatalf("MarshalAppend failed: %v", err)
		}
		out2, err := AppendMarshal(zaOutBuf[:0], &zaSrc)
		if err != nil || len(out2) == 0 {
			t.Fatalf("AppendMarshal failed: %v", err)
		}
	}
	runtime.ReadMemStats(&jsonMemAfter)
	if d := jsonMemAfter.TotalAlloc - jsonMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("MarshalAppend/AppendMarshal allocated %d bytes (%d allocs)", d, jsonMemAfter.Mallocs-jsonMemBefore.Mallocs)
	}

	// 3. UnmarshalStringPtr (including string field!) and UnmarshalPtr == 0 allocations.
	noStrBytes := []byte(`{"seq":7,"temp_c":21.5,"active":true,"sensor":"","node_id":"0x1a2b","quoted":"99","samples":[1,2,3],"mac":"3q2+7w==","meta":{"ok":1}}` + "\n")
	runtime.ReadMemStats(&jsonMemBefore)
	for i := 0; i < 100; i++ {
		if err := UnmarshalStringPtr(zaJSONString, &zaDst); err != nil {
			t.Fatalf("UnmarshalStringPtr failed: %v", err)
		}
		if zaDst.Sensor != "ambient-01" || zaDst.NodeID != 0x1A2B || zaDst.Quoted != 99 || len(zaDst.Samples) != 4 {
			t.Fatalf("unexpected decoded struct: %+v", zaDst)
		}
		if err := UnmarshalPtr(noStrBytes, &zaDst); err != nil {
			t.Fatalf("UnmarshalPtr failed: %v", err)
		}
	}
	runtime.ReadMemStats(&jsonMemAfter)
	if d := jsonMemAfter.TotalAlloc - jsonMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("UnmarshalStringPtr/UnmarshalPtr allocated %d bytes (%d allocs)", d, jsonMemAfter.Mallocs-jsonMemBefore.Mallocs)
	}

	// 4. Concrete generic StreamEncoder + StreamDecoder + NextRawToken == 0 allocations.
	runtime.ReadMemStats(&jsonMemBefore)
	for i := 0; i < 50; i++ {
		zaRing.reset()
		if err := EncodePtr(&zaStreamEnc, &zaSrc); err != nil {
			t.Fatalf("EncodePtr failed: %v", err)
		}
		zaRing.reset()
		_, _ = zaRing.Write(noStrBytes)
		zaStreamDec.scanPos = 0
		zaStreamDec.dataLen = 0
		zaStreamDec.readErr = nil
		if err := DecodePtr(&zaStreamDec, &zaDst); err != nil {
			t.Fatalf("DecodePtr failed: %v", err)
		}

		// Also walk all tokens with NextRawToken in zero allocations.
		zaRing.reset()
		_, _ = zaRing.Write(noStrBytes)
		zaStreamDec.scanPos = 0
		zaStreamDec.dataLen = 0
		zaStreamDec.readErr = nil
		zaStreamDec.tokDepth = 0
		for {
			rt, err := zaStreamDec.NextRawToken()
			if err == io.EOF {
				break
			}
			if err != nil || rt.Kind == TokenInvalid {
				t.Fatalf("NextRawToken failed: %v", err)
			}
		}
	}
	runtime.ReadMemStats(&jsonMemAfter)
	if d := jsonMemAfter.TotalAlloc - jsonMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("StreamEncoder/StreamDecoder/NextRawToken allocated %d bytes (%d allocs)", d, jsonMemAfter.Mallocs-jsonMemBefore.Mallocs)
	}
}
