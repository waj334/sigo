package main

import (
	"fmt"
	"os"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/uart"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/reg/rcc"
)

type namedInt int
type namedInt8 int8
type namedInt16 int16
type namedInt32 int32
type namedInt64 int64
type namedUint uint
type namedUint8 uint8
type namedUint16 uint16
type namedUint32 uint32
type namedUint64 uint64
type namedUintptr uintptr
type appState uint32
type anotherState appState
type stateAlias = appState

type stringInteger int32

func (stringInteger) String() string { return "state-name" }

type errorInteger int64

func (errorInteger) Error() string { return "state-error" }

type goStringInteger uint32

func (goStringInteger) GoString() string { return "state-literal" }

// This test uses UART1 on the STM32H747 (GIGA R1), 115200 8N1.
// It supplies its own setup because it needs no timer or networking stack.
//
//sigo:export preinit _preinit
func preinit() {
	rcc.Rcc.Gcr.SetBootc2(false)
	hal.ConfigureClocks()
}

//sigo:export postinit _postinit
func postinit() { hal.SetDefaultFrequencies() }

func init() {
	if err := uart.UART1.Configure(uart.Config{
		Enable: true, TX: pin.PA9, RX: pin.PB7,
		Baud: 115_200, CharacterSize: 8, NumStopBits: 1,
		ReceiveEnabled: true, TransmitEnabled: true,
	}); err != nil {
		panic(err)
	}
	os.Stdout = uart.UART1
}

var failures int

func check(label, got, want string) {
	if got == want {
		fmt.Printf("PASS %s\n", label)
	} else {
		failures++
		fmt.Printf("FAIL %s: got %q, want %q\n", label, got, want)
	}
}

func main() {
	fmt.Println("BEGIN fmt_named_integers")

	// Each boxed operand must be read at its own width, with its signedness
	// intact. Include zero, sign extension and values wider than a pointer.
	decimal := []struct {
		label string
		value any
		want  string
	}{
		{"int", namedInt(-42), "-42"},
		{"int8", namedInt8(-128), "-128"},
		{"int16", namedInt16(-32768), "-32768"},
		{"int32", namedInt32(-2147483648), "-2147483648"},
		{"int64", namedInt64(-9223372036854775808), "-9223372036854775808"},
		{"uint", namedUint(42), "42"},
		{"uint8", namedUint8(255), "255"},
		{"uint16", namedUint16(65535), "65535"},
		{"uint32", namedUint32(4294967295), "4294967295"},
		{"uint64", namedUint64(18446744073709551615), "18446744073709551615"},
		{"uintptr", namedUintptr(42), "42"},
		{"enum", appState(6), "6"},
		{"zero", appState(0), "0"},
		{"defined-again", anotherState(6), "6"},
		{"alias", stateAlias(6), "6"},
		{"duration", time.Duration(-5000000000), "-5000000000"},
	}
	for _, tc := range decimal {
		check(tc.label+"/decimal", fmt.Sprintf("%d", tc.value), tc.want)
	}

	// Exercise every integer formatting path, including default formatting
	// used by Sprint/Println, and the existing width/precision/flag handling.
	cases := []struct {
		label  string
		format string
		value  any
		want   string
	}{
		{"hex", "%x", appState(0x2a), "2a"},
		{"hex-upper", "%X", namedInt16(0x2a), "2A"},
		{"hex-prefix", "%#x", namedUint64(0x123456789abcdef0), "0x123456789abcdef0"},
		{"octal", "%o", namedInt8(42), "52"},
		{"octal-prefix", "%#o", namedUint16(42), "052"},
		{"binary-signed", "%b", namedInt16(-42), "-101010"},
		{"binary-unsigned", "%b", appState(42), "101010"},
		{"binary-zero", "%b", namedUint64(0), "0"},
		{"binary-64", "%b", namedUint64(0x100000001), "100000000000000000000000000000001"},
		{"binary-width", "%8b", appState(42), "  101010"},
		{"character", "%c", namedInt8(65), "A"},
		{"character-unicode", "%c", namedInt32(0x03bb), "λ"},
		{"character-uintptr", "%c", namedUintptr(65), "A"},
		{"default-signed", "%v", namedInt64(-5000000000), "-5000000000"},
		{"default-unsigned", "%v", namedUint64(18446744073709551615), "18446744073709551615"},
		{"default-enum", "%v", appState(6), "6"},
		{"zero-padding", "%08d", appState(42), "00000042"},
		{"left-padding", "%-6d", appState(42), "42    "},
		{"sign-flag", "%+d", namedInt16(42), "+42"},
		{"precision", "%.6d", namedInt32(-42), "-000042"},
		{"string-method", "%v", stringInteger(6), "state-name"},
		{"error-method", "%v", errorInteger(6), "state-error"},
		{"go-string-method", "%#v", goStringInteger(6), "state-literal"},
		{"string-method-decimal", "%d", stringInteger(6), "6"},
		{"error-method-decimal", "%d", errorInteger(6), "6"},
		{"go-string-method-decimal", "%d", goStringInteger(6), "6"},
		{"nil", "%d", nil, "<nil>"},
		{"non-integer", "%d", struct{}{}, "%!d(BADTYPE)"},
		{"pointer", "%d", (*appState)(nil), "%!d(BADTYPE)"},
	}
	for _, tc := range cases {
		check(tc.label, fmt.Sprintf(tc.format, tc.value), tc.want)
	}
	check("sprint", fmt.Sprint(appState(6)), "6")
	check("sprintln", fmt.Sprintln(appState(6), namedInt8(-1)), "6 -1\n")
	check("sprint-stringer", fmt.Sprint(stringInteger(6)), "state-name")
	check("application-log", fmt.Sprintf("State %d failed: %s", appState(6), "test"), "State 6 failed: test")

	fmt.Printf("DONE failures=%d\n", failures)
	select {}
}
