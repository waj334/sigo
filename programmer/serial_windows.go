//go:build windows

package programmer

import (
	"os/exec"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

var (
	modKernel32Serial          = syscall.NewLazyDLL("kernel32.dll")
	procGetCommState           = modKernel32Serial.NewProc("GetCommState")
	procSetCommState           = modKernel32Serial.NewProc("SetCommState")
	procEscapeCommFunction     = modKernel32Serial.NewProc("EscapeCommFunction")
)

// winDCB mirrors Win32 DCB (28 bytes).
type winDCB struct {
	DCBlength  uint32
	BaudRate   uint32
	Flags      uint32
	wReserved  uint16
	XonLim     uint16
	XoffLim    uint16
	ByteSize   byte
	Parity     byte
	StopBits   byte
	XonChar    byte
	XoffChar   byte
	ErrorChar  byte
	EofChar    byte
	EvtChar    byte
	wReserved1 uint16
}

func findNRFSerialDFUPort() string { return "" }

func listCandidateSerialPortsForTarget(_ *elfimg.TargetMetadata) []string {
	return listCandidateBossacPorts()
}

func listCandidateBossacPorts() []string {
	out, err := exec.Command("reg", "query", `HKLM\HARDWARE\DEVICEMAP\SERIALCOMM`).Output()
	if err != nil {
		return nil
	}
	var ports []string
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 3 && strings.HasPrefix(strings.ToUpper(fields[len(fields)-1]), "COM") {
			ports = append(ports, fields[len(fields)-1])
		}
	}
	return ports
}

func touchSerial1200bps(devPath string) error {
	return touchSerialBaud(devPath, 1200)
}

func touchSerialBaud(devPath string, baud int) error {
	port := strings.TrimSuffix(strings.TrimSpace(devPath), ":")
	winPath := port
	if !strings.HasPrefix(winPath, `\\.\`) {
		winPath = `\\.\` + winPath
	}
	pathPtr, err := syscall.UTF16PtrFromString(winPath)
	if err != nil {
		return err
	}
	h, err := syscall.CreateFile(
		pathPtr,
		syscall.GENERIC_READ|syscall.GENERIC_WRITE,
		0,
		nil,
		syscall.OPEN_EXISTING,
		0,
		0,
	)
	if err != nil {
		if baud == 1200 {
			cmd := exec.Command("mode", port+":", "BAUD=1200", "PARITY=n", "DATA=8", "DTR=off")
			runErr := cmd.Run()
			time.Sleep(60 * time.Millisecond)
			return runErr
		}
		return err
	}
	defer syscall.CloseHandle(h)

	var dcb winDCB
	dcb.DCBlength = uint32(unsafe.Sizeof(dcb))
	if r1, _, e1 := procGetCommState.Call(uintptr(h), uintptr(unsafe.Pointer(&dcb))); r1 == 0 {
		return e1
	}
	dcb.BaudRate = uint32(baud)
	// fBinary = 1 (bit 0); clear fDtrControl (bits 4..5) and fRtsControl (bits 12..13).
	dcb.Flags &^= (0x3 << 4) | (0x3 << 12)
	dcb.Flags |= 0x1
	dcb.ByteSize = 8
	dcb.Parity = 0
	dcb.StopBits = 0
	if r1, _, e1 := procSetCommState.Call(uintptr(h), uintptr(unsafe.Pointer(&dcb))); r1 == 0 {
		return e1
	}
	const clrDTR = 6
	_, _, _ = procEscapeCommFunction.Call(uintptr(h), clrDTR)
	time.Sleep(60 * time.Millisecond)
	return nil
}
