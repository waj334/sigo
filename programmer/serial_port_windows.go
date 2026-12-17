//go:build windows

package programmer

import (
	"os"
	"strings"
	"sync"
	"time"

	"golang.org/x/sys/windows"
)

const (
	winSerialReadTimeoutMs  = 100
	winSerialWriteTimeoutMs = 2000

	winDCBBinary                uint32 = 0x00000001
	winDCBOutXCTSFlow           uint32 = 0x00000004
	winDCBOutXDSRFlow           uint32 = 0x00000008
	winDCBDTRControlDisableMask uint32 = ^uint32(0x00000030)
	winDCBDSRSensitivity        uint32 = 0x00000040
	winDCBTXContinueOnXOFF      uint32 = 0x00000080
	winDCBOutX                  uint32 = 0x00000100
	winDCBInX                   uint32 = 0x00000200
	winDCBErrorChar             uint32 = 0x00000400
	winDCBNull                  uint32 = 0x00000800
	winDCBRTSControlDisableMask uint32 = ^uint32(0x00003000)
	winDCBAbortOnError          uint32 = 0x00004000
)

type windowsESPPort struct {
	mu      sync.Mutex
	handle  windows.Handle
	usbJTAG bool
	dtr     bool
	rts     bool
}

func espSerialSupported() bool { return true }

func openESPPort(path string, baud int, usbJTAG bool) (espPort, error) {
	portName := normalizeSerialPortPath(path)
	if !strings.HasPrefix(portName, `\\.\`) {
		portName = `\\.\` + portName
	}
	utf16Path, err := windows.UTF16PtrFromString(portName)
	if err != nil {
		return nil, err
	}

	var handle windows.Handle
	for attempt := range 5 {
		handle, err = windows.CreateFile(
			utf16Path,
			windows.GENERIC_READ|windows.GENERIC_WRITE,
			0,
			nil,
			windows.OPEN_EXISTING,
			windows.FILE_FLAG_OVERLAPPED,
			0,
		)
		if err == nil {
			break
		}
		if attempt < 4 {
			time.Sleep(150 * time.Millisecond)
		}
	}
	if err != nil {
		return nil, err
	}

	p := &windowsESPPort{
		handle:  handle,
		usbJTAG: usbJTAG,
	}
	if err := p.configure(baud); err != nil {
		_ = windows.CloseHandle(handle)
		return nil, err
	}
	return p, nil
}

func (p *windowsESPPort) configure(baud int) error {
	var dcb windows.DCB
	if err := windows.GetCommState(p.handle, &dcb); err != nil {
		return err
	}
	dcb.BaudRate = uint32(baud)
	dcb.ByteSize = 8
	dcb.Parity = windows.NOPARITY
	dcb.StopBits = windows.ONESTOPBIT

	dcb.Flags |= winDCBBinary | winDCBTXContinueOnXOFF
	dcb.Flags &= winDCBDTRControlDisableMask
	dcb.Flags &= winDCBRTSControlDisableMask
	if p.dtr {
		dcb.Flags |= windows.DTR_CONTROL_ENABLE
	}
	if p.rts {
		dcb.Flags |= windows.RTS_CONTROL_ENABLE
	}
	dcb.Flags &^= winDCBOutXCTSFlow | winDCBOutXDSRFlow | winDCBDSRSensitivity |
		winDCBInX | winDCBOutX | winDCBErrorChar | winDCBNull | winDCBAbortOnError

	if err := windows.SetCommState(p.handle, &dcb); err != nil {
		return err
	}

	timeouts := &windows.CommTimeouts{
		ReadIntervalTimeout:         0xFFFFFFFF,
		ReadTotalTimeoutMultiplier:  0xFFFFFFFF,
		ReadTotalTimeoutConstant:    winSerialReadTimeoutMs,
		WriteTotalTimeoutMultiplier: 0,
		WriteTotalTimeoutConstant:   winSerialWriteTimeoutMs,
	}
	return windows.SetCommTimeouts(p.handle, timeouts)
}

func newWinOverlapped() (*windows.Overlapped, error) {
	ev, err := windows.CreateEvent(nil, 1, 0, nil)
	if err != nil {
		return nil, err
	}
	return &windows.Overlapped{HEvent: ev}, nil
}

func (p *windowsESPPort) Read(buf []byte) (int, error) {
	ov, err := newWinOverlapped()
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(ov.HEvent)

	var n uint32
	err = windows.ReadFile(p.handle, buf, &n, ov)
	if err == windows.ERROR_IO_PENDING {
		waitRes, waitErr := windows.WaitForSingleObject(ov.HEvent, winSerialReadTimeoutMs+150)
		if waitRes == uint32(windows.WAIT_TIMEOUT) {
			_ = windows.CancelIoEx(p.handle, ov)
			_ = windows.GetOverlappedResult(p.handle, ov, &n, true)
			return int(n), nil
		}
		if waitErr != nil {
			_ = windows.CancelIoEx(p.handle, ov)
			return 0, waitErr
		}
		err = windows.GetOverlappedResult(p.handle, ov, &n, false)
	}
	if err == windows.ERROR_OPERATION_ABORTED && n == 0 {
		return 0, nil
	}
	if err != nil {
		return int(n), err
	}
	return int(n), nil
}

func (p *windowsESPPort) Write(buf []byte) (int, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	ov, err := newWinOverlapped()
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(ov.HEvent)

	var n uint32
	err = windows.WriteFile(p.handle, buf, &n, ov)
	if err == windows.ERROR_IO_PENDING {
		// Enforce a strict kernel-level wait timeout so a non-reading target
		// NAKing USB Bulk OUT transfers on usbser.sys never hangs Write forever.
		waitRes, waitErr := windows.WaitForSingleObject(ov.HEvent, winSerialWriteTimeoutMs)
		if waitRes == uint32(windows.WAIT_TIMEOUT) {
			_ = windows.CancelIoEx(p.handle, ov)
			_ = windows.GetOverlappedResult(p.handle, ov, &n, true)
			if n > 0 {
				return int(n), nil
			}
			return 0, os.ErrDeadlineExceeded
		}
		if waitErr != nil {
			_ = windows.CancelIoEx(p.handle, ov)
			return 0, waitErr
		}
		err = windows.GetOverlappedResult(p.handle, ov, &n, false)
	}
	if err != nil {
		return int(n), err
	}
	if n == 0 {
		return 0, os.ErrDeadlineExceeded
	}
	return int(n), nil
}

func (p *windowsESPPort) FlushInput() error {
	return windows.PurgeComm(
		p.handle,
		windows.PURGE_RXCLEAR|windows.PURGE_RXABORT|windows.PURGE_TXCLEAR|windows.PURGE_TXABORT,
	)
}

func (p *windowsESPPort) SetBaud(baud int) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.configure(baud)
}

func (p *windowsESPPort) escapeDTR(dtr bool) error {
	if dtr {
		return windows.EscapeCommFunction(p.handle, windows.SETDTR)
	}
	return windows.EscapeCommFunction(p.handle, windows.CLRDTR)
}

func (p *windowsESPPort) escapeRTS(rts bool) error {
	if rts {
		return windows.EscapeCommFunction(p.handle, windows.SETRTS)
	}
	return windows.EscapeCommFunction(p.handle, windows.CLRRTS)
}

// SetDTRRTS drives DTR and RTS via Win32 EscapeCommFunction (required for
// Windows usbser.sys to emit USB CDC SET_CONTROL_LINE_STATE control packets).
//
// Two hardware/driver subtleties are handled here (matching Espressif esptool):
//  1. Windows usbser.sys caches SETRTS/CLRRTS changes without transmitting a
//     USB SET_CONTROL_LINE_STATE packet until SETDTR/CLRDTR is called, so DTR
//     is always re-asserted after RTS changes.
//  2. When transitioning from (DTR=1, RTS=0) to (DTR=0, RTS=1) on ESP32
//     USB-Serial/JTAG, RTS=1 is asserted before DTR=0 so any intermediate
//     packet passes through (1, 1) rather than (0, 0), which would clear the
//     latched GPIO0 download-mode flag.
func (p *windowsESPPort) SetDTRRTS(dtr, rts bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.dtr = dtr
	p.rts = rts

	if dtr && !rts {
		// Classic UART bridge auto-reset (0,1)->(1,0) and USB-Serial/JTAG IO0 latch:
		// assert DTR=1 first so EN's RC network begins charging while RTS clears,
		// then re-assert DTR=1 so usbser.sys flushes the updated RTS=0 state.
		if err := p.escapeDTR(true); err != nil {
			return err
		}
		if err := p.escapeRTS(false); err != nil {
			return err
		}
		return p.escapeDTR(true)
	}

	// For (0,1), (0,0), and (1,1): update RTS first, then DTR.
	// On (1,0)->(0,1) this transitions via (1,1) instead of (0,0), and on
	// usbser.sys the trailing escapeDTR transmits SET_CONTROL_LINE_STATE with
	// both the new RTS and DTR bits.
	if err := p.escapeRTS(rts); err != nil {
		return err
	}
	return p.escapeDTR(dtr)
}

func (p *windowsESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *windowsESPPort) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.handle == 0 || p.handle == windows.InvalidHandle {
		return nil
	}
	_ = windows.CancelIoEx(p.handle, nil)
	_ = windows.PurgeComm(
		p.handle,
		windows.PURGE_RXCLEAR|windows.PURGE_RXABORT|windows.PURGE_TXCLEAR|windows.PURGE_TXABORT,
	)
	err := windows.CloseHandle(p.handle)
	p.handle = 0
	return err
}
