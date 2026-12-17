//go:build !linux && !darwin && !windows

package programmer

import (
	"runtime"
	"time"

	"go.bug.st/serial"
)

type genericESPPort struct {
	port    serial.Port
	usbJTAG bool
}

func espSerialSupported() bool {
	switch runtime.GOOS {
	case "freebsd", "openbsd":
		return true
	default:
		return false
	}
}

func openESPPort(path string, baud int, usbJTAG bool) (espPort, error) {
	portName := normalizeSerialPortPath(path)
	mode := &serial.Mode{
		BaudRate: baud,
		DataBits: 8,
		Parity:   serial.NoParity,
		StopBits: serial.OneStopBit,
		InitialStatusBits: &serial.ModemOutputBits{
			DTR: false,
			RTS: false,
		},
	}
	var (
		p   serial.Port
		err error
	)
	for attempt := range 5 {
		p, err = serial.Open(portName, mode)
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
	if err := p.SetReadTimeout(serialDefaultReadTimeout); err != nil {
		_ = p.Close()
		return nil, err
	}
	return &genericESPPort{port: p, usbJTAG: usbJTAG}, nil
}

func (p *genericESPPort) Read(buf []byte) (int, error) {
	return p.port.Read(buf)
}

func (p *genericESPPort) Write(buf []byte) (int, error) {
	return p.port.Write(buf)
}

func (p *genericESPPort) FlushInput() error {
	_ = p.port.ResetOutputBuffer()
	return p.port.ResetInputBuffer()
}

func (p *genericESPPort) SetBaud(baud int) error {
	if err := p.port.SetMode(&serial.Mode{
		BaudRate: baud,
		DataBits: 8,
		Parity:   serial.NoParity,
		StopBits: serial.OneStopBit,
	}); err != nil {
		return err
	}
	return p.port.SetReadTimeout(serialDefaultReadTimeout)
}

func (p *genericESPPort) SetDTRRTS(dtr, rts bool) error {
	if rts && !dtr {
		// Transition through (1, 1) rather than (0, 0) so USB-Serial/JTAG
		// does not clear its latched GPIO0 download-mode override.
		if err := p.port.SetRTS(true); err != nil {
			return err
		}
		return p.port.SetDTR(false)
	}
	if err := p.port.SetDTR(dtr); err != nil {
		return err
	}
	return p.port.SetRTS(rts)
}

func (p *genericESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *genericESPPort) Close() error {
	if p.port == nil {
		return nil
	}
	_ = p.port.ResetOutputBuffer()
	_ = p.port.ResetInputBuffer()
	err := p.port.Close()
	p.port = nil
	return err
}
