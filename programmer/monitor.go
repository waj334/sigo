package programmer

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"go.bug.st/serial"
)

// MonitorOptions configures Monitor.
type MonitorOptions struct {
	// Port selects the serial port: a device path (/dev/ttyACM0, COM3), a
	// USB serial number or a VID:PID. Empty selects the only USB serial
	// port.
	Port string
	Baud int
	// Reconnect keeps the monitor running when the port goes away, as it
	// does while a board is flashed or re-enumerates, and reopens it when it
	// comes back. A USB port is found again by its serial number, under
	// whatever name it comes back with.
	Reconnect bool
	// Wait waits for the port to appear instead of failing when it's
	// missing at the start.
	Wait bool
	// EOL replaces each "\n" read from In: "\r", "\r\n", or "" to send
	// it as it is.
	EOL string

	In     io.Reader // bytes to send; the monitor ends when it's exhausted
	Out    io.Writer // bytes received
	Status func(format string, args ...any)
}

// SerialPortNotFoundError is returned when no port matches the selector.
type SerialPortNotFoundError struct {
	Selector   string
	Candidates []string
}

func (e *SerialPortNotFoundError) Error() string {
	what := "a USB serial port"
	if e.Selector != "" {
		what = fmt.Sprintf("serial port %q", e.Selector)
	}
	if len(e.Candidates) == 0 {
		return fmt.Sprintf("no %s found", strings.TrimPrefix(what, "a "))
	}
	return fmt.Sprintf("%s not found; ports: %s", what, strings.Join(e.Candidates, ", "))
}

// monitorTarget is what Monitor looks for each time it (re)opens the port.
type monitorTarget struct {
	selector string
	serial   string // the USB serial number, once known
	// ordinal tells apart ports with the same serial number: the CDC ports
	// of one composite device (Teensy's stdio and debug ports). It's the
	// port's position among them, by name, which follows interface order.
	ordinal int
}

// resolve finds the port's current device path.
func (t *monitorTarget) resolve() (serialPortInfo, error) {
	ports := listSerialPorts()
	if p, ok := matchMonitorPort(ports, t.selector, t.serial, t.ordinal); ok {
		return p, nil
	}
	if len(ports) == 1 && t.selector == "" && t.serial == "" && ports[0].IsUSB {
		return ports[0], nil
	}
	if strings.ContainsAny(t.selector, `/\`) {
		// A device path that isn't enumerated, such as a pty.
		if _, err := os.Stat(t.selector); err == nil {
			return serialPortInfo{Name: t.selector}, nil
		}
	}
	names := make([]string, 0, len(ports))
	for _, p := range ports {
		names = append(names, p.Name)
	}
	return serialPortInfo{}, &SerialPortNotFoundError{Selector: t.selector, Candidates: names}
}

// matchMonitorPort finds the ordinal-th port (by name) with USB serial
// number serialNo, else the one selector names: by path, USB serial number
// or VID:PID. ports must be sorted by name.
func matchMonitorPort(ports []serialPortInfo, selector, serialNo string, ordinal int) (serialPortInfo, bool) {
	if same := portsWithSerial(ports, serialNo); len(same) > 0 {
		return same[min(ordinal, len(same)-1)], true
	}
	if selector == "" {
		return serialPortInfo{}, false
	}
	want := normalizeSerialPortPath(selector)
	vid, pid := splitVIDPID(selector)
	for _, p := range ports {
		switch {
		case normalizeSerialPortPath(p.Name) == want,
			p.SerialNumber != "" && strings.EqualFold(p.SerialNumber, selector),
			vid != "" && pid != "" && p.VID == vid && p.PID == pid:
			return p, true
		}
	}
	return serialPortInfo{}, false
}

func portsWithSerial(ports []serialPortInfo, serialNo string) []serialPortInfo {
	if serialNo == "" {
		return nil
	}
	var same []serialPortInfo
	for _, p := range ports {
		if strings.EqualFold(p.SerialNumber, serialNo) {
			same = append(same, p)
		}
	}
	return same
}

// remember records the USB identity of the port just opened, to find it
// again after it re-enumerates.
func (t *monitorTarget) remember(info serialPortInfo) {
	if info.SerialNumber == "" {
		return
	}
	t.serial = info.SerialNumber
	t.ordinal = 0
	for i, p := range portsWithSerial(listSerialPorts(), info.SerialNumber) {
		if normalizeSerialPortPath(p.Name) == normalizeSerialPortPath(info.Name) {
			t.ordinal = i
		}
	}
}

// Monitor connects In and Out to a serial port until ctx ends or In is
// exhausted.
func Monitor(ctx context.Context, opts MonitorOptions) error {
	if opts.Baud <= 0 {
		opts.Baud = 115200
	}
	if opts.Status == nil {
		opts.Status = func(string, ...any) {}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	// Input is queued for whichever port is open. A board that doesn't read
	// its input makes writes block, so they happen on their own goroutine
	// (see writeToPort), and input the queue can't take is dropped.
	input := make(chan []byte, 64)
	if opts.In != nil {
		go func() {
			defer cancel()
			buf := make([]byte, 1024)
			for {
				n, err := opts.In.Read(buf)
				if n > 0 {
					data := bytes.Clone(buf[:n])
					if opts.EOL != "" && opts.EOL != "\n" {
						data = bytes.ReplaceAll(data, []byte("\n"), []byte(opts.EOL))
					}
					select {
					case input <- data:
					default:
					}
				}
				if err != nil {
					return
				}
			}
		}()
	}

	target := &monitorTarget{selector: opts.Port}
	waiting := false
	first := true
	for ctx.Err() == nil {
		info, err := target.resolve()
		if err == nil {
			var p serial.Port
			p, err = serial.Open(normalizeSerialPortPath(info.Name), &serial.Mode{
				BaudRate: opts.Baud,
				DataBits: 8,
				Parity:   serial.NoParity,
				StopBits: serial.OneStopBit,
			})
			if err == nil {
				target.remember(info)
				_ = p.SetReadTimeout(100 * time.Millisecond)
				opts.Status("connected to %s at %d baud", info.Name, opts.Baud)
				waiting, first = false, false
				connected := make(chan struct{})
				go writeToPort(p, input, connected)
				err = copyFromPort(ctx, p, opts.Out)
				close(connected)
				// Discard output the board hasn't taken: closing a USB CDC
				// port otherwise waits up to 30 s for it to drain, and a
				// blocked write returns.
				_ = p.ResetOutputBuffer()
				_ = p.Close()
				if ctx.Err() != nil {
					return nil
				}
				opts.Status("disconnected from %s: %v", info.Name, err)
				if !opts.Reconnect {
					return err
				}
			}
		}
		if err != nil && first && !opts.Wait {
			return err
		}
		if err != nil && !waiting {
			opts.Status("waiting for the port: %v", err)
			waiting = true
		}
		select {
		case <-ctx.Done():
		case <-time.After(250 * time.Millisecond):
		}
	}
	return nil
}

// writeToPort writes input to p until connected is closed.
func writeToPort(p serial.Port, input <-chan []byte, connected <-chan struct{}) {
	for {
		select {
		case <-connected:
			return
		case data := <-input:
			if _, err := p.Write(data); err != nil {
				return
			}
		}
	}
}

// copyFromPort copies the port to out until reading fails or ctx ends.
func copyFromPort(ctx context.Context, p serial.Port, out io.Writer) error {
	buf := make([]byte, 4096)
	idle := 0
	for ctx.Err() == nil {
		n, err := p.Read(buf)
		if n > 0 {
			idle = 0
			if _, wErr := out.Write(buf[:n]); wErr != nil {
				return wErr
			}
			continue
		}
		if err != nil {
			return err
		}
		// A timeout. Some platforms report an unplugged port as endless
		// timeouts, so look at the modem lines now and then.
		if idle++; idle%10 == 0 {
			if _, sErr := p.GetModemStatusBits(); sErr != nil {
				return sErr
			}
		}
	}
	return nil
}
