//go:build linux

package programmer

import (
	"fmt"
	"io"
	"os"
	"time"

	"golang.org/x/sys/unix"
)

const (
	serialReadTimeoutMs  = 100
	serialWriteTimeoutMs = 2000
)

type linuxESPPort struct {
	fd      int
	usbJTAG bool
}

func espSerialSupported() bool { return true }

func linuxBaudConstant(baud int) (uint32, error) {
	switch baud {
	case 134:
		return unix.B134, nil
	case 1200:
		return unix.B1200, nil
	case 9600:
		return unix.B9600, nil
	case 57600:
		return unix.B57600, nil
	case 115200:
		return unix.B115200, nil
	case 230400:
		return unix.B230400, nil
	case 460800:
		return unix.B460800, nil
	case 921600:
		return unix.B921600, nil
	default:
		return 0, fmt.Errorf("unsupported baud rate %d", baud)
	}
}

func openESPPort(path string, baud int, usbJTAG bool) (espPort, error) {
	portName := normalizeSerialPortPath(path)
	var (
		fd  int
		err error
	)
	for attempt := range 5 {
		fd, err = unix.Open(portName, unix.O_RDWR|unix.O_NOCTTY|unix.O_CLOEXEC|unix.O_NONBLOCK, 0)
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

	p := &linuxESPPort{fd: fd, usbJTAG: usbJTAG}
	if err := p.configure(baud); err != nil {
		_ = unix.Close(fd)
		return nil, err
	}
	return p, nil
}

func (p *linuxESPPort) configure(baud int) error {
	speed, err := linuxBaudConstant(baud)
	if err != nil {
		return err
	}
	tio, err := unix.IoctlGetTermios(p.fd, unix.TCGETS)
	if err != nil {
		return err
	}
	tio.Iflag = 0
	tio.Oflag = 0
	tio.Lflag = 0
	tio.Cflag = unix.CS8 | unix.CREAD | unix.CLOCAL | speed
	tio.Ispeed = speed
	tio.Ospeed = speed
	tio.Cc[unix.VMIN] = 0
	tio.Cc[unix.VTIME] = 0
	return unix.IoctlSetTermios(p.fd, unix.TCSETS, tio)
}

func (p *linuxESPPort) Read(buf []byte) (int, error) {
	pfd := []unix.PollFd{{Fd: int32(p.fd), Events: unix.POLLIN}}
	for {
		nReady, err := unix.Poll(pfd, serialReadTimeoutMs)
		if err == unix.EINTR {
			continue
		}
		if err != nil {
			return 0, err
		}
		if nReady == 0 {
			return 0, nil
		}
		if pfd[0].Revents&(unix.POLLERR|unix.POLLNVAL) != 0 {
			return 0, io.EOF
		}
		n, rErr := unix.Read(p.fd, buf)
		if rErr == unix.EINTR {
			continue
		}
		if rErr == unix.EAGAIN || rErr == unix.EWOULDBLOCK {
			if pfd[0].Revents&unix.POLLHUP != 0 {
				return 0, io.EOF
			}
			return 0, nil
		}
		if n == 0 && rErr == nil {
			return 0, io.EOF
		}
		return n, rErr
	}
}

func (p *linuxESPPort) Write(buf []byte) (int, error) {
	pfd := []unix.PollFd{{Fd: int32(p.fd), Events: unix.POLLOUT}}
	for {
		nReady, err := unix.Poll(pfd, serialWriteTimeoutMs)
		if err == unix.EINTR {
			continue
		}
		if err != nil {
			return 0, err
		}
		if nReady == 0 {
			return 0, os.ErrDeadlineExceeded
		}
		if pfd[0].Revents&(unix.POLLERR|unix.POLLHUP|unix.POLLNVAL) != 0 {
			return 0, io.ErrClosedPipe
		}
		n, wErr := unix.Write(p.fd, buf)
		if wErr == unix.EINTR {
			continue
		}
		if wErr == unix.EAGAIN || wErr == unix.EWOULDBLOCK {
			return 0, os.ErrDeadlineExceeded
		}
		return n, wErr
	}
}

func (p *linuxESPPort) FlushInput() error {
	return unix.IoctlSetInt(p.fd, unix.TCFLSH, unix.TCIOFLUSH)
}

func (p *linuxESPPort) SetBaud(baud int) error {
	return p.configure(baud)
}

func (p *linuxESPPort) SetDTRRTS(dtr, rts bool) error {
	status, err := unix.IoctlGetInt(p.fd, unix.TIOCMGET)
	if err != nil {
		return err
	}
	if dtr {
		status |= unix.TIOCM_DTR
	} else {
		status &^= unix.TIOCM_DTR
	}
	if rts {
		status |= unix.TIOCM_RTS
	} else {
		status &^= unix.TIOCM_RTS
	}
	return unix.IoctlSetPointerInt(p.fd, unix.TIOCMSET, status)
}

func (p *linuxESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *linuxESPPort) Close() error {
	if p.fd < 0 {
		return nil
	}
	// Discard any undelivered TX bytes before closing so Linux cdc_acm does
	// not block for 30 seconds in tty_port_close_start (closing_wait) when a
	// non-reading target firmware has NAKed the USB Bulk OUT endpoint.
	_ = unix.IoctlSetInt(p.fd, unix.TCFLSH, unix.TCIOFLUSH)
	err := unix.Close(p.fd)
	p.fd = -1
	return err
}
