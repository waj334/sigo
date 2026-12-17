//go:build darwin

package programmer

import (
	"io"
	"os"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	darwinIOSSIOSPEED    = 0x80085402
	serialReadTimeoutMs  = 100
	serialWriteTimeoutMs = 2000
)

type darwinESPPort struct {
	fd      int
	usbJTAG bool
}

func espSerialSupported() bool { return true }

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

	p := &darwinESPPort{fd: fd, usbJTAG: usbJTAG}
	if err := p.configure(baud); err != nil {
		_ = unix.Close(fd)
		return nil, err
	}
	return p, nil
}

func (p *darwinESPPort) configure(baud int) error {
	tio, err := unix.IoctlGetTermios(p.fd, unix.TIOCGETA)
	if err != nil {
		return err
	}
	tio.Iflag = 0
	tio.Oflag = 0
	tio.Lflag = 0
	tio.Cflag = unix.CS8 | unix.CREAD | unix.CLOCAL
	tio.Ispeed = unix.B115200
	tio.Ospeed = unix.B115200
	tio.Cc[unix.VMIN] = 0
	tio.Cc[unix.VTIME] = 0
	if err := unix.IoctlSetTermios(p.fd, unix.TIOCSETA, tio); err != nil {
		return err
	}
	spd := uintptr(baud)
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), darwinIOSSIOSPEED, uintptr(unsafe.Pointer(&spd)), 0, 0, 0); errno != 0 && baud != 115200 {
		return errno
	}
	return nil
}

func (p *darwinESPPort) Read(buf []byte) (int, error) {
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

func (p *darwinESPPort) Write(buf []byte) (int, error) {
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

func (p *darwinESPPort) FlushInput() error {
	var what int32
	_, _, _ = syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), syscall.TIOCFLUSH, uintptr(unsafe.Pointer(&what)), 0, 0, 0)
	return nil
}

func (p *darwinESPPort) SetBaud(baud int) error {
	return p.configure(baud)
}

func (p *darwinESPPort) SetDTRRTS(dtr, rts bool) error {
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

func (p *darwinESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *darwinESPPort) Close() error {
	if p.fd < 0 {
		return nil
	}
	_ = p.FlushInput()
	err := unix.Close(p.fd)
	p.fd = -1
	return err
}
