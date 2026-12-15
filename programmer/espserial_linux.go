//go:build linux

package programmer

import (
	"fmt"
	"syscall"
	"unsafe"
)

const (
	linuxTCGETS    = 0x5401
	linuxTCSETS    = 0x5402
	linuxTCFLSH    = 0x540B
	linuxTCIOFLUSH = 2
)

type linuxESPPort struct {
	fd      int
	usbJTAG bool
}

func espSerialSupported() bool { return true }

func linuxBaudConstant(baud int) (uint32, error) {
	switch baud {
	case 134:
		return syscall.B134, nil
	case 1200:
		return syscall.B1200, nil
	case 9600:
		return syscall.B9600, nil
	case 57600:
		return syscall.B57600, nil
	case 115200:
		return syscall.B115200, nil
	case 230400:
		return syscall.B230400, nil
	case 460800:
		return syscall.B460800, nil
	case 921600:
		return syscall.B921600, nil
	default:
		return 0, fmt.Errorf("unsupported baud rate %d", baud)
	}
}

func openESPPort(path string, baud int, usbJTAG bool) (espPort, error) {
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_NOCTTY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	// Clear O_NONBLOCK if set so VMIN=0/VTIME=1 handles 100 ms read polling cleanly.
	_ = syscall.SetNonblock(fd, false)

	p := &linuxESPPort{fd: fd, usbJTAG: usbJTAG}
	if err := p.configure(baud); err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	return p, nil
}

func (p *linuxESPPort) configure(baud int) error {
	speed, err := linuxBaudConstant(baud)
	if err != nil {
		return err
	}
	var tio syscall.Termios
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), linuxTCGETS, uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}
	// Raw 8N1 mode, no flow control, 100 ms read timeout (VMIN=0, VTIME=1).
	tio.Iflag = 0
	tio.Oflag = 0
	tio.Lflag = 0
	tio.Cflag = syscall.CS8 | syscall.CREAD | syscall.CLOCAL | speed
	tio.Ispeed = speed
	tio.Ospeed = speed
	tio.Cc[syscall.VMIN] = 0
	tio.Cc[syscall.VTIME] = 1
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), linuxTCSETS, uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}
	return nil
}

func (p *linuxESPPort) Read(buf []byte) (int, error) {
	n, err := syscall.Read(p.fd, buf)
	if err == syscall.EINTR || err == syscall.EAGAIN {
		return 0, nil
	}
	return n, err
}

func (p *linuxESPPort) Write(buf []byte) (int, error) {
	for {
		n, err := syscall.Write(p.fd, buf)
		if err == syscall.EINTR {
			continue
		}
		return n, err
	}
}

func (p *linuxESPPort) FlushInput() error {
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), linuxTCFLSH, linuxTCIOFLUSH, 0, 0, 0); errno != 0 {
		return errno
	}
	return nil
}

func (p *linuxESPPort) SetBaud(baud int) error {
	return p.configure(baud)
}

func (p *linuxESPPort) SetDTRRTS(dtr, rts bool) error {
	var status int32
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), syscall.TIOCMGET, uintptr(unsafe.Pointer(&status)), 0, 0, 0); errno != 0 {
		return errno
	}
	if dtr {
		status |= syscall.TIOCM_DTR
	} else {
		status &^= syscall.TIOCM_DTR
	}
	if rts {
		status |= syscall.TIOCM_RTS
	} else {
		status &^= syscall.TIOCM_RTS
	}
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), syscall.TIOCMSET, uintptr(unsafe.Pointer(&status)), 0, 0, 0); errno != 0 {
		return errno
	}
	return nil
}

func (p *linuxESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *linuxESPPort) Close() error {
	if p.fd < 0 {
		return nil
	}
	err := syscall.Close(p.fd)
	p.fd = -1
	return err
}
