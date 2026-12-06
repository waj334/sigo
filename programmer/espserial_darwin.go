//go:build darwin

package programmer

import (
	"syscall"
	"unsafe"
)

const darwinIOSSIOSPEED = 0x80085402

type darwinESPPort struct {
	fd      int
	usbJTAG bool
}

func espSerialSupported() bool { return true }

func openESPPort(path string, baud int, usbJTAG bool) (espPort, error) {
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_NOCTTY|syscall.O_CLOEXEC|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, err
	}
	_ = syscall.SetNonblock(fd, false)

	p := &darwinESPPort{fd: fd, usbJTAG: usbJTAG}
	if err := p.configure(baud); err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	return p, nil
}

func (p *darwinESPPort) configure(baud int) error {
	var tio syscall.Termios
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), syscall.TIOCGETA, uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}
	tio.Iflag = 0
	tio.Oflag = 0
	tio.Lflag = 0
	tio.Cflag = syscall.CS8 | syscall.CREAD | syscall.CLOCAL
	tio.Ispeed = syscall.B115200
	tio.Ospeed = syscall.B115200
	tio.Cc[syscall.VMIN] = 0
	tio.Cc[syscall.VTIME] = 1
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), syscall.TIOCSETA, uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}
	spd := uintptr(baud)
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(p.fd), darwinIOSSIOSPEED, uintptr(unsafe.Pointer(&spd)), 0, 0, 0); errno != 0 && baud != 115200 {
		return errno
	}
	return nil
}

func (p *darwinESPPort) Read(buf []byte) (int, error) {
	n, err := syscall.Read(p.fd, buf)
	if err == syscall.EINTR || err == syscall.EAGAIN {
		return 0, nil
	}
	return n, err
}

func (p *darwinESPPort) Write(buf []byte) (int, error) {
	for {
		n, err := syscall.Write(p.fd, buf)
		if err == syscall.EINTR {
			continue
		}
		return n, err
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

func (p *darwinESPPort) IsUSBSerialJTAG() bool { return p.usbJTAG }

func (p *darwinESPPort) Close() error {
	if p.fd < 0 {
		return nil
	}
	err := syscall.Close(p.fd)
	p.fd = -1
	return err
}
