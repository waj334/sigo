package programmer

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func init() {
	registerDriver(&teensyDriver{})
}

// HalfKay is the bootloader of PJRC Teensy boards. On the Teensy 4.x it
// runs on a separate bootloader chip that owns the i.MX RT's debug port,
// and appears to the host as a USB HID device. A program is written in
// blocks, each one HID output report: a 64-byte header holding the block's
// 24-bit flash offset, then the block. A header with offset 0xFFFFFF
// reboots into the new program.
const (
	halfKayVID       = 0x16C0
	halfKayPID       = 0x0478
	halfKayUsagePage = 0xFF9C

	// pjrcVID is the vendor ID of a running Teensy program's USB device
	// (serial ports, HID). A 134-baud touch on one of its serial ports
	// asks the program to reboot into HalfKay.
	pjrcVID = 0x16C0

	halfKayHeaderSize = 64
	halfKayRebootAddr = 0xFFFFFF

	// halfKayFirstBlockTimeout covers the multi-sector QSPI flash erase
	// HalfKay performs across the first few blocks on Teensy 4.x (matching
	// teensy_loader_cli's 45 s window for block_count <= 4).
	halfKayFirstBlockTimeout = 45 * time.Second
	halfKayBlockTimeout      = 5 * time.Second
)

var errNoHalfKay = errors.New("no HalfKay bootloader (16c0:0478) attached")

// teensyModel describes one Teensy board's HalfKay flash layout.
type teensyModel struct {
	name      string
	flashBase uint64 // address of flash offset 0 in the program's ELF
	codeSize  int    // bytes HalfKay accepts; the rest is EEPROM emulation and the restore image
	blockSize int
}

// teensy41 is the Teensy 4.1: 8 MB of QSPI flash at 0x60000000, of which
// HalfKay programs the first 7936 KB.
var teensy41 = teensyModel{name: "Teensy 4.1", flashBase: 0x60000000, codeSize: 8126464, blockSize: 1024}

func teensyModelFor(meta *elfimg.TargetMetadata) (teensyModel, bool) {
	if meta == nil {
		return teensyModel{}, false
	}
	series := strings.ToLower(meta.Series)
	cpu := strings.ToLower(meta.CPU)
	if series == "imxrt1062" || strings.HasPrefix(cpu, "mimxrt1062") || strings.HasPrefix(cpu, "imxrt1062") {
		return teensy41, true
	}
	return teensyModel{}, false
}

type halfKayBlock struct {
	offset int
	data   []byte
}

// halfKayBlocks lays segments out in model's flash and returns the blocks
// to write, in order. Blocks that are entirely 0xFF are skipped (HalfKay
// erased them), except the first, whose write starts the erase.
func halfKayBlocks(model teensyModel, segments []elfimg.Segment) ([]halfKayBlock, error) {
	var segs []elfimg.Segment
	for _, s := range segments {
		if len(s.Data) > 0 {
			segs = append(segs, s)
		}
	}
	if len(segs) == 0 {
		return nil, errors.New("teensy: image has no loadable segments")
	}
	sort.Slice(segs, func(i, j int) bool { return segs[i].Addr < segs[j].Addr })

	end := 0
	for _, s := range segs {
		if s.Addr < model.flashBase {
			return nil, fmt.Errorf("teensy: segment at 0x%08x is below the %s flash at 0x%08x", s.Addr, model.name, model.flashBase)
		}
		off := int(s.Addr - model.flashBase)
		if off+len(s.Data) > model.codeSize {
			return nil, fmt.Errorf("teensy: segment at 0x%08x (%d bytes) runs past the %d bytes HalfKay programs", s.Addr, len(s.Data), model.codeSize)
		}
		if off+len(s.Data) > end {
			end = off + len(s.Data)
		}
	}

	image := bytes.Repeat([]byte{0xFF}, (end+model.blockSize-1)/model.blockSize*model.blockSize)
	for _, s := range segs {
		copy(image[s.Addr-model.flashBase:], s.Data)
	}

	var blocks []halfKayBlock
	blank := bytes.Repeat([]byte{0xFF}, model.blockSize)
	for off := 0; off < len(image); off += model.blockSize {
		data := image[off : off+model.blockSize]
		if off != 0 && bytes.Equal(data, blank) {
			continue
		}
		blocks = append(blocks, halfKayBlock{offset: off, data: data})
	}
	return blocks, nil
}

// halfKayReport builds the HID output report for one block (or, with data
// nil and offset halfKayRebootAddr, the reboot command).
func halfKayReport(model teensyModel, offset int, data []byte) []byte {
	r := make([]byte, halfKayHeaderSize+model.blockSize)
	r[0] = byte(offset)
	r[1] = byte(offset >> 8)
	r[2] = byte(offset >> 16)
	copy(r[halfKayHeaderSize:], data)
	return r
}

// halfKayDevice is an open HalfKay HID device.
type halfKayDevice interface {
	// WriteReport sends one output report, retrying until timeout while
	// the bootloader is busy.
	WriteReport(report []byte, timeout time.Duration) error
	Close() error
}

type teensyDriver struct{}

func (d *teensyDriver) Name() string { return "teensy" }

func (d *teensyDriver) Available(_ map[string]string) (string, bool) {
	if !halfKaySupported() {
		return "", false
	}
	return "builtin-halfkay", true
}

func (d *teensyDriver) Plan(req *Request) (*Plan, error) {
	model, ok := teensyModelFor(req.Target)
	if !ok {
		return nil, errors.New("teensy: the target is not a Teensy (i.MX RT1062)")
	}
	blocks, err := halfKayBlocks(model, req.Image.Segments)
	if err != nil {
		return nil, err
	}
	return &Plan{
		Driver:     d.Name(),
		TargetDesc: model.name,
		Steps: []CommandStep{{
			Binary: "builtin-halfkay",
			Args:   []string{fmt.Sprintf("--blocks=%d", len(blocks)), fmt.Sprintf("--block-size=%d", model.blockSize)},
		}},
	}, nil
}

func (d *teensyDriver) Execute(ctx context.Context, req *Request, _ *Plan) error {
	model, ok := teensyModelFor(req.Target)
	if !ok {
		return errors.New("teensy: the target is not a Teensy (i.MX RT1062)")
	}
	blocks, err := halfKayBlocks(model, req.Image.Segments)
	if err != nil {
		return err
	}
	out := req.Stdout

	var (
		dev halfKayDevice
	)
	forceSerialPort := ""
	preferredHKPath := ""
	if req.resolvedDevice != nil {
		switch req.resolvedDevice.Kind {
		case "halfkay":
			preferredHKPath = req.resolvedDevice.Port
		case "serial":
			forceSerialPort = req.resolvedDevice.Port
		}
	} else if p := strings.TrimSpace(req.Probe); p != "" {
		forceSerialPort = p
	}

	if forceSerialPort != "" {
		beforeHK := map[string]bool{}
		for _, hk := range listHalfKayHIDCandidates() {
			beforeHK[hk.Port] = true
		}
		if out != nil {
			fmt.Fprintf(out, "Rebooting %s into HalfKay (134-baud touch on %s)...\n", model.name, forceSerialPort)
		}
		touchErr := touchSerialBaud(forceSerialPort, 134)
		dev, err = waitHalfKayFiltered(ctx, 10*time.Second, beforeHK)
		if err != nil {
			return halfKayMissingError(forceSerialPort, touchErr, err)
		}
	} else {
		dev, err = openHalfKayFiltered(preferredHKPath, nil)
		if err != nil {
			if !errors.Is(err, errNoHalfKay) {
				return fmt.Errorf("teensy: %w", err)
			}
			// Not in HalfKay yet: ask a running SiGo or Teensyduino program
			// to reboot into it with a 134-baud touch.
			port := findTeensySerialPort()
			if port == "" {
				return errors.New("teensy: no HalfKay bootloader or Teensy serial port found; press the Teensy's program button")
			}
			if out != nil {
				fmt.Fprintf(out, "Rebooting %s into HalfKay (134-baud touch on %s)...\n", model.name, port)
			}
			touchErr := touchSerialBaud(port, 134)
			dev, err = waitHalfKay(ctx, 10*time.Second)
			if err != nil {
				return halfKayMissingError(port, touchErr, err)
			}
		}
	}
	defer dev.Close()

	if out != nil {
		fmt.Fprintf(out, "Programming %s: %d blocks of %d bytes...\n", model.name, len(blocks), model.blockSize)
	}
	for i, b := range blocks {
		if err := ctx.Err(); err != nil {
			return err
		}
		timeout := halfKayBlockTimeout
		if i <= 4 {
			timeout = halfKayFirstBlockTimeout
		}
		if err := dev.WriteReport(halfKayReport(model, b.offset, b.data), timeout); err != nil {
			return fmt.Errorf("teensy: writing block at offset 0x%06x: %w", b.offset, err)
		}
		// HalfKay ACKs each HID report once buffered in RAM and then programs
		// QSPI flash (performing the multi-sector erase right after block 0).
		// Pace subsequent blocks so Windows hidusb.sys does not immediately hit
		// EP0/OUT STALLs mid-erase/commit.
		if i == 0 {
			time.Sleep(100 * time.Millisecond)
		} else {
			time.Sleep(5 * time.Millisecond)
		}
	}
	// Allow HalfKay to finish committing the final flash block before
	// sending the reboot report; WriteReport also retries on STALL.
	time.Sleep(50 * time.Millisecond)
	if out != nil {
		fmt.Fprintln(out, "Rebooting into the new program...")
	}
	return dev.WriteReport(halfKayReport(model, halfKayRebootAddr, nil), halfKayBlockTimeout)
}

// waitHalfKay polls for the HalfKay device until timeout.
func waitHalfKay(ctx context.Context, timeout time.Duration) (halfKayDevice, error) {
	return waitHalfKayFiltered(ctx, timeout, nil)
}

func waitHalfKayFiltered(ctx context.Context, timeout time.Duration, excludePaths map[string]bool) (halfKayDevice, error) {
	deadline := time.Now().Add(timeout)
	for {
		dev, err := openHalfKayFiltered("", excludePaths)
		if err == nil {
			return dev, nil
		}
		if len(excludePaths) > 0 && time.Until(deadline) < timeout/2 {
			// If the rebooted board re-bound to the same OS HID path, allow it.
			if dev2, err2 := openHalfKayFiltered("", nil); err2 == nil {
				return dev2, nil
			}
		}
		if time.Now().After(deadline) {
			return nil, err
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// isHalfKayDisconnectErr reports whether a hidapi error indicates that HalfKay
// detached from the USB bus while rebooting into the newly programmed image
// (excluding transient USB STALL errors such as Windows "not functioning" or
// Linux "broken pipe").
func isHalfKayDisconnectErr(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "device is not connected") ||
		strings.Contains(msg, "device is disconnected") ||
		strings.Contains(msg, "not attached") ||
		strings.Contains(msg, "0xe00002d9") ||
		strings.Contains(msg, "offline") ||
		strings.Contains(msg, "0xe00002e1") ||
		strings.Contains(msg, "no such device")
}

// halfKayMissingError explains why HalfKay didn't appear after the reboot
// request on port. When the request itself failed, the port is usually held
// by a serial monitor, which has to let go of it first.
func halfKayMissingError(port string, touchErr, err error) error {
	if touchErr != nil {
		return fmt.Errorf("teensy: cannot request a reboot into HalfKay on %s (%v); close any serial monitor using it, or press the program button: %w", port, touchErr, err)
	}
	return fmt.Errorf("teensy: HalfKay did not appear after the reboot request; press the program button: %w", err)
}
