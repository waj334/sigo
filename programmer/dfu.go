package programmer

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// USB DFU 1.1 class specification constants (USB Device Firmware Upgrade Spec Rev 1.1)
// and STMicroelectronics DfuSe 1.1a extensions (UM0424 / AN3156).
const (
	usbClassAppSpecific = 0xFE
	usbSubClassDFU      = 0x01
	usbProtocolRuntime  = 0x01
	usbProtocolDFUMode  = 0x02

	usbDescTypeConfig    = 0x02
	usbDescTypeString    = 0x03
	usbDescTypeInterface = 0x04
	usbDescTypeDFUFunc   = 0x21

	usbReqDirOut       = 0x00
	usbReqDirIn        = 0x80
	usbReqTypeStandard = 0x00
	usbReqTypeClass    = 0x20
	usbReqRecipDevice  = 0x00
	usbReqRecipIface   = 0x01

	dfuReqOut = usbReqDirOut | usbReqTypeClass | usbReqRecipIface // 0x21
	dfuReqIn  = usbReqDirIn | usbReqTypeClass | usbReqRecipIface  // 0xA1

	dfuCmdDetach    = 0x00
	dfuCmdDnload    = 0x01
	dfuCmdUpload    = 0x02
	dfuCmdGetStatus = 0x03
	dfuCmdClrStatus = 0x04
	dfuCmdGetState  = 0x05
	dfuCmdAbort     = 0x06

	dfuAttrCanDnload             = 1 << 0
	dfuAttrCanUpload             = 1 << 1
	dfuAttrManifestationTolerant = 1 << 2
	dfuAttrWillDetach            = 1 << 3

	dfuVersionDfuSe = 0x011A

	dfuStateAppIdle           = 0
	dfuStateAppDetach         = 1
	dfuStateIdle              = 2
	dfuStateDnloadSync        = 3
	dfuStateDnBusy            = 4
	dfuStateDnloadIdle        = 5
	dfuStateManifestSync      = 6
	dfuStateManifest          = 7
	dfuStateManifestWaitReset = 8
	dfuStateUploadIdle        = 9
	dfuStateError             = 10

	dfuStatusOK = 0x00

	dfuseCmdSetAddress = 0x21
	dfuseCmdErase      = 0x41

	dfuDefaultTransferSize = 1024
	dfuMaxTransferSize     = 4096

	dfusePermReadable = 1 << 0
	dfusePermErasable = 1 << 1
	dfusePermWritable = 1 << 2
)

type dfuFunctionalDescriptor struct {
	Attributes    uint8
	DetachTimeout uint16
	TransferSize  uint16
	DFUVersion    uint16
	Valid         bool
}

type dfuAltInterfaceInfo struct {
	InterfaceNumber  uint8
	AlternateSetting uint8
	Protocol         uint8 // 0x02 = DFU mode, 0x01 = Runtime mode
	StringIndex      uint8
	Name             string
	FuncDesc         dfuFunctionalDescriptor
	Layout           *dfuseMemoryLayout
}

func (a dfuAltInterfaceInfo) IsDfuSe() bool {
	return a.FuncDesc.DFUVersion == dfuVersionDfuSe || (a.Layout != nil && len(a.Layout.Sectors) > 0)
}

func (a dfuAltInterfaceInfo) EffectiveTransferSize() int {
	sz := int(a.FuncDesc.TransferSize)
	if sz <= 0 {
		return dfuDefaultTransferSize
	}
	if sz > dfuMaxTransferSize {
		return dfuMaxTransferSize
	}
	return sz
}

type dfuDeviceInfo struct {
	VID           uint16
	PID           uint16
	BCDDevice     uint16
	Serial        string
	Product       string
	Manufacturer  string
	Path          string
	AltSettings   []dfuAltInterfaceInfo
	DriverMissing bool
	DriverNote    string
}

func (d dfuDeviceInfo) VIDHex() string { return fmt.Sprintf("%04x", d.VID) }
func (d dfuDeviceInfo) PIDHex() string { return fmt.Sprintf("%04x", d.PID) }
func (d dfuDeviceInfo) VIDPID() string { return fmt.Sprintf("%04x:%04x", d.VID, d.PID) }

func (d dfuDeviceInfo) HasDFUMode() bool {
	if d.DriverMissing {
		return true
	}
	for _, a := range d.AltSettings {
		if a.Protocol == usbProtocolDFUMode {
			return true
		}
	}
	return false
}

func (d dfuDeviceInfo) HasRuntimeDFU() bool {
	for _, a := range d.AltSettings {
		if a.Protocol == usbProtocolRuntime {
			return true
		}
	}
	return false
}

type dfuUSBHandle interface {
	Info() dfuDeviceInfo
	ClaimAndSetAlt(interfaceNum, altSetting uint8) error
	ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error
	ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error)
	ResetUSB() error
	Close() error
}

// Indirection hooks for unit testing native DFU discovery and execution.
var (
	enumerateDFUDevicesFn = enumeratePlatformDFUDevices
	openDFUDeviceFn       = openPlatformDFUDevice
)

type dfuseSector struct {
	Start uint64
	Size  uint64
	Perms uint8
}

func (s dfuseSector) End() uint64    { return s.Start + s.Size }
func (s dfuseSector) Readable() bool { return s.Perms&dfusePermReadable != 0 }
func (s dfuseSector) Erasable() bool { return s.Perms&dfusePermErasable != 0 }
func (s dfuseSector) Writable() bool { return s.Perms&dfusePermWritable != 0 }

type dfuseMemoryLayout struct {
	Name    string
	Sectors []dfuseSector
}

func (l *dfuseMemoryLayout) ContainsRange(addr, length uint64) bool {
	if l == nil || len(l.Sectors) == 0 {
		return false
	}
	if length == 0 {
		length = 1
	}
	end := addr + length
	cur := addr
	for cur < end {
		matched := false
		for _, s := range l.Sectors {
			if cur >= s.Start && cur < s.End() {
				cur = s.End()
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

func (l *dfuseMemoryLayout) OverlappingSectors(addr, length uint64) ([]dfuseSector, error) {
	if l == nil || len(l.Sectors) == 0 {
		return nil, errors.New("empty DfuSe sector map")
	}
	if length == 0 {
		return nil, nil
	}
	end := addr + length
	var out []dfuseSector
	for _, s := range l.Sectors {
		if s.End() <= addr || s.Start >= end {
			continue
		}
		if !s.Writable() {
			return nil, fmt.Errorf(
				"target address range 0x%08x..0x%08x overlaps write-protected DfuSe sector 0x%08x..0x%08x in %q",
				addr, end, s.Start, s.End(), l.Name,
			)
		}
		out = append(out, s)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("address 0x%08x..0x%08x is outside DfuSe region %q", addr, end, l.Name)
	}
	return out, nil
}

// parseDfuSeMemoryLayout parses an ST DfuSe alternate-setting interface string
// such as "@Internal Flash   /0x08000000/04*016Kg,01*064Kg,07*128Kg" or
// "@Option Bytes   /0x5200201C/01*128 e".
func parseDfuSeMemoryLayout(desc string) (*dfuseMemoryLayout, bool) {
	s := strings.TrimSpace(desc)
	if !strings.HasPrefix(s, "@") {
		return nil, false
	}
	parts := strings.Split(s[1:], "/")
	if len(parts) < 3 {
		return nil, false
	}

	layout := &dfuseMemoryLayout{
		Name: strings.TrimSpace(parts[0]),
	}

	i := 1
	for i+1 < len(parts) {
		addrStr := strings.TrimSpace(parts[i])
		groupsStr := strings.TrimSpace(parts[i+1])
		i += 2

		baseAddr, err := strconv.ParseUint(addrStr, 0, 64)
		if err != nil {
			return nil, false
		}

		curAddr := baseAddr
		for _, grp := range strings.Split(groupsStr, ",") {
			grp = strings.TrimSpace(grp)
			if grp == "" {
				continue
			}
			countStr, rest, ok := strings.Cut(grp, "*")
			if !ok {
				return nil, false
			}
			count, err := strconv.ParseUint(strings.TrimSpace(countStr), 10, 32)
			if err != nil || count == 0 {
				return nil, false
			}
			rest = strings.TrimLeft(rest, " \t")
			digitsEnd := 0
			for digitsEnd < len(rest) && rest[digitsEnd] >= '0' && rest[digitsEnd] <= '9' {
				digitsEnd++
			}
			if digitsEnd == 0 {
				return nil, false
			}
			unitSize, err := strconv.ParseUint(rest[:digitsEnd], 10, 64)
			if err != nil || unitSize == 0 {
				return nil, false
			}
			suffix := rest[digitsEnd:]
			mult := uint64(1)
			perms := uint8(dfusePermReadable | dfusePermErasable | dfusePermWritable)

			if len(suffix) >= 1 {
				switch suffix[0] {
				case 'K', 'k':
					mult = 1024
					suffix = suffix[1:]
				case 'M', 'm':
					mult = 1024 * 1024
					suffix = suffix[1:]
				case 'B', 'b', ' ':
					if len(suffix) > 1 {
						mult = 1
						suffix = suffix[1:]
					}
				}
			}
			suffix = strings.TrimSpace(suffix)
			if len(suffix) >= 1 {
				ch := suffix[0]
				switch {
				case ch >= 'a' && ch <= 'g':
					perms = uint8(ch-'a'+1) & 0x07
				case ch >= 'A' && ch <= 'G':
					perms = uint8(ch-'A'+1) & 0x07
				}
			}

			secSize := unitSize * mult
			for range count {
				layout.Sectors = append(layout.Sectors, dfuseSector{
					Start: curAddr,
					Size:  secSize,
					Perms: perms,
				})
				curAddr += secSize
			}
		}
	}

	if len(layout.Sectors) == 0 {
		return nil, false
	}
	return layout, true
}

// parseUSBConfigDFUInterfaces parses raw USB Configuration Descriptor bytes
// (either a single configuration descriptor or concatenated descriptors from
// Linux sysfs /sys/bus/usb/devices/*/descriptors) and extracts all DFU
// interface alternate settings together with their DFU Functional Descriptors.
func parseUSBConfigDFUInterfaces(raw []byte) []dfuAltInterfaceInfo {
	var out []dfuAltInterfaceInfo
	lastDFUIface := -1
	inConfig := false

	for off := 0; off+2 <= len(raw); {
		bLen := int(raw[off])
		bType := raw[off+1]
		if bLen < 2 || off+bLen > len(raw) {
			break
		}
		desc := raw[off : off+bLen]
		off += bLen

		switch bType {
		case usbDescTypeConfig:
			if inConfig && len(out) > 0 {
				// Stop after the first configuration containing DFU interfaces.
				return propagateSharedDFUFuncDesc(out)
			}
			inConfig = true

		case usbDescTypeInterface:
			if bLen < 9 {
				continue
			}
			ifaceNum := desc[2]
			altSet := desc[3]
			cls := desc[5]
			subCls := desc[6]
			proto := desc[7]
			iIface := desc[8]
			if cls == usbClassAppSpecific && subCls == usbSubClassDFU &&
				(proto == usbProtocolDFUMode || proto == usbProtocolRuntime) {
				out = append(out, dfuAltInterfaceInfo{
					InterfaceNumber:  ifaceNum,
					AlternateSetting: altSet,
					Protocol:         proto,
					StringIndex:      iIface,
				})
				lastDFUIface = len(out) - 1
			} else {
				lastDFUIface = -1
			}

		case usbDescTypeDFUFunc:
			if lastDFUIface >= 0 && bLen >= 7 {
				fd := dfuFunctionalDescriptor{
					Attributes:    desc[2],
					DetachTimeout: binary.LittleEndian.Uint16(desc[3:5]),
					TransferSize:  binary.LittleEndian.Uint16(desc[5:7]),
					DFUVersion:    0x0100,
					Valid:         true,
				}
				if bLen >= 9 {
					fd.DFUVersion = binary.LittleEndian.Uint16(desc[7:9])
				}
				out[lastDFUIface].FuncDesc = fd
			}
		}
	}

	return propagateSharedDFUFuncDesc(out)
}

// propagateSharedDFUFuncDesc copies a trailing DFU Functional Descriptor placed
// after the final alternate setting of an interface (standard on STM32 ROM DFU)
// to all sibling alternate settings of the same bInterfaceNumber.
func propagateSharedDFUFuncDesc(alts []dfuAltInterfaceInfo) []dfuAltInterfaceInfo {
	byIface := map[uint8]dfuFunctionalDescriptor{}
	for _, a := range alts {
		if a.FuncDesc.Valid {
			byIface[a.InterfaceNumber] = a.FuncDesc
		}
	}
	for i := range alts {
		if !alts[i].FuncDesc.Valid {
			if fd, ok := byIface[alts[i].InterfaceNumber]; ok {
				alts[i].FuncDesc = fd
			}
		}
		if alts[i].Name != "" && alts[i].Layout == nil {
			if layout, ok := parseDfuSeMemoryLayout(alts[i].Name); ok {
				alts[i].Layout = layout
			}
		}
	}
	return alts
}

func decodeUSBUTF16StringDescriptor(raw []byte) string {
	if len(raw) < 2 || raw[1] != usbDescTypeString {
		return ""
	}
	n := int(raw[0])
	if n > len(raw) {
		n = len(raw)
	}
	body := raw[2:n]
	var runes []rune
	for i := 0; i+1 < len(body); i += 2 {
		u := binary.LittleEndian.Uint16(body[i : i+2])
		if u == 0 {
			break
		}
		runes = append(runes, rune(u))
	}
	return strings.TrimSpace(string(runes))
}

func populateDFUAltNames(h dfuUSBHandle, alts []dfuAltInterfaceInfo) []dfuAltInterfaceInfo {
	cache := map[uint8]string{}
	for i := range alts {
		idx := alts[i].StringIndex
		if idx == 0 || alts[i].Name != "" {
			if alts[i].Name != "" && alts[i].Layout == nil {
				if l, ok := parseDfuSeMemoryLayout(alts[i].Name); ok {
					alts[i].Layout = l
				}
			}
			continue
		}
		if s, ok := cache[idx]; ok {
			alts[i].Name = s
		} else if s := readUSBStringDescriptor(h, idx); s != "" {
			cache[idx] = s
			alts[i].Name = s
		}
		if alts[i].Name != "" && alts[i].Layout == nil {
			if l, ok := parseDfuSeMemoryLayout(alts[i].Name); ok {
				alts[i].Layout = l
			}
		}
	}
	return alts
}

func readUSBStringDescriptor(h dfuUSBHandle, index uint8) string {
	if index == 0 || h == nil {
		return ""
	}
	var buf [255]byte
	wVal := uint16(usbDescTypeString)<<8 | uint16(index)
	n, err := h.ControlIn(
		usbReqDirIn|usbReqTypeStandard|usbReqRecipDevice,
		0x06, // GET_DESCRIPTOR
		wVal,
		0x0409, // English (US)
		buf[:],
		time.Second,
	)
	if err != nil || n < 2 {
		return ""
	}
	return decodeUSBUTF16StringDescriptor(buf[:n])
}

type dfuStatusResponse struct {
	Status      uint8
	PollTimeout time.Duration
	State       uint8
	StringIndex uint8
}

func dfuStatusName(code uint8) string {
	switch code {
	case 0x00:
		return "OK"
	case 0x01:
		return "errTARGET"
	case 0x02:
		return "errFILE"
	case 0x03:
		return "errWRITE"
	case 0x04:
		return "errERASE"
	case 0x05:
		return "errCHECK_ERASED"
	case 0x06:
		return "errPROG"
	case 0x07:
		return "errVERIFY"
	case 0x08:
		return "errADDRESS"
	case 0x09:
		return "errNOTDONE"
	case 0x0A:
		return "errFIRMWARE"
	case 0x0B:
		return "errVENDOR"
	case 0x0C:
		return "errUSBR"
	case 0x0D:
		return "errPOR"
	case 0x0E:
		return "errUNKNOWN"
	case 0x0F:
		return "errSTALLEDDPKT"
	default:
		return fmt.Sprintf("0x%02x", code)
	}
}

type dfuSession struct {
	dev   dfuUSBHandle
	iface uint8
	alt   dfuAltInterfaceInfo
}

func (s *dfuSession) getStatus(timeout time.Duration) (dfuStatusResponse, error) {
	var buf [6]byte
	n, err := s.dev.ControlIn(dfuReqIn, dfuCmdGetStatus, 0, uint16(s.iface), buf[:], timeout)
	if err != nil {
		return dfuStatusResponse{}, err
	}
	if n < 6 {
		return dfuStatusResponse{}, fmt.Errorf("short DFU_GETSTATUS response (%d bytes)", n)
	}
	pollMs := uint32(buf[1]) | uint32(buf[2])<<8 | uint32(buf[3])<<16
	return dfuStatusResponse{
		Status:      buf[0],
		PollTimeout: time.Duration(pollMs) * time.Millisecond,
		State:       buf[4],
		StringIndex: buf[5],
	}, nil
}

func (s *dfuSession) clearStatus() error {
	return s.dev.ControlOut(dfuReqOut, dfuCmdClrStatus, 0, uint16(s.iface), nil, 2*time.Second)
}

func (s *dfuSession) abort() error {
	return s.dev.ControlOut(dfuReqOut, dfuCmdAbort, 0, uint16(s.iface), nil, 2*time.Second)
}

func (s *dfuSession) ensureIdle(ctx context.Context) error {
	for range 4 {
		if err := ctx.Err(); err != nil {
			return err
		}
		st, err := s.getStatus(2 * time.Second)
		if err != nil {
			return fmt.Errorf("reading initial DFU status: %w", err)
		}
		switch st.State {
		case dfuStateIdle:
			return nil
		case dfuStateError:
			if err := s.clearStatus(); err != nil {
				return fmt.Errorf("clearing DFU error status (%s): %w", dfuStatusName(st.Status), err)
			}
		case dfuStateDnBusy, dfuStateDnloadSync:
			wait := max(st.PollTimeout, 10*time.Millisecond)
			if err := sleepContext(ctx, wait); err != nil {
				return err
			}
		default:
			if err := s.abort(); err != nil {
				return fmt.Errorf("aborting DFU state %d to idle: %w", st.State, err)
			}
		}
	}
	st, err := s.getStatus(2 * time.Second)
	if err != nil {
		return err
	}
	if st.State != dfuStateIdle {
		return fmt.Errorf("DFU device did not enter dfuIDLE (state=%d, status=%s)", st.State, dfuStatusName(st.Status))
	}
	return nil
}

// waitDownloadIdle executes the mandatory DFU_GETSTATUS -> sleep(bwPollTimeout) ->
// DFU_GETSTATUS handshake after a DFU_DNLOAD transfer. STM32 ROM DFU stalls USB
// if polled before bwPollTimeout elapses during flash erase/program cycles.
func (s *dfuSession) waitDownloadIdle(ctx context.Context, opDesc string, cmdTimeout time.Duration) error {
	deadline := time.Now().Add(cmdTimeout)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		st, err := s.getStatus(min(cmdTimeout, 5*time.Second))
		if err != nil {
			return fmt.Errorf("%s: DFU_GETSTATUS failed: %w", opDesc, err)
		}
		if st.Status != dfuStatusOK || st.State == dfuStateError {
			_ = s.clearStatus()
			return fmt.Errorf("%s: target reported DFU error %s (state=%d)", opDesc, dfuStatusName(st.Status), st.State)
		}
		if st.PollTimeout > 0 {
			if err := sleepContext(ctx, st.PollTimeout); err != nil {
				return err
			}
		}
		if st.State == dfuStateDnloadIdle || st.State == dfuStateIdle {
			return nil
		}
		if st.PollTimeout == 0 {
			if err := sleepContext(ctx, 5*time.Millisecond); err != nil {
				return err
			}
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("%s: timed out waiting for dfuDNLOAD_IDLE (last state=%d)", opDesc, st.State)
		}
	}
}

func (s *dfuSession) dfuseSpecialCommand(ctx context.Context, opDesc string, payload []byte, timeout time.Duration) error {
	if err := s.dev.ControlOut(dfuReqOut, dfuCmdDnload, 0, uint16(s.iface), payload, timeout); err != nil {
		return fmt.Errorf("%s: %w", opDesc, err)
	}
	// Per ST AN3156, DfuSe special commands transition dfuIDLE -> dfuDNBUSY on
	// the first GETSTATUS, require waiting bwPollTimeout, and reach dfuDNLOAD_IDLE
	// on the second GETSTATUS.
	st, err := s.getStatus(min(timeout, 5*time.Second))
	if err != nil {
		return fmt.Errorf("%s: initial DFU_GETSTATUS failed: %w", opDesc, err)
	}
	if st.Status != dfuStatusOK || st.State == dfuStateError {
		_ = s.clearStatus()
		return fmt.Errorf("%s: target rejected command with %s (state=%d)", opDesc, dfuStatusName(st.Status), st.State)
	}
	if st.PollTimeout > 0 {
		if err := sleepContext(ctx, st.PollTimeout); err != nil {
			return err
		}
	}
	if st.State == dfuStateDnloadIdle {
		return nil
	}
	return s.waitDownloadIdle(ctx, opDesc, timeout)
}

func (s *dfuSession) dfuseSetAddress(ctx context.Context, addr uint32) error {
	var cmd [5]byte
	cmd[0] = dfuseCmdSetAddress
	binary.LittleEndian.PutUint32(cmd[1:5], addr)
	return s.dfuseSpecialCommand(ctx, fmt.Sprintf("DfuSe set address 0x%08x", addr), cmd[:], 5*time.Second)
}

func (s *dfuSession) dfuseErasePage(ctx context.Context, pageAddr uint32) error {
	var cmd [5]byte
	cmd[0] = dfuseCmdErase
	binary.LittleEndian.PutUint32(cmd[1:5], pageAddr)
	return s.dfuseSpecialCommand(ctx, fmt.Sprintf("DfuSe erase sector 0x%08x", pageAddr), cmd[:], 15*time.Second)
}

func (s *dfuSession) dfuseMassErase(ctx context.Context) error {
	cmd := []byte{dfuseCmdErase}
	return s.dfuseSpecialCommand(ctx, "DfuSe mass erase", cmd, 45*time.Second)
}

func (s *dfuSession) dfuseWriteData(ctx context.Context, baseAddr uint32, raw []byte) error {
	if len(raw) == 0 {
		return nil
	}
	// Pad trailing bytes to a 32-byte boundary with 0xFF so 256-bit flash-word
	// architectures (such as STM32H7 internal flash) commit the final flash word
	// and its ECC cleanly.
	data := raw
	if rem := (int(baseAddr) + len(raw)) % 32; rem != 0 {
		pad := 32 - rem
		data = make([]byte, len(raw)+pad)
		copy(data, raw)
		for i := len(raw); i < len(data); i++ {
			data[i] = 0xFF
		}
	}

	xferSize := s.alt.EffectiveTransferSize()
	curAddr := baseAddr
	if err := s.dfuseSetAddress(ctx, curAddr); err != nil {
		return err
	}

	blockNum := uint16(2)
	for off := 0; off < len(data); off += xferSize {
		if err := ctx.Err(); err != nil {
			return err
		}
		if blockNum == 0xFFFF {
			// Avoid uint16 wBlockNum wraparound on >128 MB transfers by resetting
			// the DfuSe base address pointer cleanly.
			if err := s.abort(); err != nil {
				return err
			}
			if err := s.ensureIdle(ctx); err != nil {
				return err
			}
			curAddr = baseAddr + uint32(off)
			if err := s.dfuseSetAddress(ctx, curAddr); err != nil {
				return err
			}
			blockNum = 2
		}

		end := min(off+xferSize, len(data))
		chunk := data[off:end]
		desc := fmt.Sprintf("DfuSe write 0x%08x (%d bytes)", baseAddr+uint32(off), len(chunk))
		if err := s.dev.ControlOut(dfuReqOut, dfuCmdDnload, blockNum, uint16(s.iface), chunk, 5*time.Second); err != nil {
			return fmt.Errorf("%s: %w", desc, err)
		}
		if err := s.waitDownloadIdle(ctx, desc, 10*time.Second); err != nil {
			return err
		}
		blockNum++
	}
	return nil
}

func (s *dfuSession) dfuseVerifyData(ctx context.Context, baseAddr uint32, want []byte) error {
	if len(want) == 0 {
		return nil
	}
	if s.alt.FuncDesc.Valid && s.alt.FuncDesc.Attributes&dfuAttrCanUpload == 0 {
		return nil
	}
	if s.alt.Layout != nil {
		if secs, err := s.alt.Layout.OverlappingSectors(uint64(baseAddr), uint64(len(want))); err == nil {
			for _, sec := range secs {
				if !sec.Readable() {
					return nil
				}
			}
		}
	}

	if err := s.ensureIdle(ctx); err != nil {
		return err
	}
	if err := s.dfuseSetAddress(ctx, baseAddr); err != nil {
		return err
	}
	// DfuSe requires returning from dfuDNLOAD_IDLE to dfuIDLE via DFU_ABORT
	// before issuing DFU_UPLOAD requests.
	if err := s.abort(); err != nil {
		return fmt.Errorf("DfuSe verify abort-to-idle: %w", err)
	}
	if err := s.ensureIdle(ctx); err != nil {
		return err
	}

	xferSize := s.alt.EffectiveTransferSize()
	buf := make([]byte, xferSize)
	blockNum := uint16(2)

	for off := 0; off < len(want); {
		if err := ctx.Err(); err != nil {
			return err
		}
		if blockNum == 0xFFFF {
			if err := s.abort(); err != nil {
				return err
			}
			if err := s.ensureIdle(ctx); err != nil {
				return err
			}
			if err := s.dfuseSetAddress(ctx, baseAddr+uint32(off)); err != nil {
				return err
			}
			if err := s.abort(); err != nil {
				return err
			}
			if err := s.ensureIdle(ctx); err != nil {
				return err
			}
			blockNum = 2
		}

		// Always request xferSize bytes (STM32 ROM DfuSe expects wLength == wTransferSize
		// or >= 2 on DFU_UPLOAD) and compare the relevant prefix.
		n, err := s.dev.ControlIn(dfuReqIn, dfuCmdUpload, blockNum, uint16(s.iface), buf, 5*time.Second)
		if err != nil {
			return fmt.Errorf("DfuSe verify read at 0x%08x: %w", baseAddr+uint32(off), err)
		}
		rem := len(want) - off
		cmpLen := min(rem, n)
		if cmpLen <= 0 {
			return fmt.Errorf("DfuSe verify short upload at 0x%08x (0 bytes)", baseAddr+uint32(off))
		}
		if !bytes.Equal(buf[:cmpLen], want[off:off+cmpLen]) {
			for i := range cmpLen {
				if buf[i] != want[off+i] {
					return fmt.Errorf(
						"DfuSe verify mismatch at 0x%08x: device has 0x%02x, expected 0x%02x",
						baseAddr+uint32(off+i), buf[i], want[off+i],
					)
				}
			}
		}
		off += cmpLen
		blockNum++
	}

	_ = s.abort()
	_ = s.ensureIdle(ctx)
	return nil
}

func (s *dfuSession) dfuseLeave(ctx context.Context, jumpAddr uint32) error {
	if err := s.ensureIdle(ctx); err != nil {
		return err
	}
	if err := s.dfuseSetAddress(ctx, jumpAddr); err != nil {
		return err
	}
	// Zero-length DFU_DNLOAD triggers DfuSe manifestation / jump to application.
	if err := s.dev.ControlOut(dfuReqOut, dfuCmdDnload, 0, uint16(s.iface), nil, 3*time.Second); err != nil {
		// Some bootloaders reset immediately upon receiving the 0-length DNLOAD.
		return nil
	}
	// Trigger manifestation by polling GETSTATUS once; ignore USB disconnect
	// errors when the MCU resets and detaches from the DFU bus immediately.
	st, err := s.getStatus(2 * time.Second)
	if err != nil {
		return nil
	}
	if st.Status != dfuStatusOK && st.State == dfuStateError {
		return fmt.Errorf("DfuSe leave at 0x%08x failed with %s", jumpAddr, dfuStatusName(st.Status))
	}
	if st.PollTimeout > 0 && st.PollTimeout <= 3*time.Second {
		_ = sleepContext(ctx, st.PollTimeout)
	}
	return nil
}

func (s *dfuSession) standardDFUDownload(ctx context.Context, data []byte, manifest bool) error {
	if err := s.ensureIdle(ctx); err != nil {
		return err
	}
	xferSize := s.alt.EffectiveTransferSize()
	blockNum := uint16(0)
	for off := 0; off < len(data); off += xferSize {
		if err := ctx.Err(); err != nil {
			return err
		}
		end := min(off+xferSize, len(data))
		chunk := data[off:end]
		desc := fmt.Sprintf("DFU block %d (%d bytes)", blockNum, len(chunk))
		if err := s.dev.ControlOut(dfuReqOut, dfuCmdDnload, blockNum, uint16(s.iface), chunk, 5*time.Second); err != nil {
			return fmt.Errorf("%s: %w", desc, err)
		}
		if err := s.waitDownloadIdle(ctx, desc, 15*time.Second); err != nil {
			return err
		}
		blockNum++
	}
	if !manifest {
		_ = s.abort()
		return nil
	}

	// Zero-length DFU_DNLOAD enters dfuMANIFEST_SYNC -> dfuMANIFEST.
	if err := s.dev.ControlOut(dfuReqOut, dfuCmdDnload, blockNum, uint16(s.iface), nil, 3*time.Second); err != nil {
		return nil
	}
	st, err := s.getStatus(3 * time.Second)
	if err == nil && st.PollTimeout > 0 && st.PollTimeout <= 5*time.Second {
		_ = sleepContext(ctx, st.PollTimeout)
		_, _ = s.getStatus(2 * time.Second)
	}
	if s.alt.FuncDesc.Valid && s.alt.FuncDesc.Attributes&dfuAttrWillDetach == 0 {
		_ = s.dev.ResetUSB()
	}
	return nil
}

func sleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func matchDFUDeviceFilter(dev dfuDeviceInfo, wantVidPid, wantSelector string) bool {
	wantVID, wantPID := splitVIDPID(wantVidPid)
	if wantVID != "" && !strings.EqualFold(dev.VIDHex(), wantVID) {
		return false
	}
	if wantPID != "" && !strings.EqualFold(dev.PIDHex(), wantPID) {
		return false
	}
	sel := strings.TrimSpace(wantSelector)
	if sel == "" {
		return true
	}
	if strings.EqualFold(sel, dev.VIDPID()) ||
		(dev.Serial != "" && strings.EqualFold(sel, dev.Serial)) ||
		(dev.Path != "" && strings.EqualFold(sel, dev.Path)) ||
		strings.EqualFold(sel, dev.VIDPID()+":"+dev.Serial) {
		return true
	}
	return false
}

func listNativeDFUCandidates(vidPid string) []CandidateDevice {
	devs := enumerateDFUDevicesFn()
	var out []CandidateDevice
	seen := map[string]bool{}
	for _, dev := range devs {
		if !dev.HasDFUMode() {
			continue
		}
		if vidPid != "" && !matchDFUDeviceFilter(dev, vidPid, "") {
			continue
		}
		key := dev.VIDPID() + ":" + dev.Serial + ":" + dev.Path
		if seen[key] {
			continue
		}
		seen[key] = true

		id := dev.Serial
		if id == "" {
			id = dev.VIDPID()
		}
		prod := strings.TrimSpace(dev.Product)
		known := knownUSBDeviceLabel(dev.VIDHex(), dev.PIDHex())
		if prod == "" || strings.EqualFold(prod, "DFU in FS Mode") {
			if known != "" {
				prod = known
			} else if prod == "" {
				prod = "USB DFU Bootloader"
			}
		}
		if dev.DriverMissing && dev.DriverNote != "" {
			prod += " [" + dev.DriverNote + "]"
		}
		out = append(out, CandidateDevice{
			ID:          id,
			Port:        nonEmptyString(dev.Path, id),
			VID:         dev.VIDHex(),
			PID:         dev.PIDHex(),
			Serial:      dev.Serial,
			Product:     prod,
			Kind:        "dfu",
			Recommended: !dev.DriverMissing,
		})
	}
	return out
}

// winUSBPhysicalDeviceKey strips a trailing Windows DeviceInterfaceGUID suffix
// ("#{xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx}") from a SetupDi symbolic link path
// so multiple interface GUIDs registered on the same physical USB device
// (e.g. GUID_DEVINTERFACE_USB_DEVICE + ST WinUSB GUID + Zadig custom GUID) map
// to one physical candidate while keeping two distinct USB ports separate.
func winUSBPhysicalDeviceKey(devPath string) string {
	lower := strings.ToLower(strings.TrimSpace(devPath))
	if idx := strings.LastIndex(lower, "#{"); idx > 0 && strings.HasSuffix(lower, "}") {
		return lower[:idx]
	}
	return lower
}

func nonEmptyString(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func selectDFUAltForSegment(info dfuDeviceInfo, req *Request, seg elfimg.Segment, fallbackAlt int) (dfuAltInterfaceInfo, error) {
	var dfuAlts []dfuAltInterfaceInfo
	for _, a := range info.AltSettings {
		if a.Protocol == usbProtocolDFUMode {
			dfuAlts = append(dfuAlts, a)
		}
	}
	if len(dfuAlts) == 0 {
		return dfuAltInterfaceInfo{}, fmt.Errorf("USB device %s has no DFU-mode interface", info.VIDPID())
	}

	// 1. Explicit dfu.altSettings mapping in target.yaml / Request takes priority.
	if len(req.DFUConfig.AltSettings) > 0 {
		for _, a := range dfuAlts {
			if int(a.AlternateSetting) == fallbackAlt {
				return a, nil
			}
		}
		return dfuAltInterfaceInfo{}, fmt.Errorf("DFU device %s has no alternate setting %d", info.VIDPID(), fallbackAlt)
	}

	// 2. Match segment address directly against parsed DfuSe memory layout descriptors!
	anyDfuSeLayout := false
	var layoutSummaries []string
	for _, a := range dfuAlts {
		if a.Layout != nil && len(a.Layout.Sectors) > 0 {
			anyDfuSeLayout = true
			first := a.Layout.Sectors[0].Start
			last := a.Layout.Sectors[len(a.Layout.Sectors)-1].End()
			layoutSummaries = append(layoutSummaries, fmt.Sprintf("alt %d (%s: 0x%08x..0x%08x)", a.AlternateSetting, a.Layout.Name, first, last))
			if a.Layout.ContainsRange(seg.Addr, uint64(len(seg.Data))) {
				return a, nil
			}
		}
	}
	if anyDfuSeLayout {
		hint := ""
		if seg.Addr >= 0x60000000 && info.VID == 0x0483 && info.PID == 0xDF11 {
			hint = "; STM32 mask-ROM DFU only exposes on-chip memory — use an SWD debug probe (jlink, probe-rs, openocd, cubeprog) with a flash loader to program external QSPI/OSPI flash"
		}
		return dfuAltInterfaceInfo{}, fmt.Errorf(
			"segment at 0x%08x..0x%08x is not mapped by any DFU region on %s (%s)%s",
			seg.Addr, seg.Addr+uint64(len(seg.Data)), info.VIDPID(), strings.Join(layoutSummaries, ", "), hint,
		)
	}

	// 3. Standard DFU fallback by alternate setting number.
	for _, a := range dfuAlts {
		if int(a.AlternateSetting) == fallbackAlt {
			return a, nil
		}
	}
	return dfuAlts[0], nil
}

func triggerRuntimeDFUDetach(vidPid, selector string) bool {
	for _, dev := range enumerateDFUDevicesFn() {
		if dev.DriverMissing || dev.HasDFUMode() || !dev.HasRuntimeDFU() {
			continue
		}
		if vidPid != "" {
			wantVID, _ := splitVIDPID(vidPid)
			if wantVID != "" && !strings.EqualFold(dev.VIDHex(), wantVID) {
				continue
			}
		}
		if selector != "" && !matchDFUDeviceFilter(dev, "", selector) {
			continue
		}
		h, err := openDFUDeviceFn(dev)
		if err != nil {
			continue
		}
		for _, a := range h.Info().AltSettings {
			if a.Protocol != usbProtocolRuntime {
				continue
			}
			_ = h.ClaimAndSetAlt(a.InterfaceNumber, a.AlternateSetting)
			timeoutMs := uint16(1000)
			if a.FuncDesc.DetachTimeout > 0 {
				timeoutMs = a.FuncDesc.DetachTimeout
			}
			_ = h.ControlOut(dfuReqOut, dfuCmdDetach, timeoutMs, uint16(a.InterfaceNumber), nil, 2*time.Second)
			if a.FuncDesc.Valid && a.FuncDesc.Attributes&dfuAttrWillDetach == 0 {
				_ = h.ResetUSB()
			}
			_ = h.Close()
			return true
		}
		_ = h.Close()
	}
	return false
}

func findTargetDFUDevice(vidPid, selector string) (*dfuDeviceInfo, error) {
	devs := enumerateDFUDevicesFn()
	var usable []dfuDeviceInfo
	var driverless []dfuDeviceInfo

	for _, dev := range devs {
		if !dev.HasDFUMode() {
			continue
		}
		if !matchDFUDeviceFilter(dev, vidPid, selector) {
			continue
		}
		if dev.DriverMissing {
			driverless = append(driverless, dev)
		} else {
			usable = append(usable, dev)
		}
	}

	if len(usable) > 0 {
		return &usable[0], nil
	}
	if len(driverless) > 0 {
		d := driverless[0]
		sn := ""
		if d.Serial != "" {
			sn = " (serial " + d.Serial + ")"
		}
		return nil, fmt.Errorf(
			"found USB DFU device %s%s, but %s; bind the WinUSB driver to %q using Zadig (https://zadig.akeo.ie/) or install STM32CubeProgrammer",
			d.VIDPID(), sn, d.DriverNote, nonEmptyString(d.Product, "DFU in FS Mode"),
		)
	}
	if vidPid != "" {
		return nil, fmt.Errorf("no USB DFU bootloader device (%s) found; place the board in DFU mode or connect its USB port", vidPid)
	}
	return nil, errors.New("no USB DFU bootloader device found; place the board in DFU mode or connect its USB port")
}

func executeNativeDFU(ctx context.Context, req *Request, plan *Plan, d *dfuDriver) error {
	vidPid := req.DFUConfig.VidPid
	if vidPid == "" && req.Target != nil {
		vidPid = req.Target.Flash.DFUVidPid
	}
	selector := strings.TrimSpace(req.Probe)
	if req.resolvedDevice != nil && req.resolvedDevice.Kind == "dfu" {
		if req.resolvedDevice.Port != "" {
			selector = req.resolvedDevice.Port
		} else if req.resolvedDevice.Serial != "" {
			selector = req.resolvedDevice.Serial
		}
	}

	targetInfo, findErr := findTargetDFUDevice(vidPid, selector)
	if targetInfo == nil {
		// If no DFU-mode device is active yet (and not blocked by a missing Windows
		// driver), try transitioning a running board into DFU via 1200-bps CDC touch
		// or USB DFU Runtime DFU_DETACH.
		if findErr != nil && strings.Contains(findErr.Error(), "WinUSB") {
			return findErr
		}

		triggered := false
		var touchPort string
		if req.resolvedDevice != nil && req.resolvedDevice.Kind == "serial" {
			touchPort = req.resolvedDevice.Port
		} else if ports := listCandidateDFUPortsForTarget(req.Target, vidPid); len(ports) > 0 {
			touchPort = ports[0]
		}
		if touchPort != "" {
			if req.Stdout != nil {
				fmt.Fprintf(req.Stdout, "Triggering 1200-bps DFU bootloader reset on %s...\n", touchPort)
			}
			_ = touchSerial1200bps(touchPort)
			triggered = true
		} else if triggerRuntimeDFUDetach(vidPid, "") {
			if req.Stdout != nil {
				fmt.Fprintln(req.Stdout, "Detaching USB DFU runtime interface into bootloader...")
			}
			triggered = true
		}

		if triggered {
			deadline := time.Now().Add(5 * time.Second)
			for time.Now().Before(deadline) {
				if err := sleepContext(ctx, 200*time.Millisecond); err != nil {
					return err
				}
				targetInfo, findErr = findTargetDFUDevice(vidPid, "")
				if targetInfo != nil || (findErr != nil && strings.Contains(findErr.Error(), "WinUSB")) {
					break
				}
			}
		}
		if targetInfo == nil {
			return findErr
		}
	}

	handle, err := openDFUDeviceFn(*targetInfo)
	if err != nil {
		return err
	}
	defer handle.Close()

	info := handle.Info()
	info.AltSettings = populateDFUAltNames(handle, info.AltSettings)

	// Validate and resolve the alternate setting for every segment upfront before
	// erasing any flash sectors.
	resolvedAlts := make([]dfuAltInterfaceInfo, len(req.Image.Segments))
	for i, seg := range req.Image.Segments {
		altIdx := d.resolveAltSetting(req, seg)
		altInfo, aErr := selectDFUAltForSegment(info, req, seg, altIdx)
		if aErr != nil {
			return aErr
		}
		if altInfo.Layout != nil {
			if _, sErr := altInfo.Layout.OverlappingSectors(seg.Addr, uint64(len(seg.Data))); sErr != nil {
				return sErr
			}
		}
		resolvedAlts[i] = altInfo
	}

	type altKey struct {
		iface uint8
		alt   uint8
	}
	erasedPages := map[uint64]bool{}
	massErasedAlt := map[altKey]bool{}

	for i, seg := range req.Image.Segments {
		altInfo := resolvedAlts[i]
		if err := handle.ClaimAndSetAlt(altInfo.InterfaceNumber, altInfo.AlternateSetting); err != nil {
			return fmt.Errorf("selecting DFU interface %d alt %d: %w", altInfo.InterfaceNumber, altInfo.AlternateSetting, err)
		}
		sess := &dfuSession{
			dev:   handle,
			iface: altInfo.InterfaceNumber,
			alt:   altInfo,
		}
		if err := sess.ensureIdle(ctx); err != nil {
			return err
		}

		if altInfo.IsDfuSe() {
			if seg.Addr > 0xFFFFFFFF || seg.Addr+uint64(len(seg.Data)) > 0x100000000 {
				return fmt.Errorf("DfuSe segment address 0x%x exceeds 32-bit address space", seg.Addr)
			}
			ak := altKey{iface: altInfo.InterfaceNumber, alt: altInfo.AlternateSetting}

			switch req.EraseMode {
			case EraseChip:
				if !massErasedAlt[ak] {
					if req.Stdout != nil {
						fmt.Fprintf(req.Stdout, "Mass-erasing DFU region %s...\n", nonEmptyString(altInfo.Name, fmt.Sprintf("alt %d", altInfo.AlternateSetting)))
					}
					if mErr := sess.dfuseMassErase(ctx); mErr != nil {
						// Flash-resident DfuSe bootloaders (such as Arduino GIGA R1)
						// reject 1-byte mass erase to protect themselves; fall back to
						// erasing all erasable sectors in the region layout.
						if altInfo.Layout == nil {
							return mErr
						}
						_ = sess.ensureIdle(ctx)
						for _, sec := range altInfo.Layout.Sectors {
							if sec.Erasable() && !erasedPages[sec.Start] {
								if pErr := sess.dfuseErasePage(ctx, uint32(sec.Start)); pErr != nil {
									return pErr
								}
								erasedPages[sec.Start] = true
							}
						}
					}
					massErasedAlt[ak] = true
				}

			case EraseSector:
				if altInfo.Layout != nil {
					secs, sErr := altInfo.Layout.OverlappingSectors(seg.Addr, uint64(len(seg.Data)))
					if sErr != nil {
						return sErr
					}
					for _, sec := range secs {
						if !sec.Erasable() || erasedPages[sec.Start] {
							continue
						}
						if req.Stdout != nil {
							fmt.Fprintf(req.Stdout, "Erasing %d KB sector at 0x%08x\n", sec.Size/1024, sec.Start)
						}
						if pErr := sess.dfuseErasePage(ctx, uint32(sec.Start)); pErr != nil {
							return pErr
						}
						erasedPages[sec.Start] = true
					}
				} else {
					// Fallback 4 KB page erase if a DfuSe device omitted layout strings.
					const fallbackPage = 4096
					firstPage := seg.Addr &^ (fallbackPage - 1)
					endAddr := seg.Addr + uint64(len(seg.Data))
					for p := firstPage; p < endAddr; p += fallbackPage {
						if erasedPages[p] {
							continue
						}
						if pErr := sess.dfuseErasePage(ctx, uint32(p)); pErr != nil {
							return pErr
						}
						erasedPages[p] = true
					}
				}
			}

			if req.Stdout != nil {
				regionLabel := fmt.Sprintf("alt %d", altInfo.AlternateSetting)
				if altInfo.Layout != nil && altInfo.Layout.Name != "" {
					regionLabel = altInfo.Layout.Name
				}
				fmt.Fprintf(req.Stdout, "Writing %d bytes to %s at 0x%08x\n", len(seg.Data), regionLabel, seg.Addr)
			}
			if err := sess.dfuseWriteData(ctx, uint32(seg.Addr), seg.Data); err != nil {
				return err
			}
			if req.Verify {
				if err := sess.dfuseVerifyData(ctx, uint32(seg.Addr), seg.Data); err != nil {
					return err
				}
			}
		} else {
			isLast := i == len(req.Image.Segments)-1
			if req.Stdout != nil {
				fmt.Fprintf(req.Stdout, "Writing %d bytes via USB DFU (alt %d)\n", len(seg.Data), altInfo.AlternateSetting)
			}
			if err := sess.standardDFUDownload(ctx, seg.Data, req.Reset && isLast); err != nil {
				return err
			}
		}
	}

	// Perform DfuSe leave/manifestation jump once all segments are programmed & verified.
	if req.Reset && len(resolvedAlts) > 0 && resolvedAlts[0].IsDfuSe() {
		leaveIdx := 0
		for i, seg := range req.Image.Segments {
			if !seg.External {
				leaveIdx = i
				break
			}
		}
		leaveAlt := resolvedAlts[leaveIdx]
		leaveAddr := uint32(req.Image.Segments[leaveIdx].Addr)
		if err := handle.ClaimAndSetAlt(leaveAlt.InterfaceNumber, leaveAlt.AlternateSetting); err == nil {
			leaveSess := &dfuSession{
				dev:   handle,
				iface: leaveAlt.InterfaceNumber,
				alt:   leaveAlt,
			}
			if err := leaveSess.dfuseLeave(ctx, leaveAddr); err != nil {
				return err
			}
		}
	}

	return nil
}
