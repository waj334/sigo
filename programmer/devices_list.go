package programmer

import (
	"context"
	"strings"
)

// ConnectedDevice is an attached device as 'sigoc devices' lists it: a
// CandidateDevice and what may use it.
type ConnectedDevice struct {
	// ID is the selector --device-id and --probe accept.
	ID string `json:"id"`
	// Port is the OS device path, mount root, HID path or probe selector.
	Port string `json:"port"`
	// AltPorts are further CDC interfaces of the same USB device.
	AltPorts []string `json:"altPorts,omitempty"`
	VID      string   `json:"vid,omitempty"`
	PID      string   `json:"pid,omitempty"`
	Serial   string   `json:"serial,omitempty"`
	Product  string   `json:"product,omitempty"`
	// Kind is serial, uf2, halfkay, dfu or probe.
	Kind string `json:"kind"`
	// Programmers are the flash drivers that may use the device and
	// DebugBackends the 'sigoc gdb' backends, judged from its kind and USB
	// IDs. Whether one actually fits also depends on the target.
	Programmers   []string `json:"programmers"`
	DebugBackends []string `json:"debugBackends"`
	// Console reports a serial port a serial console can open.
	Console bool `json:"console"`
}

// ListConnectedDevices lists the attached UF2 volumes, HalfKay and DFU
// bootloaders, USB serial ports and debug probes, each with the flash drivers
// and debug backends that may use it. J-Link probes come from the J-Link
// software when it is installed, so probes without a serial port show too.
// CMSIS-DAP probes are listed by the debugger package, not here.
func ListConnectedDevices(ctx context.Context, env map[string]string) []ConnectedDevice {
	cands := DiscoverAllConnectedDevices()

	// Merge J-Link probes found over USB into the J-Link VCPs found as
	// serial ports, by serial number.
	var vcps, rest []CandidateDevice
	for _, c := range cands {
		if c.Kind == "probe" && c.VID == "1366" {
			vcps = append(vcps, c)
		} else {
			rest = append(rest, c)
		}
	}
	cands = append(rest, mergeJLinkCandidates(vcps, enumerateJLinkProbesFn(ctx, env))...)

	out := make([]ConnectedDevice, 0, len(cands))
	for _, c := range cands {
		d := ConnectedDevice{
			ID: c.ID, Port: c.Port, AltPorts: c.AltPorts,
			VID: c.VID, PID: c.PID, Serial: c.Serial, Product: c.Product, Kind: c.Kind,
		}
		d.Programmers, d.DebugBackends = DeviceUsers(c)
		d.Console = c.Kind == "serial"
		out = append(out, d)
	}
	return out
}

// DeviceUsers returns the flash drivers and debug backends that may use c,
// judged from its kind and USB IDs alone.
func DeviceUsers(c CandidateDevice) (programmers, debugBackends []string) {
	vid, pid := strings.ToLower(c.VID), strings.ToLower(c.PID)
	switch c.Kind {
	case "uf2":
		return []string{"uf2"}, nil
	case "halfkay":
		return []string{"teensy"}, nil
	case "dfu":
		return []string{"dfu"}, nil
	case "probe":
		switch {
		case vid == "1366":
			return []string{"jlink", "probe-rs", "openocd"}, []string{"jlink", "probe-rs", "openocd"}
		case vid == "0483":
			return []string{"stlink", "cubeprog", "probe-rs", "openocd"}, []string{"probe-rs", "openocd"}
		default:
			return []string{"probe-rs", "openocd"}, []string{"cmsis-dap", "probe-rs", "openocd"}
		}
	case "serial":
		switch classifyUSBPortFamily(vid, pid) {
		case portFamilyRP:
			// A 1200-baud touch resets the board into its UF2 bootloader.
			return []string{"uf2"}, nil
		case portFamilySAMD:
			return []string{"bossac", "uf2"}, nil
		case portFamilyESP:
			if vid == "303a" && pid == "1001" {
				// The USB Serial/JTAG peripheral also carries JTAG.
				return []string{"esptool", "espserial"}, []string{"esp-usb-jtag", "openocd"}
			}
			return []string{"esptool", "espserial"}, nil
		case portFamilyUARTBridge:
			return []string{"esptool", "espserial"}, nil
		case portFamilyTeensy:
			return []string{"teensy"}, nil
		case portFamilyNRF52:
			return []string{"nrfdfu"}, nil
		case portFamilySTM32:
			return []string{"dfu"}, nil
		}
	}
	return nil, nil
}
