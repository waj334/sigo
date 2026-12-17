package programmer

import "testing"

func TestMatchMonitorPort(t *testing.T) {
	ports := []serialPortInfo{
		{Name: "/dev/ttyACM0", IsUSB: true, VID: "2e8a", PID: "000a", SerialNumber: "E66164084319392A"},
		{Name: "/dev/ttyACM1", IsUSB: true, VID: "16c0", PID: "0483", SerialNumber: "12345"},
		// A Teensy's two CDC ports share one serial number.
		{Name: "/dev/ttyACM3", IsUSB: true, VID: "16c0", PID: "048b", SerialNumber: "T41"},
		{Name: "/dev/ttyACM4", IsUSB: true, VID: "16c0", PID: "048b", SerialNumber: "T41"},
	}
	for _, tc := range []struct {
		selector, serial string
		ordinal          int
		want             string
	}{
		{"/dev/ttyACM1", "", 0, "/dev/ttyACM1"},
		{"e66164084319392a", "", 0, "/dev/ttyACM0"},
		{"16C0:0483", "", 0, "/dev/ttyACM1"},
		// After re-enumeration the serial number wins over the old path.
		{"/dev/ttyACM0", "12345", 0, "/dev/ttyACM1"},
		// The second port of a composite device stays the second.
		{"/dev/ttyACM2", "T41", 1, "/dev/ttyACM4"},
		{"/dev/ttyACM1", "T41", 0, "/dev/ttyACM3"},
		{"/dev/ttyUSB9", "", 0, ""},
	} {
		p, ok := matchMonitorPort(ports, tc.selector, tc.serial, tc.ordinal)
		if p.Name != tc.want || ok != (tc.want != "") {
			t.Errorf("matchMonitorPort(%q, %q) = %q, %v; want %q", tc.selector, tc.serial, p.Name, ok, tc.want)
		}
	}
}
