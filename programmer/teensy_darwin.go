//go:build darwin

package programmer

import "os/exec"

// findTeensySerialPort queries IOKit (`ioreg`) for the first `/dev/cu.*`
// callout device belonging to a running PJRC Teensy USB device (vendor 0x16C0).
func findTeensySerialPort() string {
	for _, className := range []string{"IOUSBHostDevice", "IOUSBDevice"} {
		out, err := exec.Command("ioreg", "-r", "-c", className, "-l", "-w0").Output()
		if err != nil || len(out) == 0 {
			continue
		}
		if port := parseDarwinTeensySerialPort(string(out)); port != "" {
			return port
		}
	}
	return ""
}
