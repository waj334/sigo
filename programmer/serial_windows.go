//go:build windows

package programmer

import (
	"os/exec"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func findNRFSerialDFUPort() string { return "" }

func listCandidateSerialPortsForTarget(_ *elfimg.TargetMetadata) []string {
	return listCandidateBossacPorts()
}

func listCandidateBossacPorts() []string {
	out, err := exec.Command("reg", "query", `HKLM\HARDWARE\DEVICEMAP\SERIALCOMM`).Output()
	if err != nil {
		return nil
	}
	var ports []string
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 3 && strings.HasPrefix(strings.ToUpper(fields[len(fields)-1]), "COM") {
			ports = append(ports, fields[len(fields)-1])
		}
	}
	return ports
}

func touchSerial1200bps(devPath string) error {
	port := strings.TrimSuffix(strings.TrimSpace(devPath), ":")
	cmd := exec.Command("mode", port+":", "BAUD=1200", "PARITY=n", "DATA=8", "DTR=off")
	err := cmd.Run()
	time.Sleep(60 * time.Millisecond)
	return err
}
