package programmer

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

const espDefaultAppOffset = 0x10000

type espStagedRegion struct {
	Offset      uint32
	Path        string
	Description string
}

func espChipForRequest(req *Request) string {
	if req == nil || req.Target == nil {
		return ""
	}
	return strings.TrimSpace(req.Target.Flash.ESPChip)
}

func espAppOffsetForRequest(req *Request) uint32 {
	if req != nil && req.BaseAddress != nil {
		return uint32(*req.BaseAddress)
	}
	return espDefaultAppOffset
}

func planESPStagedRegions(req *Request, chip string) ([]espStagedRegion, []StagedFile, error) {
	opts, err := espImageOptions(chip)
	if err != nil {
		return nil, nil, err
	}
	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	appPath := filepath.Join(workDir, "app.bin")
	appOff := espAppOffsetForRequest(req)

	var regions []espStagedRegion
	if req.WriteBootloader {
		bootOff, _, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return nil, nil, bErr
		}
		regions = append(regions,
			espStagedRegion{
				Offset:      bootOff,
				Path:        filepath.Join(workDir, "bootloader.bin"),
				Description: "ESP second-stage bootloader",
			},
			espStagedRegion{
				Offset:      elfimg.ESPPartitionTableOffset,
				Path:        filepath.Join(workDir, "partitions.bin"),
				Description: "ESP default single-app partition table",
			},
		)
	}
	regions = append(regions, espStagedRegion{
		Offset:      appOff,
		Path:        appPath,
		Description: "ESP app image converted from " + filepath.Base(req.Image.Path),
	})

	staged := make([]StagedFile, len(regions))
	for i, r := range regions {
		staged[i] = StagedFile{Path: r.Path, Description: r.Description}
	}
	return regions, staged, nil
}

func writeESPStagedRegions(req *Request, chip string) error {
	opts, err := espImageOptions(chip)
	if err != nil {
		return err
	}
	appImg, err := elfimg.EncodeESPImage(req.Image.Path, opts)
	if err != nil {
		return err
	}
	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	if req.WriteBootloader {
		_, bootImg, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return bErr
		}
		parts := elfimg.DefaultESPPartitions(espDefaultFlashSize)
		appPart, _ := elfimg.ESPBootApp(parts)
		if req.BaseAddress == nil && uint32(len(appImg)) > appPart.Size {
			return fmt.Errorf("app (%d bytes) exceeds partition %q (%d bytes)", len(appImg), appPart.Label, appPart.Size)
		}
		partImg, pErr := elfimg.EncodeESPPartitionTable(parts)
		if pErr != nil {
			return pErr
		}
		if err := os.WriteFile(filepath.Join(workDir, "bootloader.bin"), bootImg, 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(workDir, "partitions.bin"), partImg, 0o644); err != nil {
			return err
		}
	}
	return os.WriteFile(filepath.Join(workDir, "app.bin"), appImg, 0o644)
}

// NormalizeOpenOCDTargetCfg expands bare OpenOCD target names (such as
// "esp32c3") into "target/<name>.cfg" while leaving explicit paths or ".cfg"
// filenames unchanged.
func NormalizeOpenOCDTargetCfg(target string) string {
	t := strings.TrimSpace(target)
	if t == "" {
		return ""
	}
	if strings.HasSuffix(t, ".cfg") || strings.ContainsAny(t, "/\\") {
		return t
	}
	return "target/" + t + ".cfg"
}

// espHasBuiltinUSBJTAG reports whether an Espressif target embeds the on-chip
// USB Serial/JTAG adapter driven by OpenOCD's interface/esp_usb_jtag.cfg.
// The original ESP32, ESP32-S2 and ESP32-C2 expose only external JTAG pads.
func espHasBuiltinUSBJTAG(chip string) bool {
	c := strings.ToLower(strings.TrimSpace(chip))
	switch {
	case c == "", c == "esp32", c == "esp32s2", c == "esp32c2":
		return false
	case strings.HasPrefix(c, "esp32s2"), strings.HasPrefix(c, "esp32c2"):
		return false
	case strings.HasPrefix(c, "esp32"):
		return true
	default:
		return false
	}
}

// isSerialPortSelector reports whether p names a serial port: a /dev path
// or a Windows COM port.
func isSerialPortSelector(p string) bool {
	if strings.HasPrefix(p, "/dev/") {
		return true
	}
	u := strings.ToUpper(strings.TrimSuffix(strings.TrimPrefix(p, `\\.\`), ":"))
	if n := strings.TrimPrefix(u, "COM"); n != u && n != "" {
		_, err := strconv.Atoi(n)
		return err == nil
	}
	return false
}

func isJLinkProbeSelector(probe string) bool {
	p := strings.ToLower(strings.TrimSpace(probe))
	return p == "jlink" || strings.HasPrefix(p, "1366:")
}

// OpenOCDAdapterSerial extracts an OpenOCD USB serial number from a probe
// selector, ignoring bare "jlink" or "VID:PID" selectors while keeping the
// serial suffix of "VID:PID:SERIAL" or a plain serial string. A serial port
// (/dev/ttyACM0, COM5) names the USB device it belongs to, such as an
// ESP32's USB Serial/JTAG: its serial number, or "" when it has none.
func OpenOCDAdapterSerial(probe string) string {
	p := strings.TrimSpace(probe)
	if p == "" || strings.EqualFold(p, "jlink") {
		return ""
	}
	if isSerialPortSelector(p) {
		want := normalizeSerialPortPath(p)
		for _, port := range listSerialPorts() {
			if normalizeSerialPortPath(port.Name) == want {
				return port.SerialNumber
			}
		}
		return ""
	}
	parts := strings.Split(p, ":")
	switch len(parts) {
	case 1:
		return p
	case 2:
		return ""
	default:
		return strings.Join(parts[2:], ":")
	}
}

// DefaultOpenOCDInterfaceCfg returns the default OpenOCD adapter config for
// targetMeta / targetCfg when none is explicitly configured.
func DefaultOpenOCDInterfaceCfg(meta *elfimg.TargetMetadata, targetCfg string) string {
	return DefaultOpenOCDInterfaceCfgForProbe(meta, targetCfg, "")
}

// DefaultOpenOCDInterfaceCfgForProbe returns the default OpenOCD adapter
// config, selecting interface/jlink.cfg when probe names a SEGGER J-Link and
// avoiding interface/esp_usb_jtag.cfg on Espressif chips that use external
// JTAG (ESP32, ESP32-S2, ESP32-C2).
func DefaultOpenOCDInterfaceCfgForProbe(meta *elfimg.TargetMetadata, targetCfg, probe string) string {
	if isJLinkProbeSelector(probe) {
		return "interface/jlink.cfg"
	}
	chip := ""
	if meta != nil {
		chip = meta.Flash.ESPChip
		if chip == "" {
			chip = meta.CPU
		}
	}
	if chip == "" {
		base := strings.TrimSuffix(filepath.Base(strings.TrimSpace(targetCfg)), ".cfg")
		if strings.HasPrefix(strings.ToLower(base), "esp32") {
			chip = base
		}
	}
	if espHasBuiltinUSBJTAG(chip) {
		return "interface/esp_usb_jtag.cfg"
	}
	return "interface/cmsis-dap.cfg"
}

// ProbeRsSelector returns probe as probe-rs's --probe takes it,
// VID:PID[:SERIAL]. A serial port (/dev/ttyACM0, COM5) becomes the USB
// device it belongs to, such as an ESP32's USB Serial/JTAG; "" when it isn't
// a USB device that is attached. Other selectors pass through.
func ProbeRsSelector(probe string) string {
	p := strings.TrimSpace(probe)
	if !isSerialPortSelector(p) {
		return p
	}
	want := normalizeSerialPortPath(p)
	for _, port := range listSerialPorts() {
		if normalizeSerialPortPath(port.Name) != want || port.VID == "" || port.PID == "" {
			continue
		}
		if port.SerialNumber != "" {
			return port.VID + ":" + port.PID + ":" + port.SerialNumber
		}
		return port.VID + ":" + port.PID
	}
	return ""
}
