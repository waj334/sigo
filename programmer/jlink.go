package programmer

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// FindJLinkGDBServer locates JLinkGDBServerCLExe (or JLinkGDBServerCL.exe) on
// PATH or via JLINK_GDB_SERVER in env.
func FindJLinkGDBServer(env map[string]string) (string, bool) {
	if env != nil {
		if v := env["JLINK_GDB_SERVER"]; v != "" {
			p, err := lookPathWithEnv(v, env)
			return p, err == nil
		}
	}
	if v := os.Getenv("JLINK_GDB_SERVER"); v != "" {
		p, err := lookPathWithEnv(v, env)
		return p, err == nil
	}
	candidates := []string{"JLinkGDBServerCLExe", "JLinkGDBServerCL.exe", "JLinkGDBServer"}
	if runtime.GOOS == "windows" {
		candidates = []string{"JLinkGDBServerCL.exe", "JLinkGDBServerCLExe", "JLinkGDBServer.exe"}
	}
	for _, bin := range candidates {
		if p, err := lookPathWithEnv(bin, env); err == nil {
			return p, true
		}
	}
	return "", false
}

type jlinkDriver struct{}

func init() {
	registerDriver(&jlinkDriver{})
}

func (d *jlinkDriver) Name() string { return "jlink" }

func (d *jlinkDriver) binaryName(env map[string]string) string {
	if v := env["JLINK"]; v != "" {
		return v
	}
	if v := os.Getenv("JLINK"); v != "" {
		return v
	}
	if runtime.GOOS == "windows" {
		return "JLink.exe"
	}
	return "JLinkExe"
}

func (d *jlinkDriver) Available(env map[string]string) (string, bool) {
	bin := d.binaryName(env)
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *jlinkDriver) resolveDevice(req *Request) string {
	if req.DeviceOverride != "" {
		return req.DeviceOverride
	}
	dev := ""
	if req.Target != nil && req.Target.Flash.JLinkDevice != "" {
		dev = req.Target.Flash.JLinkDevice
	} else if req.Target != nil && req.Target.CPU != "" {
		dev = strings.ToUpper(req.Target.CPU)
	}
	// On dual-core STM32H74x/H75x, J-Link stages its internal flash loader RAMCode
	// in D1 AXI SRAM (0x24000000). Flashing Bank 2 via *_M4 leaves Cortex-M7 running
	// out of reset and clobbering 0x24000000 during RAMCode verification; routing
	// flash downloads through *_M7 halts Cortex-M7 and programs both flash banks cleanly
	// (while leaving Target.Flash.JLinkDevice as *_M4 for 'sigoc gdb --core cm4').
	up := strings.ToUpper(dev)
	if strings.HasPrefix(up, "STM32H7") && strings.HasSuffix(up, "_M4") {
		return dev[:len(dev)-3] + "_M7"
	}
	return dev
}

func (d *jlinkDriver) resolveCore(req *Request) string {
	if req.DeviceOverride == "" && req.Target != nil {
		up := strings.ToUpper(req.Target.Flash.JLinkDevice)
		if strings.HasPrefix(up, "STM32H7") && strings.HasSuffix(up, "_M4") {
			return "JLINK_CORE_CORTEX_M7"
		}
	}
	return ResolveJLinkCoreForTarget(req.Target)
}

// ResolveJLinkCoreForTarget maps TargetMetadata to a J-Link core constant for
// JLinkDevices.xml generation.
func ResolveJLinkCoreForTarget(target *elfimg.TargetMetadata) string {
	if target != nil && target.Flash.JLinkCore != "" {
		return target.Flash.JLinkCore
	}
	if target != nil {
		switch strings.ToLower(target.CPUType) {
		case "cortex-m7":
			return "JLINK_CORE_CORTEX_M7"
		case "cortex-m4":
			return "JLINK_CORE_CORTEX_M4"
		case "cortex-m33":
			return "JLINK_CORE_CORTEX_M33"
		case "cortex-m3":
			return "JLINK_CORE_CORTEX_M3"
		case "cortex-m0plus", "cortex-m0+":
			return "JLINK_CORE_CORTEX_M0"
		case "cortex-m0":
			return "JLINK_CORE_CORTEX_M0"
		case "rv32", "rv32i", "rv32im", "rv32imc", "rv32imac", "riscv", "riscv32":
			return "JLINK_CORE_RISCV"
		}
		if strings.HasPrefix(strings.ToLower(target.Arch), "riscv") {
			return "JLINK_CORE_RISCV"
		}
	}
	return "JLINK_CORE_CORTEX_M4"
}

func (d *jlinkDriver) resolveVendor(req *Request, device string) string {
	var target *elfimg.TargetMetadata
	if req != nil {
		target = req.Target
	}
	return ResolveJLinkVendorForTarget(target, device)
}

// ResolveJLinkVendorForTarget infers the J-Link vendor string for device.
func ResolveJLinkVendorForTarget(target *elfimg.TargetMetadata, device string) string {
	if target != nil && target.Flash.JLinkVendor != "" {
		return target.Flash.JLinkVendor
	}
	up := strings.ToUpper(device)
	switch {
	case strings.HasPrefix(up, "STM32"):
		return "ST"
	case strings.HasPrefix(up, "ATSAM"), strings.HasPrefix(up, "PIC"):
		return "Microchip"
	case strings.HasPrefix(up, "NRF"):
		return "Nordic Semi"
	case strings.HasPrefix(up, "RP2"):
		return "Raspberry Pi"
	case strings.HasPrefix(up, "ESP32"):
		return "Espressif"
	case strings.HasPrefix(up, "MIMXRT"):
		return "NXP"
	default:
		return "Generic"
	}
}

type jlinkXMLDatabase struct {
	XMLName xml.Name       `xml:"Database"`
	Device  jlinkXMLDevice `xml:"Device"`
}

type jlinkXMLDevice struct {
	ChipInfo   jlinkXMLChipInfo    `xml:"ChipInfo"`
	FlashBanks []jlinkXMLFlashBank `xml:"FlashBankInfo"`
}

type jlinkXMLChipInfo struct {
	Vendor          string `xml:"Vendor,attr"`
	Name            string `xml:"Name,attr"`
	Core            string `xml:"Core,attr"`
	JLinkScriptFile string `xml:"JLinkScriptFile,attr,omitempty"`
}

type jlinkXMLFlashBank struct {
	Name          string `xml:"Name,attr"`
	BaseAddr      string `xml:"BaseAddr,attr"`
	MaxSize       string `xml:"MaxSize,attr"`
	Loader        string `xml:"Loader,attr"`
	LoaderType    string `xml:"LoaderType,attr"`
	AlwaysPresent string `xml:"AlwaysPresent,attr"`
}

func (d *jlinkDriver) Plan(req *Request) (*Plan, error) {
	device := d.resolveDevice(req)
	if device == "" {
		return nil, errors.New("jlink programmer requires a device name (--device, --cpu, or target.yaml)")
	}

	bin := d.binaryName(req.Env)
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	plan := &Plan{
		Driver:     d.Name(),
		TargetDesc: device,
	}

	var cmdLines []string

	// Stage JLinkDevices.xml + .FLM loaders if external CMSIS flash loaders are configured.
	// Note: JLinkDevicesXMLPath expects JLinkDevices.xml directly inside devRoot.
	if len(req.Loaders) > 0 {
		devRoot, stagedXML, err := StageJLinkDevicesXML(
			req.WorkDir,
			device,
			d.resolveCore(req),
			d.resolveVendor(req, device),
			req.Loaders,
		)
		if err != nil {
			return nil, err
		}
		plan.StagedFiles = append(plan.StagedFiles, stagedXML)

		// Set JLinkDevicesXMLPath BEFORE "device <name>" so J-Link merges our custom FlashBankInfo!
		// Note: J-Link concatenates "JLinkDevices.xml" directly onto the path, so a trailing slash is required.
		cmdLines = append(cmdLines, fmt.Sprintf("exec JLinkDevicesXMLPath=%s/", filepath.ToSlash(devRoot)))
	}

	iface := "SWD"
	if strings.EqualFold(req.Interface, "jtag") {
		iface = "JTAG"
	}
	speed := req.SpeedKHz
	if speed <= 0 {
		speed = 4000
	}

	cmdLines = append(cmdLines,
		fmt.Sprintf("si %s", iface),
		fmt.Sprintf("speed %d", speed),
		fmt.Sprintf("device %s", device),
		"connect",
		"r",
		"h",
	)

	if req.EraseMode == EraseChip {
		// J-Link's erase skips external banks (QSPI, CFI) unless told
		// otherwise; with a loader configured, chip erase means all of them.
		if len(req.Loaders) > 0 {
			cmdLines = append(cmdLines, "exec EnableEraseAllFlashBanks")
		}
		cmdLines = append(cmdLines, "erase")
	}

	espChip := espChipForRequest(req)
	switch {
	case espChip != "" && req.Image.Format == elfimg.FormatELF:
		regions, espStaged, err := planESPStagedRegions(req, espChip)
		if err != nil {
			return nil, err
		}
		plan.StagedFiles = append(plan.StagedFiles, espStaged...)
		for _, r := range regions {
			cmdLines = append(cmdLines, fmt.Sprintf("loadbin \"%s\", 0x%08X", r.Path, r.Offset))
			if req.Verify {
				cmdLines = append(cmdLines, fmt.Sprintf("verifybin \"%s\", 0x%08X", r.Path, r.Offset))
			}
		}
	case req.Image.Format == elfimg.FormatELF || req.Image.Format == elfimg.FormatHex:
		absImg, err := filepath.Abs(req.Image.Path)
		if err != nil {
			absImg = req.Image.Path
		}
		if !req.Verify {
			cmdLines = append(cmdLines, "exec SetVerifyDownload=0")
		}
		cmdLines = append(cmdLines, fmt.Sprintf("loadfile \"%s\"", absImg))
	case req.Image.Format == elfimg.FormatBin:
		segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
		if err != nil {
			return nil, err
		}
		for i, seg := range req.Image.Segments {
			cmdLines = append(cmdLines, fmt.Sprintf("loadbin \"%s\", 0x%08X", segPaths[i], seg.Addr))
			if req.Verify {
				cmdLines = append(cmdLines, fmt.Sprintf("verifybin \"%s\", 0x%08X", segPaths[i], seg.Addr))
			}
		}
	case req.Image.Format == elfimg.FormatUF2:
		return nil, errors.New("jlink programmer does not accept .uf2 images directly; pass an .elf, .hex, or .bin image")
	}

	if req.Reset {
		cmdLines = append(cmdLines, "r", "g")
	}
	cmdLines = append(cmdLines, "q")

	scriptText := strings.Join(cmdLines, "\n") + "\n"
	cmdFilePath := filepath.Join(req.WorkDir, "commands.jlink")
	if err := os.WriteFile(cmdFilePath, []byte(scriptText), 0o644); err != nil {
		return nil, err
	}
	plan.StagedFiles = append(plan.StagedFiles, StagedFile{
		Description: "J-Link command script",
		Path:        cmdFilePath,
		Content:     scriptText,
	})

	var args []string
	if req.Probe != "" {
		args = append(args, "-SelectEmuBySN", req.Probe)
	}
	if req.JLinkScript != "" {
		absScript, err := filepath.Abs(req.JLinkScript)
		if err != nil {
			absScript = req.JLinkScript
		}
		args = append(args, "-JLinkScriptFile", absScript)
	}
	args = append(args,
		"-ExitOnError", "1",
		"-NoGui", "1",
		"-CommandFile", cmdFilePath,
	)

	plan.Steps = append(plan.Steps, CommandStep{
		Binary: bin,
		Args:   args,
	})
	return plan, nil
}

func (d *jlinkDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if espChip := espChipForRequest(req); espChip != "" && req.Image.Format == elfimg.FormatELF {
		if err := writeESPStagedRegions(req, espChip); err != nil {
			return fmt.Errorf("jlink: staging ESP image: %w", err)
		}
	}
	for _, step := range plan.Steps {
		var combined bytes.Buffer
		cmd := exec.CommandContext(ctx, step.Binary, step.Args...)
		cmd.Stdout = io.MultiWriter(req.Stdout, &combined)
		cmd.Stderr = io.MultiWriter(req.Stderr, &combined)
		err := cmd.Run()
		outStr := combined.String()
		if err != nil {
			return fmt.Errorf("J-Link failed: %w", err)
		}
		for _, marker := range []string{
			"Cannot connect to target",
			"FAILED to connect",
			"Error while programming flash",
			"Failed to download RAMCode",
			"Verification failed",
			"Unknown command line option",
		} {
			if strings.Contains(outStr, marker) {
				return fmt.Errorf("J-Link reported error: %s", marker)
			}
		}
	}
	return nil
}

// StageJLinkDevicesXML stages CMSIS .FLM flash loaders and generates a
// JLinkDevices.xml directory under workDir/jlink-devices for JLinkExe or
// JLinkGDBServerCLExe (-JLinkDevicesXMLPath <devRoot>/).
func StageJLinkDevicesXML(workDir, device, core, vendor string, loaders []flm.Loader) (string, StagedFile, error) {
	devRoot := filepath.Join(workDir, "jlink-devices")
	if err := os.MkdirAll(devRoot, 0o755); err != nil {
		return "", StagedFile{}, err
	}

	db := jlinkXMLDatabase{
		Device: jlinkXMLDevice{
			ChipInfo: jlinkXMLChipInfo{
				Vendor: vendor,
				Name:   device,
				Core:   core,
			},
		},
	}

	for _, ldr := range loaders {
		// Stage under the .FLM extension J-Link expects, whatever the
		// case of the source file's (sigoc builds loaders to any case).
		flmBase := strings.TrimSuffix(filepath.Base(ldr.Path), filepath.Ext(ldr.Path)) + ".FLM"
		dstFLM := filepath.Join(devRoot, flmBase)
		if err := stageFileOrCopy(ldr.Path, dstFLM); err != nil {
			return "", StagedFile{}, fmt.Errorf("staging .FLM loader %s: %w", ldr.Path, err)
		}
		always := "1"
		if !ldr.AlwaysPresent {
			always = "0"
		}
		db.Device.FlashBanks = append(db.Device.FlashBanks, jlinkXMLFlashBank{
			Name:          ldr.Name,
			BaseAddr:      fmt.Sprintf("0x%08X", ldr.BaseAddr),
			MaxSize:       fmt.Sprintf("0x%08X", ldr.Size),
			Loader:        flmBase,
			LoaderType:    "FLASH_ALGO_TYPE_CMSIS",
			AlwaysPresent: always,
		})
	}

	xmlBytes, err := xml.MarshalIndent(db, "", "  ")
	if err != nil {
		return "", StagedFile{}, err
	}
	xmlContent := xml.Header + string(xmlBytes) + "\n"
	xmlPath := filepath.Join(devRoot, "JLinkDevices.xml")
	if err := os.WriteFile(xmlPath, []byte(xmlContent), 0o644); err != nil {
		return "", StagedFile{}, err
	}
	return devRoot, StagedFile{
		Description: "JLinkDevices.xml",
		Path:        xmlPath,
		Content:     xmlContent,
	}, nil
}

func stageFileOrCopy(src, dst string) error {
	_ = os.Remove(dst)
	if err := os.Symlink(src, dst); err == nil {
		return nil
	}
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}
