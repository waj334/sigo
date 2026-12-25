package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/debugger/cmsisdap"
	"pkg.si-go.dev/sigo/debugger/espjtag"
	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/jlink"
	"pkg.si-go.dev/sigo/debugger/middleware"
	"pkg.si-go.dev/sigo/debugger/openocd"
	"pkg.si-go.dev/sigo/debugger/probers"
	"pkg.si-go.dev/sigo/debugger/qemu"
	"pkg.si-go.dev/sigo/debugger/usbstub"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

type gdbFlagValues struct {
	buildFlagValues

	// privateImages debugs copies of the images, in the session's work
	// directory: another session's build of the same output (two boards
	// running the same firmware, under sigoc dap) then can't rewrite the
	// file GDB, QEMU and the symbol tables read.
	privateImages bool

	imagePath       string
	programmerName  string
	remoteAddr      string
	listenAddr      string
	probe           string
	deviceID        string
	device          string
	iface           string
	speed           int
	port            int
	gdbBin          string
	jlinkScript     string
	flashLoaders    []string
	chipDescription string
	flashBefore     bool
	forceStub       bool
	noGoroutines    bool
	enableRTT       bool
	serverOnly      bool
	// keep: a server-only session kept between debug sessions (sigoc
	// daemon): it needs a backend that programs through GDB's load, and
	// prints its address as a "SIGO-KEPT {json}" line.
	keep bool
	// lastImage: debug the image sigoc last programmed to the target,
	// without building or flashing.
	lastImage bool
	halt      bool
	dryRun    bool
	extraEx   []string
}

var (
	gdbOpts gdbFlagValues

	gdbCmd = &cobra.Command{
		Use:     "gdb [flags] [target.yaml] [package | image.elf]",
		Aliases: []string{"debug"},
		Short:   "Launch a unified GDB RSP server/forwarder and attach GDB with SiGo runtime support",
		Long: `Build (with debug symbols enabled) or load an existing ELF image, launch or
attach to the target's GDB server (J-Link, OpenOCD, probe-rs, QEMU, native
CMSIS-DAP v1/v2, native Espressif USB-JTAG, or built-in Cortex-M USB
DebugMonitor stub), run SiGo's goroutine-aware RSP middleware on --listen, and
attach GDB with gdb.py runtime pretty-printers preloaded.`,
		Run: func(cmd *cobra.Command, args []string) {
			if err := runGDBCommand(cmd, args); err != nil {
				fmt.Fprintf(os.Stderr, "GDB error: %v\n", err)
				os.Exit(1)
			}
		},
	}
)

func init() {
	bindGDBFlags(gdbCmd, &gdbOpts)
}

// bindGDBFlags binds 'sigoc gdb' flags to o; 'sigoc dap' parses launch
// arguments with them too.
func bindGDBFlags(cmd *cobra.Command, o *gdbFlagValues) {
	bindBuildFlags(cmd, &o.buildFlagValues)
	cmd.Flags().StringVar(&o.imagePath, "image", "", "prebuilt ELF image with DWARF debug info")
	cmd.Flags().StringVarP(&o.programmerName, "programmer", "p", "auto", "debug backend (auto, jlink, openocd, probe-rs, qemu, usb-stub, esp-usb-jtag, cmsis-dap)")
	cmd.Flags().StringVar(&o.remoteAddr, "remote", "", "attach RSP forwarder to an existing remote GDB server (host:port) without spawning locally")
	cmd.Flags().StringVar(&o.listenAddr, "listen", "", "bind address for sigoc's RSP frontend (default: 127.0.0.1:2331 for jlink, 127.0.0.1:3333 otherwise)")
	cmd.Flags().StringVarP(&o.deviceID, "device-id", "d", "", "target debug probe / device identifier (serial number or VID:PID)")
	cmd.Flags().StringVar(&o.probe, "probe", "", "probe selector (serial number or VID:PID)")
	cmd.Flags().StringVar(&o.device, "device", "", "override target device/chip name")
	cmd.Flags().StringVar(&o.iface, "interface", "", "debug interface (swd, jtag)")
	cmd.Flags().IntVar(&o.speed, "speed", 0, "interface clock speed in kHz")
	cmd.Flags().IntVar(&o.port, "port", 0, "GDB RSP frontend TCP port (shorthand for --listen 127.0.0.1:<port>)")
	cmd.Flags().StringVar(&o.gdbBin, "gdb", "", "GDB client executable (default: $GDB, gdb-multiarch, or arm-none-eabi-gdb)")
	cmd.Flags().StringVar(&o.jlinkScript, "jlink-script", "", "J-Link script file (.jlinkscript)")
	cmd.Flags().StringArrayVar(&o.flashLoaders, "flash-loader", nil, "CMSIS .FLM external flash loader path[@base[:size]] (repeatable)")
	cmd.Flags().StringVar(&o.chipDescription, "chip-description", "", "probe-rs target description YAML file")
	cmd.Flags().BoolVar(&o.flashBefore, "flash", false, "flash firmware to target before starting GDB session")
	cmd.Flags().BoolVar(&o.forceStub, "stub", false, "include -tags gdbstub when building firmware")
	cmd.Flags().BoolVar(&o.noGoroutines, "no-goroutines", false, "disable SiGo goroutine thread middleware (raw RSP passthrough)")
	cmd.Flags().BoolVar(&o.enableRTT, "rtt", false, "stream SEGGER J-Link RTT output to stdout in --server-only mode")
	cmd.Flags().BoolVar(&o.serverOnly, "server-only", false, "start the GDB RSP server and wait without launching a GDB client")
	cmd.Flags().BoolVar(&o.keep, "keep", false, "with --server-only: a server sigoc daemon keeps between debug sessions")
	_ = cmd.Flags().MarkHidden("keep")
	cmd.Flags().BoolVar(&o.lastImage, "last-image", false, "attach to what the board runs: debug the image sigoc last programmed to the target (flash, or a debug launch), without building or flashing")
	cmd.Flags().BoolVar(&o.halt, "halt", true, "halt target at entry/attach")
	cmd.Flags().BoolVar(&o.dryRun, "dry-run", false, "print planned GDB server and client commands without executing")
	cmd.Flags().StringArrayVar(&o.extraEx, "ex", nil, "additional GDB command to execute on attach (repeatable)")
}

func normalizeGDBBackendName(name string) string {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "auto":
		return "auto"
	case "probers", "probe_rs":
		return "probe-rs"
	case "usbstub", "usb_stub":
		return "usb-stub"
	case "espjtag", "esp_usb_jtag", "esp-jtag":
		return "esp-usb-jtag"
	case "cmsis_dap", "cmsisdap", "daplink":
		return "cmsis-dap"
	default:
		return strings.ToLower(strings.TrimSpace(name))
	}
}

func isGDBCapableBackend(name string) bool {
	switch normalizeGDBBackendName(name) {
	case "jlink", "openocd", "probe-rs", "qemu", "usb-stub", "esp-usb-jtag", "cmsis-dap":
		return true
	default:
		return false
	}
}

func findGDBClient(explicit string, meta *elfimg.TargetMetadata) (string, error) {
	if explicit != "" {
		return exec.LookPath(explicit)
	}
	if envGDB := os.Getenv("GDB"); envGDB != "" {
		return exec.LookPath(envGDB)
	}
	candidates := []string{"gdb-multiarch", "arm-none-eabi-gdb", "gdb"}
	if meta != nil && strings.HasPrefix(strings.ToLower(meta.Arch), "riscv") {
		candidates = []string{"gdb-multiarch", "riscv32-esp-elf-gdb", "riscv32-unknown-elf-gdb", "riscv64-unknown-elf-gdb", "gdb"}
	}
	if meta != nil && strings.EqualFold(meta.Arch, "xtensa") {
		// Xtensa GDB builds are configured per core; Espressif ships one per
		// chip and a combined xtensa-esp-elf-gdb. Prefer the target chip's own
		// GDB first so core registers (e.g. FPUless ESP32-S2 vs ESP32-S3) match.
		candidates = []string{"xtensa-esp32s3-elf-gdb", "xtensa-esp32s2-elf-gdb", "xtensa-esp32-elf-gdb", "xtensa-esp-elf-gdb", "gdb-multiarch"}
		chip := strings.ToLower(strings.TrimSpace(meta.Flash.ESPChip))
		if chip == "" {
			chip = strings.ToLower(strings.TrimSpace(meta.CPU))
		}
		if strings.HasPrefix(chip, "esp32") {
			preferred := "xtensa-" + chip + "-elf-gdb"
			ordered := []string{preferred}
			for _, c := range candidates {
				if c != preferred {
					ordered = append(ordered, c)
				}
			}
			candidates = ordered
		}
	}
	for _, cand := range candidates {
		if p, err := exec.LookPath(cand); err == nil {
			return p, nil
		}
	}
	return "", errors.New("no GDB client found on PATH (install gdb-multiarch, or pass --gdb)")
}

func selectDebugBackend(requested string, meta *elfimg.TargetMetadata, env map[string]string, remoteAddr string, dryRun bool) (string, string, error) {
	req := normalizeGDBBackendName(requested)

	// When attaching to --remote <host:port>, no local GDB server binary is required.
	if remoteAddr != "" {
		if req == "auto" {
			if _, portStr, err := net.SplitHostPort(remoteAddr); err == nil && portStr == "2331" {
				return "jlink", "", nil
			}
			if meta != nil && strings.EqualFold(meta.Flash.DefaultProgrammer, "qemu") {
				return "qemu", "", nil
			}
			return "remote", "", nil
		}
		switch req {
		case "jlink", "openocd", "probe-rs", "qemu", "usb-stub", "esp-usb-jtag", "cmsis-dap":
			return req, "", nil
		default:
			return "", "", fmt.Errorf("unsupported --remote GDB backend %q (expected jlink, openocd, probe-rs, qemu, usb-stub, esp-usb-jtag, or cmsis-dap)", req)
		}
	}

	if dryRun && req != "auto" {
		switch req {
		case "usb-stub":
			if err := validateUSBStubTarget(meta); err != nil {
				return "", "", err
			}
			return "usb-stub", "", nil
		case "esp-usb-jtag":
			if err := validateESPUSBJTAGTarget(meta); err != nil {
				return "", "", err
			}
			return "esp-usb-jtag", "", nil
		case "cmsis-dap":
			if err := validateCMSISDAPTarget(meta); err != nil {
				return "", "", err
			}
			return "cmsis-dap", "", nil
		case "jlink":
			if bin, ok := programmer.FindJLinkGDBServer(env); ok {
				return "jlink", bin, nil
			}
			return "jlink", "JLinkGDBServerCLExe", nil
		case "openocd":
			if bin, avail := programmer.OpenOCDForTarget(meta, env); avail {
				return "openocd", bin, nil
			}
			return "openocd", "openocd", nil
		case "probe-rs":
			if isXtensaTarget(meta) {
				return "", "", fmt.Errorf("probe-rs's GDB server doesn't support Xtensa (target %q): debug with '-p openocd'", meta.CPU)
			}
			if drv, ok := programmer.LookupDriver("probe-rs"); ok {
				if bin, avail := drv.Available(env); avail {
					return "probe-rs", bin, nil
				}
			}
			return "probe-rs", "probe-rs", nil
		case "qemu":
			binName := qemu.BinaryNameForTarget(meta, env)
			if p, err := exec.LookPath(binName); err == nil {
				return "qemu", p, nil
			}
			return "qemu", binName, nil
		default:
			return "", "", fmt.Errorf("unsupported GDB backend %q (expected jlink, openocd, probe-rs, qemu, usb-stub, esp-usb-jtag, or cmsis-dap)", req)
		}
	}

	candidates := []string{req}
	if req == "auto" {
		if meta != nil && strings.EqualFold(meta.Flash.DefaultProgrammer, "qemu") {
			candidates = []string{"qemu"}
		} else if meta != nil && normalizeGDBBackendName(meta.Flash.DefaultProgrammer) == "usb-stub" {
			candidates = []string{"usb-stub"}
		} else if meta != nil && normalizeGDBBackendName(meta.Flash.DefaultProgrammer) == "esp-usb-jtag" {
			candidates = []string{"esp-usb-jtag"}
		} else if meta != nil && normalizeGDBBackendName(meta.Flash.DefaultProgrammer) == "cmsis-dap" {
			candidates = []string{"cmsis-dap"}
		} else if isEspressifRISCVTarget(meta) {
			candidates = []string{"esp-usb-jtag", "openocd", "probe-rs", "jlink", "qemu"}
		} else {
			candidates = []string{"jlink", "probe-rs", "openocd", "cmsis-dap", "qemu"}
		}
	}

	for _, c := range candidates {
		switch c {
		case "usb-stub":
			if err := validateUSBStubTarget(meta); err != nil {
				return "", "", err
			}
			return "usb-stub", "", nil
		case "esp-usb-jtag":
			if err := validateESPUSBJTAGTarget(meta); err != nil {
				if req == "auto" {
					continue
				}
				return "", "", err
			}
			if req == "auto" && !espjtag.HasConnectedDevice() {
				continue
			}
			return "esp-usb-jtag", "", nil
		case "cmsis-dap":
			if err := validateCMSISDAPTarget(meta); err != nil {
				if req == "auto" {
					continue
				}
				return "", "", err
			}
			if req == "auto" && !cmsisdap.HasConnectedProbe() {
				continue
			}
			return "cmsis-dap", "", nil
		case "jlink":
			if bin, ok := programmer.FindJLinkGDBServer(env); ok {
				if req != "auto" || (meta != nil && meta.Flash.JLinkDevice != "") {
					return "jlink", bin, nil
				}
			}
		case "probe-rs":
			if isXtensaTarget(meta) {
				if req == "auto" {
					continue
				}
				return "", "", fmt.Errorf("probe-rs's GDB server doesn't support Xtensa (target %q): debug with '-p openocd'", meta.CPU)
			}
			if drv, ok := programmer.LookupDriver("probe-rs"); ok {
				if bin, avail := drv.Available(env); avail {
					if req != "auto" || (meta != nil && meta.Flash.ProbeRsChip != "") {
						return "probe-rs", bin, nil
					}
				}
			}
		case "openocd":
			if bin, avail := programmer.OpenOCDForTarget(meta, env); avail {
				if req != "auto" || (meta != nil && meta.Flash.OpenOCDTarget != "") {
					return "openocd", bin, nil
				}
			}
		case "qemu":
			if p, err := exec.LookPath(qemu.BinaryNameForTarget(meta, env)); err == nil {
				if req != "auto" || (meta != nil && meta.Flash.QEMUMachine != "") {
					return "qemu", p, nil
				}
			}
		default:
			return "", "", fmt.Errorf("unsupported GDB backend %q (expected jlink, openocd, probe-rs, qemu, usb-stub, esp-usb-jtag, or cmsis-dap)", c)
		}
	}
	return "", "", errors.New("no compatible GDB server found on PATH (install JLinkGDBServerCLExe, probe-rs, openocd, or qemu-system-arm, or pass -p usb-stub / -p esp-usb-jtag / -p cmsis-dap / --remote)")
}

// flashSpecFromYAML returns the probe and debug settings a target.yaml flash
// section overrides, to merge over the chip's defaults.
func flashSpecFromYAML(f programmer.FlashYAMLConfig) elfimg.FlashSpec {
	return elfimg.FlashSpec{
		DefaultProgrammer: f.Programmer,
		DebugInterface:    f.Interface,
		DefaultSpeedKHz:   f.Speed,
		JLinkDevice:       f.JLink.Device,
		JLinkCore:         f.JLink.Core,
		JLinkVendor:       f.JLink.Vendor,
		ProbeRsChip:       f.ProbeRs.Chip,
		OpenOCDInterface:  f.OpenOCD.Interface,
		OpenOCDTarget:     f.OpenOCD.Target,
		DFUVidPid:         f.DFU.VidPid,
		UF2FamilyID:       f.UF2.FamilyID,
		QEMUMachine:       f.QEMU.Machine,
		QEMUCPU:           f.QEMU.CPU,
	}
}

// gdbBackendInfo is one debug backend as 'sigoc ide info' reports it.
type gdbBackendInfo struct {
	Name string `json:"name"`
	// Configured reports that the target names what the backend needs (a
	// J-Link device, probe-rs chip, OpenOCD target or QEMU machine), or that
	// the target supports the built-in backend at all. 'sigoc gdb' only
	// picks configured backends on its own.
	Configured bool `json:"configured"`
	// Installed reports that the backend's server program is on this host.
	// Built-in backends (usb-stub, esp-usb-jtag, cmsis-dap) are always
	// installed.
	Installed bool `json:"installed"`
}

// gdbBackendSupport reports, for every 'sigoc gdb' backend, whether the target
// is set up for it and whether its server is installed, in the order 'sigoc
// gdb -p auto' tries them. It doesn't probe for connected hardware.
func gdbBackendSupport(meta *elfimg.TargetMetadata, env map[string]string) []gdbBackendInfo {
	order := []string{"jlink", "probe-rs", "openocd", "cmsis-dap", "qemu", "esp-usb-jtag", "usb-stub"}
	if isEspressifRISCVTarget(meta) {
		order = []string{"esp-usb-jtag", "openocd", "probe-rs", "jlink", "qemu", "cmsis-dap", "usb-stub"}
	}
	installed := func(driver string) bool {
		if drv, ok := programmer.LookupDriver(driver); ok {
			_, avail := drv.Available(env)
			return avail
		}
		return false
	}
	var out []gdbBackendInfo
	for _, name := range order {
		b := gdbBackendInfo{Name: name}
		switch name {
		case "jlink":
			b.Configured = meta != nil && meta.Flash.JLinkDevice != ""
			_, b.Installed = programmer.FindJLinkGDBServer(env)
		case "probe-rs":
			b.Configured = meta != nil && meta.Flash.ProbeRsChip != "" && !isXtensaTarget(meta)
			b.Installed = installed("probe-rs")
		case "openocd":
			b.Configured = meta != nil && meta.Flash.OpenOCDTarget != ""
			b.Installed = installed("openocd")
		case "qemu":
			b.Configured = meta != nil && meta.Flash.QEMUMachine != ""
			_, err := exec.LookPath(qemu.BinaryNameForTarget(meta, env))
			b.Installed = err == nil
		case "cmsis-dap":
			b.Configured = meta != nil && validateCMSISDAPTarget(meta) == nil
			b.Installed = true
		case "esp-usb-jtag":
			b.Configured = isEspressifRISCVTarget(meta)
			b.Installed = true
		case "usb-stub":
			b.Configured = meta != nil && validateUSBStubTarget(meta) == nil
			b.Installed = true
		}
		out = append(out, b)
	}
	return out
}

// isXtensaTarget reports whether meta is an Xtensa target (ESP32, -S2, -S3).
func isXtensaTarget(meta *elfimg.TargetMetadata) bool {
	return meta != nil && strings.EqualFold(strings.TrimSpace(meta.Arch), "xtensa")
}

func isEspressifRISCVTarget(meta *elfimg.TargetMetadata) bool {
	if meta == nil || !strings.HasPrefix(strings.ToLower(strings.TrimSpace(meta.Arch)), "riscv") {
		return false
	}
	chip := strings.ToLower(strings.TrimSpace(meta.Flash.ESPChip))
	if chip == "" {
		chip = strings.ToLower(strings.TrimSpace(meta.CPU))
	}
	return strings.HasPrefix(chip, "esp32")
}

func validateESPUSBJTAGTarget(meta *elfimg.TargetMetadata) error {
	if meta == nil {
		return nil
	}
	arch := strings.ToLower(strings.TrimSpace(meta.Arch))
	if arch == "xtensa" {
		return fmt.Errorf(
			"esp-usb-jtag supports RISC-V Espressif targets (ESP32-C3/C6/H2); target %q uses Xtensa — use '-p openocd' instead",
			meta.CPU,
		)
	}
	if arch != "" && !strings.HasPrefix(arch, "riscv") {
		return fmt.Errorf(
			"esp-usb-jtag requires a RISC-V Espressif target (ESP32-C3/C6/H2); target architecture is %q",
			meta.Arch,
		)
	}
	return nil
}

func validateCMSISDAPTarget(meta *elfimg.TargetMetadata) error {
	if meta == nil {
		return nil
	}
	arch := strings.ToLower(strings.TrimSpace(meta.Arch))
	switch arch {
	case "", "arm", "thumb", "thumb2", "armv6m", "armv7m", "armv7em", "armv8m":
		return nil
	default:
		return fmt.Errorf(
			"cmsis-dap supports ARM Cortex-M targets (SWD/CoreSight); target architecture is %q",
			meta.Arch,
		)
	}
}

func validateUSBStubTarget(meta *elfimg.TargetMetadata) error {
	if meta == nil {
		return nil
	}
	arch := strings.ToLower(strings.TrimSpace(meta.Arch))
	cpu := strings.ToLower(strings.TrimSpace(meta.CPU))
	switch cpu {
	case "cortex-m0", "cortex-m0plus", "cortex-m0+", "cortex-m1", "cortex-m23", "rp2040", "atsamd21":
		return fmt.Errorf(
			"usb-stub requires ARMv7-M / ARMv8-M Mainline DebugMonitor hardware (Cortex-M3/M4/M7/M33); target CPU %q does not implement DebugMonitor",
			meta.CPU,
		)
	}
	if arch != "" && arch != "thumb2" && arch != "arm" {
		if arch == "thumb" || arch == "armv6m" {
			return fmt.Errorf(
				"usb-stub requires ARMv7-M / ARMv8-M Mainline DebugMonitor hardware (Cortex-M3/M4/M7/M33); target %q (%s) does not implement DebugMonitor",
				meta.CPU, meta.Arch,
			)
		}
		return fmt.Errorf(
			"usb-stub requires an ARM Cortex-M3/M4/M7/M33/M55/M85 target with DebugMonitor support (target architecture is %q)",
			meta.Arch,
		)
	}
	return nil
}

func resolveFrontendListenAddr(explicitListen string, explicitPort int, backend string, remoteAddr string, serverOnly bool) string {
	if s := strings.TrimSpace(explicitListen); s != "" {
		if strings.HasPrefix(s, ":") {
			return "127.0.0.1" + s
		}
		if _, _, err := net.SplitHostPort(s); err != nil && isAllDigitsStr(s) {
			return "127.0.0.1:" + s
		}
		return s
	}
	if explicitPort > 0 {
		return fmt.Sprintf("127.0.0.1:%d", explicitPort)
	}

	defaultPort := 3333
	if backend == "jlink" {
		defaultPort = 2331
	}

	// Avoid colliding with --remote when --remote is already bound to loopback on
	// the same default port (e.g. `sigoc gdb -p jlink --remote 127.0.0.1:2331`).
	if remoteAddr != "" && isSameLoopbackPort(remoteAddr, defaultPort) {
		if !serverOnly {
			return "127.0.0.1:0"
		}
		if defaultPort == 2331 {
			defaultPort = 3333
		} else {
			defaultPort = 3334
		}
	}
	return fmt.Sprintf("127.0.0.1:%d", defaultPort)
}

func isSameLoopbackPort(addr string, port int) bool {
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	p, err := strconv.Atoi(portStr)
	if err != nil || p != port {
		return false
	}
	if host == "" || strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && (ip.IsLoopback() || ip.IsUnspecified())
}

func isAllDigitsStr(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// gdbSession is a debug session prepared by prepareGDBSession: the image
// built (and flashed), and the backend chosen, its server not started yet.
type gdbSession struct {
	env        builder.Env
	elfPath    string
	backend    string
	targetMeta *elfimg.TargetMetadata
	spawner    forward.Spawner
	remoteAddr string
	listenAddr string
	// cpu is the target CPU, and packageDir and tags what to find its chip
	// definition with (FindPlatformTD).
	cpu        string
	packageDir string
	tags       []string
	// cfg is the debugged core's target configuration, if there is one.
	cfg *programmer.TargetConfigFile
	// images are the firmware's images: the debugged one first, then the
	// other cores' of a multi-core target.
	images []sessionImage
	// load: the image is programmed through the GDB server (GDB's load)
	// once attached, as --flash asked with --remote.
	load bool
	// loadReason says why the backend can't program the target through
	// GDB's load; empty if it can.
	loadReason string
	// cleanup removes the session's work directory.
	cleanup func()
}

// gdbLoadReason says why a session can't program its target through the
// GDB server (GDB's load), or "" if it can: OpenOCD and J-Link program
// flash through their servers; an ESP32's app image, every core's image of
// a multi-core target (debugged without --core), and external flash need
// the programmer.
func gdbLoadReason(backend string, meta *elfimg.TargetMetadata, otherCores, loaders int) string {
	switch normalizeGDBBackendName(backend) {
	case "openocd", "jlink":
	default:
		return fmt.Sprintf("the %s backend doesn't program flash through GDB", backend)
	}
	switch {
	case meta != nil && meta.Flash.ESPChip != "":
		return "an ESP32's app image is written by its own programmer"
	case otherCores > 0:
		return "a multi-core target is programmed with every core's image (debug one core with --core)"
	case loaders > 0:
		return "external flash is programmed with flash loaders"
	}
	return ""
}

// prepareGDBSession does what 'sigoc gdb' does before starting its RSP
// server: resolve the target, build with debug information (or take an
// image), flash if asked, and set up the backend's server. o holds the
// flags parsed by cmd.
func prepareGDBSession(ctx context.Context, cmd *cobra.Command, args []string, o *gdbFlagValues) (*gdbSession, error) {

	env, err := builder.Environment()
	if err != nil {
		return nil, err
	}

	yamlPath, remainingArgs, err := extractYAMLArg(&o.buildFlagValues, args)
	if err != nil {
		return nil, err
	}
	rawCfg, err := loadOptionalTargetYAML(yamlPath, remainingArgs)
	if err != nil {
		return nil, err
	}

	cfg := rawCfg
	var extraCores []*programmer.TargetConfigFile
	if rawCfg != nil && rawCfg.IsMultiCore() {
		cores, cErr := rawCfg.ExpandCores(o.coreName)
		if cErr != nil {
			return nil, cErr
		}
		if len(cores) > 0 {
			cfg = cores[0]
			if len(cores) > 1 {
				extraCores = cores[1:]
			}
		}
	}

	workDir, err := os.MkdirTemp("", "sigo-gdb-*")
	if err != nil {
		return nil, err
	}
	cleanup := func() {
		if !o.keepWorkDir {
			_ = os.RemoveAll(workDir)
		}
	}
	ok := false
	defer func() {
		if !ok {
			cleanup()
		}
	}()

	useStubTag := o.forceStub || normalizeGDBBackendName(o.programmerName) == "usb-stub"

	elfPath := o.imagePath
	if elfPath == "" && len(remainingArgs) == 1 && isELFFileArg(remainingArgs[0]) {
		elfPath = remainingArgs[0]
	}
	if elfPath == "" && len(remainingArgs) == 0 && cfg != nil && cfg.Flash.Image != "" && isELFFileArg(cfg.ResolvePath(cfg.Flash.Image)) {
		elfPath = cfg.ResolvePath(cfg.Flash.Image)
	}

	if o.lastImage {
		o.flashBefore = false
		if elfPath == "" {
			if elfPath, err = lastProgrammed(cfg); err != nil {
				return nil, err
			}
		}
	}

	var secondaryELFs []string
	// A kept server (sigoc daemon) needs only the target, which the CPU
	// names: building would cost as long as the session's own build.
	noImage := o.keep && elfPath == "" && cfg != nil && cfg.CPU != ""
	if elfPath == "" && !noImage {
		buildOptions, bErr := resolveBuildOptions(cmd, &o.buildFlagValues, remainingArgs, cfg, env)
		if bErr != nil {
			return nil, bErr
		}
		if useStubTag && !slices.Contains(buildOptions.BuildTags, "gdbstub") {
			buildOptions.BuildTags = append(buildOptions.BuildTags, "gdbstub")
		}
		// Force DWARF debug info on unless explicitly disabled with --debug=false.
		if !cmd.Flags().Changed("debug") {
			buildOptions.GenerateDebugInfo = true
		}
		if !cmd.Flags().Changed("output") && (cfg == nil || cfg.Output == "") {
			buildOptions.Output = filepath.Join(workDir, "firmware.elf")
		} else if info, statErr := os.Stat(buildOptions.Output); statErr == nil && info.IsDir() {
			buildOptions.Output = filepath.Join(buildOptions.Output, "firmware.elf")
		}
		if err := builder.BuildPackages(ctx, buildOptions); err != nil {
			return nil, err
		}
		elfPath = buildOptions.Output

		// Build secondary AMP cores when running a multi-core QEMU target without --core.
		for _, secCfg := range extraCores {
			if secCfg.Flash.Image != "" {
				secondaryELFs = append(secondaryELFs, secCfg.ResolvePath(secCfg.Flash.Image))
				continue
			}
			secOpts, sErr := resolveBuildOptions(cmd, &o.buildFlagValues, nil, secCfg, env)
			if sErr != nil {
				return nil, sErr
			}
			if !cmd.Flags().Changed("debug") {
				secOpts.GenerateDebugInfo = true
			}
			if secCfg.Output == "" {
				secOpts.Output = filepath.Join(workDir, secCfg.Name+".elf")
			}
			if err := builder.BuildPackages(ctx, secOpts); err != nil {
				return nil, fmt.Errorf("building core %s: %w", secCfg.Name, err)
			}
			secondaryELFs = append(secondaryELFs, secOpts.Output)
		}
	}

	if o.privateImages {
		if elfPath, err = privateImage(workDir, "debug", elfPath); err != nil {
			return nil, err
		}
		for i, p := range secondaryELFs {
			if secondaryELFs[i], err = privateImage(workDir, fmt.Sprintf("core%d", i+1), p); err != nil {
				return nil, err
			}
		}
	}

	var targetMeta *elfimg.TargetMetadata
	if !noImage {
		if targetMeta, err = elfimg.ReadTargetMetadata(elfPath); err != nil {
			return nil, err
		}
	}
	effectiveCPU := o.cpu
	if !cmd.Flags().Changed("cpu") && effectiveCPU == "" && cfg != nil && cfg.CPU != "" {
		effectiveCPU = cfg.CPU
	}
	if targetMeta == nil && effectiveCPU != "" {
		modDir := ""
		if cfg != nil && cfg.FallbackDir != "" {
			modDir = cfg.FallbackDir
		}
		floatMode := o.float
		if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
			floatMode = cfg.Float
		}
		if resolved, rErr := builder.ResolveTargetMetadata(ctx, modDir, ".", effectiveCPU, floatMode, nil, env); rErr == nil {
			targetMeta = resolved
		}
	}
	if cfg != nil && targetMeta != nil {
		targetMeta.Flash = targetMeta.Flash.Merge(flashSpecFromYAML(cfg.Flash))
	}

	requestedBackend := o.programmerName
	if !cmd.Flags().Changed("programmer") && cfg != nil && isGDBCapableBackend(cfg.Flash.Programmer) {
		requestedBackend = cfg.Flash.Programmer
	}

	remoteAddr := strings.TrimSpace(o.remoteAddr)
	backend, serverBin, err := selectDebugBackend(requestedBackend, targetMeta, env, remoteAddr, o.dryRun)
	if err != nil {
		return nil, err
	}

	listenAddr := resolveFrontendListenAddr(o.listenAddr, o.port, backend, remoteAddr, o.serverOnly)

	// Load CMSIS .FLM flash loaders from target.yaml and --flash-loader flags.
	var loaders []flm.Loader
	if cfg != nil {
		for _, lcfg := range cfg.Flash.Loaders {
			ldrPath := cfg.ResolvePath(lcfg.Path)
			ldr, lErr := flm.ParseFile(ldrPath)
			if lErr != nil {
				return nil, lErr
			}
			if lcfg.Name != "" {
				ldr.Name = lcfg.Name
			}
			if lcfg.Base != nil {
				ldr.BaseAddr = *lcfg.Base
			}
			if lcfg.Size != nil {
				ldr.Size = *lcfg.Size
			}
			if lcfg.AlwaysPresent != nil {
				ldr.AlwaysPresent = *lcfg.AlwaysPresent
			}
			loaders = append(loaders, ldr)
		}
	}
	for _, spec := range o.flashLoaders {
		ldr, lErr := flm.ParseSpec(spec)
		if lErr != nil {
			return nil, lErr
		}
		loaders = append(loaders, ldr)
	}

	iface := o.iface
	if iface == "" && cfg != nil && cfg.Flash.Interface != "" {
		iface = cfg.Flash.Interface
	}
	if iface == "" && targetMeta != nil && targetMeta.Flash.DebugInterface != "" {
		iface = targetMeta.Flash.DebugInterface
	}
	if iface == "" {
		iface = "swd"
	}

	speed := o.speed
	explicitSpeed := cmd.Flags().Changed("speed")
	if speed == 0 && cfg != nil && cfg.Flash.Speed > 0 {
		speed = cfg.Flash.Speed
		explicitSpeed = true
	}
	if speed == 0 && targetMeta != nil && targetMeta.Flash.DefaultSpeedKHz > 0 {
		speed = targetMeta.Flash.DefaultSpeedKHz
		explicitSpeed = true
	}
	if speed == 0 {
		speed = 4000
	}

	deviceID := o.deviceID
	if deviceID == "" && cfg != nil && cfg.Flash.DeviceID != "" {
		deviceID = cfg.Flash.DeviceID
	}
	probe := o.probe
	if probe == "" && cfg != nil && cfg.Flash.Probe != "" {
		probe = cfg.Flash.Probe
	}

	var selectDeviceFn programmer.DeviceSelectorFunc
	if tuiEnabled() && !o.dryRun && remoteAddr == "" {
		selectDeviceFn = func(selCtx context.Context, drv string, cands []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
			chosen, sErr := tui.PromptDeviceSelection(selCtx, drv, cands)
			if sErr == nil && deviceID == "" && backend != "usb-stub" {
				deviceID = chosen.ID
			}
			return chosen, sErr
		}
	}

	loadReason := gdbLoadReason(backend, targetMeta, len(extraCores), len(loaders))
	if o.keep && (!o.serverOnly || remoteAddr != "") {
		return nil, errors.New("--keep is for a --server-only session that starts its server")
	}
	if o.keep && loadReason != "" {
		return nil, fmt.Errorf("not kept between sessions: %s", loadReason)
	}
	// With --remote, the server holds the probe: --flash programs through
	// it, with GDB's load once attached.
	load := false
	if o.flashBefore && backend != "qemu" && remoteAddr != "" {
		if loadReason != "" {
			return nil, fmt.Errorf("--flash with --remote programs through the GDB server, and %s", loadReason)
		}
		load = true
	}

	// Optional --flash step prior to starting the GDB server.
	if o.flashBefore && backend != "qemu" && remoteAddr == "" {
		flashProg := backend
		if backend == "usb-stub" || backend == "esp-usb-jtag" || backend == "cmsis-dap" {
			flashProg = "auto"
			if cfg != nil && cfg.Flash.Programmer != "" {
				flashProg = cfg.Flash.Programmer
			}
		}
		// An ESP32 is flashed with its own programmer (espserial), which
		// writes the app alone: OpenOCD and probe-rs write a whole image,
		// bootloader and partition table included, over the board's.
		if targetMeta != nil && targetMeta.Flash.ESPChip != "" && (backend == "openocd" || backend == "probe-rs" || backend == "jlink") {
			flashProg = "auto"
			if cfg != nil && cfg.Flash.Programmer != "" {
				flashProg = cfg.Flash.Programmer
			}
		}
		devOverride := o.device
		if devOverride == "" && cfg != nil && cfg.Flash.Device != "" {
			devOverride = cfg.Flash.Device
		}
		script := o.jlinkScript
		if script == "" && cfg != nil && cfg.Flash.JLink.Script != "" {
			script = cfg.ResolvePath(cfg.Flash.JLink.Script)
		}
		chipDesc := o.chipDescription
		if chipDesc == "" && cfg != nil && cfg.Flash.ProbeRs.ChipDescription != "" {
			chipDesc = cfg.ResolvePath(cfg.Flash.ProbeRs.ChipDescription)
		}
		// Without --core, a multi-core target gets every core's image, merged
		// as 'sigoc flash' does: programming only the debugged core's would
		// leave the others running stale code.
		flashImage := elfPath
		if len(secondaryELFs) > 0 && allELF(append([]string{elfPath}, secondaryELFs...)) {
			inputs := []elfimg.CombineInput{{Name: cfg.Name, Path: elfPath}}
			for i, sec := range secondaryELFs {
				inputs = append(inputs, elfimg.CombineInput{Name: extraCores[i].Name, Path: sec})
			}
			flashImage = filepath.Join(workDir, "combined.elf")
			if err := elfimg.CombineELF(flashImage, inputs); err != nil {
				return nil, err
			}
		}
		flashReq := &programmer.Request{
			Programmer: flashProg,
			Image: programmer.Image{
				Path:   flashImage,
				Format: elfimg.FormatELF,
			},
			Target:          targetMeta,
			Loaders:         loaders,
			DeviceOverride:  devOverride,
			Interface:       iface,
			SpeedKHz:        speed,
			Probe:           probe,
			DeviceID:        deviceID,
			SelectDevice:    selectDeviceFn,
			Verify:          true,
			Reset:           true,
			JLinkScript:     script,
			ChipDescription: chipDesc,
			DryRun:          o.dryRun,
			WorkDir:         filepath.Join(workDir, "flash"),
			Env:             env,
			Stdout:          os.Stdout,
			Stderr:          os.Stderr,
		}
		if cfg != nil {
			flashReq.OpenOCDConfig = cfg.Flash.OpenOCD
			flashReq.DFUConfig = cfg.Flash.DFU
		}
		_ = os.MkdirAll(flashReq.WorkDir, 0o755)
		if !o.dryRun {
			if flashImage != elfPath {
				fmt.Printf("Programming device (%s, every core)...\n", filepath.Base(flashImage))
			} else {
				fmt.Printf("Programming device (%s)...\n", filepath.Base(elfPath))
			}
		}
		if _, fErr := programHeld(ctx, flashReq); fErr != nil {
			return nil, fErr
		}
		if !o.dryRun {
			rememberProgrammed(cfg, elfPath)
			for i, sec := range secondaryELFs {
				if i < len(extraCores) {
					rememberProgrammed(extraCores[i], sec)
				}
			}
		}
		// Reuse any probe serial resolved during flash so we don't prompt twice
		// (except for usb-stub, where --flash talks to a DFU/UF2/HalfKay bootloader
		// whose USB VID:PID/serial differs from the booted application).
		if flashReq.Probe != "" && probe == "" && flashProg == backend {
			probe = flashReq.Probe
		}
	}

	var spawner forward.Spawner
	if remoteAddr == "" {
		var childLogOut io.Writer
		if o.serverOnly {
			childLogOut = os.Stderr
		}

		switch backend {
		case "jlink":
			dev := o.device
			if dev == "" && cfg != nil && cfg.Flash.Device != "" {
				dev = cfg.Flash.Device
			}
			if dev == "" && cfg != nil && cfg.Flash.JLink.Device != "" {
				dev = cfg.Flash.JLink.Device
			}
			script := o.jlinkScript
			if script == "" && cfg != nil && cfg.Flash.JLink.Script != "" {
				script = cfg.ResolvePath(cfg.Flash.JLink.Script)
			}
			var rttWriter io.Writer
			if o.enableRTT && o.serverOnly {
				rttWriter = os.Stdout
			}
			spawner = jlink.New(jlink.Config{
				Binary:       serverBin,
				Device:       dev,
				Target:       targetMeta,
				Interface:    iface,
				SpeedKHz:     speed,
				Probe:        probe,
				DeviceID:     deviceID,
				SelectDevice: selectDeviceFn,
				JLinkScript:  script,
				Loaders:      loaders,
				WorkDir:      workDir,
				Env:          env,
				LogWriter:    childLogOut,
				RTTWriter:    rttWriter,
			})

		case "openocd":
			var ocdIface, ocdTarget string
			var extraArgs []string
			if cfg != nil {
				ocdIface = cfg.Flash.OpenOCD.Interface
				ocdTarget = cfg.Flash.OpenOCD.Target
				extraArgs = cfg.Flash.OpenOCD.ExtraArgs
			}
			spawner = openocd.New(openocd.Config{
				Binary:         serverBin,
				InterfaceCfg:   ocdIface,
				TargetCfg:      ocdTarget,
				DeviceOverride: o.device,
				Target:         targetMeta,
				Interface:      iface,
				SpeedKHz:       speed,
				ExplicitSpeed:  explicitSpeed,
				Probe:          probe,
				DeviceID:       deviceID,
				SelectDevice:   selectDeviceFn,
				Loaders:        loaders,
				ExtraArgs:      extraArgs,
				Env:            env,
				LogWriter:      childLogOut,
			})

		case "probe-rs":
			chip := o.device
			if chip == "" && cfg != nil && cfg.Flash.ProbeRs.Chip != "" {
				chip = cfg.Flash.ProbeRs.Chip
			}
			chipDesc := o.chipDescription
			if chipDesc == "" && cfg != nil && cfg.Flash.ProbeRs.ChipDescription != "" {
				chipDesc = cfg.ResolvePath(cfg.Flash.ProbeRs.ChipDescription)
			}
			spawner = probers.New(probers.Config{
				Binary:          serverBin,
				Chip:            chip,
				ChipDescription: chipDesc,
				Target:          targetMeta,
				Interface:       iface,
				SpeedKHz:        speed,
				ExplicitSpeed:   explicitSpeed,
				Probe:           probe,
				DeviceID:        deviceID,
				SelectDevice:    selectDeviceFn,
				Env:             env,
				LogWriter:       childLogOut,
			})

		case "qemu":
			machine := o.device
			cpuOverride := ""
			var extraArgs []string
			if cfg != nil {
				if machine == "" {
					machine = cfg.Flash.QEMU.Machine
				}
				cpuOverride = cfg.Flash.QEMU.CPU
				extraArgs = cfg.Flash.QEMU.ExtraArgs
			}
			spawner = qemu.New(qemu.Config{
				Binary:        serverBin,
				Machine:       machine,
				CPU:           cpuOverride,
				ELFPath:       elfPath,
				SecondaryELFs: secondaryELFs,
				Target:        targetMeta,
				ExtraArgs:     extraArgs,
				Env:           env,
				LogWriter:     childLogOut,
			})

		case "usb-stub":
			spawner = usbstub.New(usbstub.Config{
				Target:       targetMeta,
				Probe:        o.probe,
				DeviceID:     o.deviceID,
				SelectDevice: selectDeviceFn,
				HaltOnAttach: o.halt,
				LogWriter:    childLogOut,
			})

		case "esp-usb-jtag":
			espSpeed := speed
			if !explicitSpeed {
				espSpeed = 5000
			}
			spawner = espjtag.New(espjtag.Config{
				Target:       targetMeta,
				Probe:        probe,
				DeviceID:     deviceID,
				SpeedKHz:     espSpeed,
				SelectDevice: selectDeviceFn,
				HaltOnAttach: o.halt,
				LogWriter:    childLogOut,
			})

		case "cmsis-dap":
			spawner = cmsisdap.New(cmsisdap.Config{
				Target:       targetMeta,
				Loaders:      loaders,
				Probe:        probe,
				DeviceID:     deviceID,
				SpeedKHz:     speed,
				SelectDevice: selectDeviceFn,
				HaltOnAttach: o.halt,
				LogWriter:    childLogOut,
			})
		}
	}
	ok = true
	return &gdbSession{
		env:        env,
		elfPath:    elfPath,
		backend:    backend,
		targetMeta: targetMeta,
		spawner:    spawner,
		remoteAddr: remoteAddr,
		listenAddr: listenAddr,
		cpu:        sessionCPU(targetMeta, effectiveCPU),
		packageDir: sessionPackageDir(cfg, remainingArgs),
		tags:       sessionTags(cmd, o, cfg),
		cfg:        cfg,
		images:     sessionImages(rawCfg, cfg, elfPath, extraCores, secondaryELFs),
		load:       load,
		loadReason: loadReason,
		cleanup:    cleanup,
	}, nil
}

// privateImage copies image into workDir/name/, keeping its file name,
// and returns the copy.
func privateImage(workDir, name, image string) (string, error) {
	dir := filepath.Join(workDir, name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	data, err := os.ReadFile(image)
	if err != nil {
		return "", err
	}
	out := filepath.Join(dir, filepath.Base(image))
	if err := os.WriteFile(out, data, 0o644); err != nil {
		return "", err
	}
	return out, nil
}

// sessionCPU is the CPU the image was built for, else the one asked for.
func sessionCPU(meta *elfimg.TargetMetadata, requested string) string {
	if meta != nil && meta.CPU != "" {
		return meta.CPU
	}
	return requested
}

// sessionPackageDir is the directory of the package being debugged: what
// 'sigoc build' would build, or with an image argument, the target.yaml's.
func sessionPackageDir(cfg *programmer.TargetConfigFile, args []string) string {
	var pkgArgs []string
	if len(args) == 1 && !isELFFileArg(args[0]) {
		pkgArgs = args
	}
	return peripheralsPackageDir(cfg, pkgArgs)
}

func sessionTags(cmd *cobra.Command, o *gdbFlagValues, cfg *programmer.TargetConfigFile) []string {
	if cmd.Flags().Changed("tags") {
		return strings.Split(o.tags, ",")
	}
	if cfg != nil {
		return cfg.Tags
	}
	return nil
}

func runGDBCommand(cmd *cobra.Command, args []string) error {
	ctx := context.Background()
	sess, err := prepareGDBSession(ctx, cmd, args, &gdbOpts)
	if err != nil {
		return err
	}
	defer sess.cleanup()
	env, elfPath, backend, targetMeta := sess.env, sess.elfPath, sess.backend, sess.targetMeta
	spawner, remoteAddr, listenAddr := sess.spawner, sess.remoteAddr, sess.listenAddr

	var gdbBin string
	if !gdbOpts.serverOnly {
		gdbBin, err = findGDBClient(gdbOpts.gdbBin, targetMeta)
		if err != nil {
			if gdbOpts.dryRun {
				gdbBin = "gdb-multiarch"
			} else {
				return err
			}
		}
	}

	buildGDBClientArgs := func(connectAddr string) []string {
		var clientArgs []string
		sigoRoot := env.Value("SIGOROOT")
		gdbPy := filepath.Join(sigoRoot, "gdb.py")
		if _, statErr := os.Stat(gdbPy); statErr == nil {
			clientArgs = append(clientArgs, "-iex", fmt.Sprintf("add-auto-load-safe-path %s", gdbPy))
			clientArgs = append(clientArgs, "-ex", fmt.Sprintf("source %s", gdbPy))
		}
		clientArgs = append(clientArgs, "-ex", fmt.Sprintf("target extended-remote %s", connectAddr))
		if sess.load {
			reset := gdbResetCommand(backend)
			clientArgs = append(clientArgs, "-ex", reset, "-ex", "load", "-ex", reset)
		}
		if gdbOpts.halt && backend == "jlink" {
			clientArgs = append(clientArgs, "-ex", "monitor halt")
		}
		for _, ex := range gdbOpts.extraEx {
			clientArgs = append(clientArgs, "-ex", ex)
		}
		clientArgs = append(clientArgs, elfPath)
		return clientArgs
	}

	if gdbOpts.dryRun {
		fmt.Printf("Backend:    %s\n", backend)
		if remoteAddr != "" {
			fmt.Printf("GDB Server: remote (%s)\n", remoteAddr)
		} else if spawner != nil {
			step, pErr := spawner.PlanCommand(0)
			if pErr != nil {
				return pErr
			}
			fmt.Printf("GDB Server: %s\n", step.String())
		}
		mwMode := "goroutine middleware"
		if gdbOpts.noGoroutines {
			mwMode = "raw passthrough"
		}
		fmt.Printf("RSP Listen: %s (%s)\n", listenAddr, mwMode)
		if !gdbOpts.serverOnly {
			previewConnect := listenAddr
			if strings.HasSuffix(previewConnect, ":0") {
				previewConnect = "127.0.0.1:<ephemeral>"
			}
			gdbArgs := buildGDBClientArgs(previewConnect)
			fmt.Printf("GDB Client: %s\n", (programmer.CommandStep{Binary: gdbBin, Args: gdbArgs}).String())
		}
		return nil
	}

	var handlerFactory func() forward.SessionHandler
	if gdbOpts.noGoroutines {
		handlerFactory = func() forward.SessionHandler {
			return forward.PassthroughHandler{}
		}
	} else {
		syms, sErr := middleware.LoadSymbols(elfPath)
		if sErr != nil {
			return sErr
		}
		resume := resumesOnDetach(backend)
		handlerFactory = func() forward.SessionHandler {
			h := middleware.NewHandler(syms)
			h.ResumeOnDetach = resume
			return h
		}
	}

	var logf func(string, ...any)
	if gdbOpts.serverOnly {
		logf = func(format string, a ...any) {
			fmt.Fprintf(os.Stderr, "[sigoc gdb] "+format+"\n", a...)
		}
	}

	srvCtx, srvCancel := context.WithCancel(ctx)
	defer srvCancel()

	if gdbOpts.serverOnly {
		sigCtx, stopSig := signal.NotifyContext(srvCtx, os.Interrupt, syscall.SIGTERM)
		defer stopSig()
		srvCtx = sigCtx
	}

	startupTimeout := 10 * time.Second
	if backend == "usb-stub" {
		startupTimeout = 15 * time.Second
	}

	srv, err := forward.Start(srvCtx, forward.Config{
		ListenAddr:          listenAddr,
		RemoteAddr:          remoteAddr,
		Spawner:             spawner,
		RespawnOnDisconnect: gdbOpts.serverOnly && remoteAddr == "",
		StartupTimeout:      startupTimeout,
		HandlerFactory:      handlerFactory,
		Logf:                logf,
	})
	if err != nil {
		return err
	}
	defer srv.Close()

	if gdbOpts.keep {
		kept, _ := json.Marshal(map[string]string{"addr": srv.ListenAddr(), "backend": backend})
		fmt.Printf("SIGO-KEPT %s\n", kept)
		return srv.Serve(srvCtx)
	}
	if gdbOpts.serverOnly {
		mwDesc := "goroutines enabled"
		if gdbOpts.noGoroutines {
			mwDesc = "no-goroutines"
		}
		fmt.Printf("SiGo GDB RSP server listening on %s (%s -> %s, %s)...\n",
			srv.ListenAddr(), backend, srv.UpstreamAddr(), mwDesc)
		return srv.Serve(srvCtx)
	}

	srvErrCh := make(chan error, 1)
	go func() {
		srvErrCh <- srv.Serve(srvCtx)
	}()

	// Absorb SIGINT in sigoc so interactive Ctrl-C goes only to the GDB client
	// process (which translates it into an RSP 0x03 interrupt packet).
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)

	gdbArgs := buildGDBClientArgs(srv.ClientConnectAddr())
	gdbClient := exec.Command(gdbBin, gdbArgs...)
	gdbClient.Stdin = os.Stdin
	gdbClient.Stdout = os.Stdout
	gdbClient.Stderr = os.Stderr
	runErr := gdbClient.Run()

	_ = srv.Close()
	<-srvErrCh
	return runErr
}

// sessionImage is one image of the debugged firmware.
type sessionImage struct {
	name string
	path string
	cfg  *programmer.TargetConfigFile
	// built is set for the images this session built or was given; the
	// others are the other cores' outputs from an earlier build.
	built bool
}

// sessionImages lists the firmware's images: the debugged core's, then the
// other cores' of a multi-core target. Those are the ones this session
// built to program them all, or, debugging one core (--core), the other
// cores' outputs on disk, if there are.
func sessionImages(rawCfg, cfg *programmer.TargetConfigFile, elfPath string, extraCores []*programmer.TargetConfigFile, secondaryELFs []string) []sessionImage {
	name := ""
	if cfg != nil && rawCfg != nil && rawCfg.IsMultiCore() {
		name = cfg.Name
	}
	images := []sessionImage{{name: name, path: elfPath, cfg: cfg, built: true}}
	if len(secondaryELFs) > 0 {
		for i, sec := range secondaryELFs {
			if i < len(extraCores) && isELFFileArg(sec) {
				images = append(images, sessionImage{name: extraCores[i].Name, path: sec, cfg: extraCores[i], built: true})
			}
		}
		return images
	}
	if rawCfg == nil || !rawCfg.IsMultiCore() {
		return images
	}
	cores, err := rawCfg.ExpandCores("")
	if err != nil {
		return images
	}
	for _, core := range cores {
		if cfg != nil && strings.EqualFold(core.Name, cfg.Name) {
			continue
		}
		path := ""
		switch {
		case core.Flash.Image != "" && isELFFileArg(core.ResolvePath(core.Flash.Image)):
			path = core.ResolvePath(core.Flash.Image)
		case core.Output != "" && isELFFileArg(core.ResolveOutputPath(core.Output)):
			path = core.ResolveOutputPath(core.Output)
		}
		if path != "" && fileExists(path) {
			images = append(images, sessionImage{name: core.Name, path: path, cfg: core})
		}
	}
	return images
}
