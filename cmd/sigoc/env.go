package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/internal/version"
	"pkg.si-go.dev/sigo/programmer"
)

var (
	envJSON    bool
	doctorJSON bool

	envCmd = &cobra.Command{
		Use:   "env [var...]",
		Short: "Print SiGo compiler and toolchain environment information",
		Long:  "Print resolved SiGo environment variables and cross-compilation toolchain paths.",
		Run: func(cmd *cobra.Command, args []string) {
			env, err := builder.Environment()
			if err != nil {
				fmt.Fprintf(os.Stderr, "Toolchain error: %v\n", err)
				os.Exit(1)
			}
			if tc, tcErr := builder.FindToolchain(env); tcErr == nil {
				env["CC"] = tc.CC
				env["LD"] = tc.LD
				env["OBJCOPY"] = tc.ObjCopy
			}
			env["SIGO_VERSION"] = version.Short()

			// Exclude full PATH from default display unless explicitly requested.
			displayKeys := []string{
				"SIGO_VERSION",
				"SIGOROOT",
				"SIGOPATH",
				"SIGOCACHE",
				"GOTMPDIR",
				"GOROOT",
				"GOMODCACHE",
				"GOPROXY",
				"CC",
				"LD",
				"OBJCOPY",
			}

			if len(args) > 0 {
				if envJSON {
					subset := make(map[string]string, len(args))
					for _, k := range args {
						subset[k] = env.Value(k)
					}
					enc := json.NewEncoder(os.Stdout)
					enc.SetIndent("", "  ")
					_ = enc.Encode(subset)
					return
				}
				for _, k := range args {
					fmt.Println(env.Value(k))
				}
				return
			}

			if envJSON {
				out := make(map[string]string, len(displayKeys))
				for _, k := range displayKeys {
					out[k] = env.Value(k)
				}
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(out)
				return
			}

			if tuiEnabled() {
				pairs := make([]tui.EnvItem, 0, len(displayKeys))
				for _, k := range displayKeys {
					pairs = append(pairs, tui.EnvItem{Key: k, Value: env.Value(k)})
				}
				fmt.Println(tui.RenderEnvReport(version.Full(), pairs, tui.TerminalWidth()))
				return
			}

			for _, k := range displayKeys {
				fmt.Printf("%s=%q\n", k, env.Value(k))
			}
		},
	}

	doctorCmd = &cobra.Command{
		Use:   "doctor",
		Short: "Check SiGo installation, cross-toolchain, sysroots, and programmer tools",
		Run: func(cmd *cobra.Command, args []string) {
			checks, hasFailure := runDoctorChecks()
			if doctorJSON {
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(checks)
			} else if tuiEnabled() {
				fmt.Println(tui.RenderDoctorReport(version.Full(), toDoctorItems(checks), tui.TerminalWidth()))
			} else {
				fmt.Printf("Doctor (%s)\n\n", version.Full())
				for _, c := range checks {
					tag := fmt.Sprintf("[%s]", c.Status)
					fmt.Printf("  %-6s %-22s %s\n", tag, c.Name+":", c.Detail)
				}
			}
			if hasFailure {
				os.Exit(1)
			}
		},
	}
)

type doctorCheck struct {
	Name     string `json:"name"`
	Status   string `json:"status"` // OK, WARN, INFO, FAIL
	Required bool   `json:"required"`
	Detail   string `json:"detail"`
}

func runDoctorChecks() ([]doctorCheck, bool) {
	var checks []doctorCheck
	hasFailure := false
	add := func(name, status string, required bool, detail string) {
		if status == "FAIL" && required {
			hasFailure = true
		}
		checks = append(checks, doctorCheck{
			Name:     name,
			Status:   status,
			Required: required,
			Detail:   detail,
		})
	}

	env, envErr := builder.Environment()
	if envErr != nil {
		add("Environment", "FAIL", true, envErr.Error())
		return checks, true
	}

	// 1. SIGOROOT & stdlib
	sigoRoot := env.Value("SIGOROOT")
	if _, err := os.Stat(filepath.Join(sigoRoot, "src", "index.yaml")); err == nil {
		add("SIGOROOT", "OK", true, sigoRoot)
	} else {
		add("SIGOROOT", "FAIL", true, fmt.Sprintf("missing src/index.yaml under %s", sigoRoot))
	}

	// 2. Host Go toolchain
	goRoot := env.Value("GOROOT")
	if out, err := exec.Command("go", "version").Output(); err == nil {
		add("Go toolchain", "OK", true, fmt.Sprintf("%s (GOROOT=%s)", strings.TrimSpace(string(out)), goRoot))
	} else if goRoot != "" {
		add("Go toolchain", "WARN", false, fmt.Sprintf("GOROOT=%s (go binary not on PATH)", goRoot))
	} else {
		add("Go toolchain", "FAIL", true, "go not found on PATH")
	}

	// 3. Cross C compiler, linker, objcopy
	tc, tcErr := builder.FindToolchain(env)
	if tcErr != nil {
		add("Cross toolchain", "FAIL", true, tcErr.Error())
	} else {
		add("C compiler (CC)", "OK", true, tc.CC)
		add("Linker (LD)", "OK", true, tc.LD)
		add("ObjCopy", "OK", true, tc.ObjCopy)
	}

	// 4. Sysroots
	sysrootsDir := filepath.Join(sigoRoot, "sysroots")
	if entries, err := os.ReadDir(sysrootsDir); err == nil {
		var abis []string
		optOrder := []string{"O0", "O1", "O2", "O3", "Os", "Oz"}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			libDir := filepath.Join(sysrootsDir, e.Name(), "lib")
			if _, libErr := os.Stat(libDir); libErr != nil {
				continue
			}
			var opts []string
			for _, o := range optOrder {
				if _, oErr := os.Stat(filepath.Join(libDir, o, "libc.a")); oErr == nil {
					opts = append(opts, o)
				}
			}
			if len(opts) > 0 {
				abis = append(abis, fmt.Sprintf("%s [%s]", e.Name(), strings.Join(opts, ",")))
			} else if _, flatErr := os.Stat(filepath.Join(libDir, "libc.a")); flatErr == nil {
				abis = append(abis, e.Name()+" [legacy]")
			}
		}
		sort.Strings(abis)
		if len(abis) > 0 {
			add("Sysroots", "OK", true, strings.Join(abis, ", "))
		} else {
			add("Sysroots", "WARN", false, fmt.Sprintf("no built sysroots in %s (run `make sysroots`)", sysrootsDir))
		}
	} else {
		add("Sysroots", "WARN", false, fmt.Sprintf("%s not found (run `make sysroots`)", sysrootsDir))
	}

	// 5. Chip definitions
	var modDir string
	if cwd, cErr := os.Getwd(); cErr == nil {
		if found, mErr := findModuleRoot(cwd); mErr == nil {
			modDir = found
		}
	}
	if targets, tErr := builder.DiscoverTargets(modDir, env, ""); tErr == nil && len(targets) > 0 {
		add("Target definitions", "OK", false, fmt.Sprintf("%d target variants discovered", len(targets)))
	} else {
		add("Target definitions", "INFO", false, "none in current dir or ../chip (import pkg.si-go.dev/chip in your module)")
	}
	for _, w := range builder.CheckModuleCompatibility(modDir, env) {
		add("Module compatibility", "WARN", false, w.Message)
	}

	// 6. Optional programmers & debuggers
	optionalTools := []struct {
		label  string
		driver string
		bins   []string
	}{
		{"SEGGER J-Link", "jlink", []string{"JLinkExe", "JLink.exe"}},
		{"probe-rs", "probe-rs", []string{"probe-rs"}},
		{"STM32CubeProg", "cubeprog", []string{"STM32_Programmer_CLI"}},
		{"OpenOCD", "openocd", []string{"openocd"}},
		{"stlink", "stlink", []string{"st-flash"}},
		{"USB DFU", "dfu", []string{"dfu-util"}},
		{"bossac", "bossac", []string{"bossac"}},
		{"ESP ROM Serial", "espserial", nil},
		{"Teensy HalfKay", "teensy", nil},
		{"UF2 Bootloader", "uf2", nil},
		{"QEMU (ARM)", "qemu", []string{"qemu-system-arm"}},
		{"GDB", "", []string{"gdb-multiarch", "arm-none-eabi-gdb", "gdb"}},
	}
	var foundTools []string
	for _, tool := range optionalTools {
		if tool.driver != "" {
			if drv, ok := programmer.LookupDriver(tool.driver); ok {
				if p, avail := drv.Available(env); avail {
					if strings.Contains(p, "(built-in)") {
						foundTools = append(foundTools, fmt.Sprintf("%s (built-in)", tool.label))
					} else {
						foundTools = append(foundTools, fmt.Sprintf("%s (%s)", tool.label, filepath.Base(p)))
					}
					continue
				}
			}
		}
		for _, b := range tool.bins {
			if p, err := exec.LookPath(b); err == nil {
				foundTools = append(foundTools, fmt.Sprintf("%s (%s)", tool.label, filepath.Base(p)))
				break
			}
		}
	}
	if len(foundTools) > 0 {
		add("Host tools", "OK", false, strings.Join(foundTools, ", "))
	} else {
		add("Host tools", "INFO", false, "no flash probes/emulators detected on PATH")
	}

	// 7. Debugger helper scripts
	var helpers []string
	if _, err := os.Stat(filepath.Join(sigoRoot, "gdb.py")); err == nil {
		helpers = append(helpers, "gdb.py")
	}
	if _, err := os.Stat(filepath.Join(sigoRoot, "rtos.js")); err == nil {
		helpers = append(helpers, "rtos.js (Ozone)")
	}
	if len(helpers) > 0 {
		add("Debug scripts", "OK", false, strings.Join(helpers, ", "))
	}

	return checks, hasFailure
}

func init() {
	envCmd.Flags().BoolVar(&envJSON, "json", false, "output environment as JSON")
	doctorCmd.Flags().BoolVar(&doctorJSON, "json", false, "output diagnostic checks as JSON")
}
