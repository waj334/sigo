package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/internal/version"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

var noTUIFlag bool

func tuiEnabled() bool {
	return tui.IsInteractive(noTUIFlag)
}

var tuiCmd = &cobra.Command{
	Use:   "tui [directory]",
	Short: "Launch the interactive SiGo terminal UI",
	Long:  "Open the full-screen interactive TUI for browsing packages and targets, configuring builds, flashing devices, inspecting Flash/RAM usage, and checking toolchain health.",
	Args:  cobra.MaximumNArgs(1),
	Run: func(cmd *cobra.Command, args []string) {
		startDir := "."
		if len(args) == 1 {
			startDir = args[0]
		}
		if err := runInteractiveTUI(startDir); err != nil {
			fmt.Fprintf(os.Stderr, "TUI error: %v\n", err)
			os.Exit(1)
		}
	},
}

func attachSinkToBuildOptions(opts *builder.BuildOptions, sink tui.PipelineSink, sizeOut **elfimg.SizeReport) *tui.LogWriter {
	lw := tui.NewLogWriter(sink)
	opts.Quiet = true
	opts.LogWriter = lw
	opts.OnEvent = func(ev builder.BuildEvent) {
		if ev.SizeReport != nil && sizeOut != nil {
			*sizeOut = ev.SizeReport
		}
		sink.Stage(tui.StageUpdate{
			Name:       ev.Phase,
			Status:     string(ev.Status),
			Duration:   ev.Duration,
			Detail:     ev.Detail,
			SizeReport: ev.SizeReport,
		})
	}
	return lw
}

func packageDisplayLabel(pkgs map[string]string) string {
	for modRoot, rel := range pkgs {
		if rel != "" && rel != "." {
			return rel
		}
		if modRoot != "" {
			return filepath.Base(modRoot)
		}
	}
	return "."
}

func toTargetItems(list []builder.TargetSummary) []tui.TargetItem {
	items := make([]tui.TargetItem, 0, len(list))
	for _, t := range list {
		items = append(items, tui.TargetItem{
			CPU:        t.CPU,
			Series:     t.Series,
			Arch:       t.Arch,
			Core:       t.Core,
			NumCores:   t.NumCores,
			FPU:        t.FPU,
			FlashBytes: t.FlashBytes,
			RAMBytes:   t.RAMBytes,
			Package:    t.Package,
			Programmer: t.Programmer,
		})
	}
	return items
}

func toDoctorItems(checks []doctorCheck) []tui.DoctorItem {
	items := make([]tui.DoctorItem, 0, len(checks))
	for _, c := range checks {
		items = append(items, tui.DoctorItem{
			Name:     c.Name,
			Status:   c.Status,
			Required: c.Required,
			Detail:   c.Detail,
		})
	}
	return items
}

func runInteractiveTUI(startDir string) error {
	absStart, err := filepath.Abs(startDir)
	if err != nil {
		absStart = "."
	}

	backend := tui.DashboardBackend{
		Version:         version.Full(),
		StartDir:        absStart,
		ProgrammerNames: programmer.DriverNames(),

		DiscoverTargets: func() ([]tui.TargetItem, error) {
			env, envErr := builder.Environment()
			if envErr != nil {
				return nil, envErr
			}
			var modDir string
			if found, mErr := findModuleRoot(absStart); mErr == nil {
				modDir = found
			} else if _, sErr := os.Stat(filepath.Join(absStart, "examples", "go.mod")); sErr == nil {
				modDir = filepath.Join(absStart, "examples")
			}
			targets, dErr := builder.DiscoverTargets(modDir, env, "")
			if dErr != nil {
				return nil, dErr
			}
			return toTargetItems(targets), nil
		},

		RunDoctor: func() ([]tui.DoctorItem, bool) {
			checks, failed := runDoctorChecks()
			return toDoctorItems(checks), failed
		},

		ListEnv: func() []tui.EnvItem {
			env, envErr := builder.Environment()
			if envErr != nil {
				return nil
			}
			if tc, tcErr := builder.FindToolchain(env); tcErr == nil {
				if env["CC"] == "" {
					env["CC"] = tc.CC
				}
				if env["LD"] == "" {
					env["LD"] = tc.LD
				}
				if env["OBJCOPY"] == "" {
					env["OBJCOPY"] = tc.ObjCopy
				}
			}
			env["SIGO_VERSION"] = version.Short()
			keys := []string{
				"SIGO_VERSION", "SIGOROOT", "SIGOPATH", "SIGOCACHE",
				"GOTMPDIR", "GOROOT", "GOMODCACHE", "CC", "LD", "OBJCOPY",
			}
			out := make([]tui.EnvItem, 0, len(keys))
			for _, k := range keys {
				out = append(out, tui.EnvItem{Key: k, Value: env.Value(k)})
			}
			return out
		},

		Build: func(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
			env, envErr := builder.Environment()
			if envErr != nil {
				return nil, "", envErr
			}
			opts, outPath, bErr := buildOptionsFromDashboardParams(params, env)
			if bErr != nil {
				return nil, "", bErr
			}
			var report *elfimg.SizeReport
			lw := attachSinkToBuildOptions(&opts, sink, &report)
			defer lw.Flush()

			if err := builder.BuildPackages(ctx, opts); err != nil {
				return report, outPath, err
			}
			return report, outPath, nil
		},

		Size: func(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, error) {
			env, envErr := builder.Environment()
			if envErr != nil {
				return nil, envErr
			}
			workDir, wErr := os.MkdirTemp("", "sigo-tui-size-*")
			if wErr != nil {
				return nil, wErr
			}
			defer os.RemoveAll(workDir)

			paramsCopy := params
			paramsCopy.Output = filepath.Join(workDir, "firmware.elf")
			opts, _, bErr := buildOptionsFromDashboardParams(paramsCopy, env)
			if bErr != nil {
				return nil, bErr
			}
			var report *elfimg.SizeReport
			lw := attachSinkToBuildOptions(&opts, sink, &report)
			defer lw.Flush()

			if err := builder.BuildPackages(ctx, opts); err != nil {
				return nil, err
			}
			if report != nil {
				report.Path = params.Package.Label
			}
			return report, nil
		},

		Flash: func(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
			env, envErr := builder.Environment()
			if envErr != nil {
				return nil, "", envErr
			}
			workDir, wErr := os.MkdirTemp("", "sigo-tui-flash-*")
			if wErr != nil {
				return nil, "", wErr
			}
			defer os.RemoveAll(workDir)

			paramsCopy := params
			if paramsCopy.Output == "" {
				paramsCopy.Output = filepath.Join(workDir, "firmware.elf")
			}
			opts, elfOut, bErr := buildOptionsFromDashboardParams(paramsCopy, env)
			if bErr != nil {
				return nil, "", bErr
			}

			effectiveProg := strings.ToLower(strings.TrimSpace(params.Programmer))
			if (params.Package.Config == nil || params.Package.Config.TextOffset == nil) &&
				(effectiveProg == "bossac" || effectiveProg == "uf2") &&
				!hasCustomTargetLinkerScript(opts.Packages, opts.Cpu) {
				if defOff := defaultBootloaderTextOffset(opts.Cpu); defOff != "" {
					opts.LinkerDefines["TEXT_OFFSET"] = defOff
				}
			}

			var report *elfimg.SizeReport
			lw := attachSinkToBuildOptions(&opts, sink, &report)
			defer lw.Flush()

			if err := builder.BuildPackages(ctx, opts); err != nil {
				return report, "", err
			}

			flashStart := time.Now()
			sink.Stage(tui.StageUpdate{
				Name:   "Programming device",
				Status: "started",
				Detail: effectiveProg,
			})

			imgFormat, fErr := elfimg.DetectFormat(elfOut)
			if fErr != nil {
				sink.Stage(tui.StageUpdate{Name: "Programming device", Status: "failed", Duration: time.Since(flashStart)})
				return report, "", fErr
			}
			var targetMeta *elfimg.TargetMetadata
			if imgFormat == elfimg.FormatELF {
				targetMeta, _ = elfimg.ReadTargetMetadata(elfOut)
			}

			cfg := params.Package.Config
			req := &programmer.Request{
				Programmer: params.Programmer,
				Probe:      params.Probe,
				Image: programmer.Image{
					Path:   elfOut,
					Format: imgFormat,
				},
				Target:  targetMeta,
				Verify:  true,
				Reset:   true,
				WorkDir: workDir,
				Env:     env,
				Stdout:  lw,
				Stderr:  lw,
			}
			if cfg != nil {
				applyYAMLFlashConfig(cfg, req)
				if params.Programmer != "" {
					req.Programmer = params.Programmer
				}
				if params.Probe != "" {
					req.Probe = params.Probe
				}
			}

			plan, pErr := programmer.PrepareAndProgram(ctx, req)
			lw.Flush()
			if pErr != nil {
				sink.Stage(tui.StageUpdate{Name: "Programming device", Status: "failed", Duration: time.Since(flashStart)})
				return report, "", pErr
			}
			sink.Stage(tui.StageUpdate{
				Name:     "Programming device",
				Status:   "done",
				Duration: time.Since(flashStart),
				Detail:   plan.Driver,
			})
			return report, plan.Driver, nil
		},
	}

	return tui.RunDashboard(context.Background(), backend)
}

func buildOptionsFromDashboardParams(params tui.BuildRequestParams, env builder.Env) (builder.BuildOptions, string, error) {
	cfg := params.Package.Config
	outPath := params.Output
	if outPath == "" {
		if cfg != nil && cfg.Output != "" {
			outPath = cfg.ResolveOutputPath(cfg.Output)
		} else {
			base := filepath.Base(params.Package.Dir)
			if base == "." || base == "" {
				base = "firmware"
			}
			outPath = filepath.Join(params.Package.Dir, base+".elf")
		}
	} else if !filepath.IsAbs(outPath) {
		outPath = filepath.Join(params.Package.Dir, outPath)
	}

	stackSize := 4096
	coroStack := 512
	if cfg != nil {
		if cfg.StackSize > 0 {
			stackSize = cfg.StackSize
		}
		if cfg.CoroStackSize > 0 {
			coroStack = cfg.CoroStackSize
		}
	}

	opts := builder.BuildOptions{
		Packages: map[string]string{
			params.Package.ModuleRoot: params.Package.RelPkg,
		},
		Output:            outPath,
		Environment:       env,
		GenerateDebugInfo: params.Debug,
		Cpu:               strings.ToLower(strings.TrimSpace(params.CPU)),
		Float:             params.Float,
		NumJobs:           runtime.NumCPU(),
		Optimization:      params.Opt,
		StackSize:         stackSize,
		CoroStackSize:     coroStack,
		ExtraRegions:      extraRegionsFromConfig(cfg, nil),
		LinkerDefines:     map[string]string{},
	}

	if cfg != nil {
		if cfg.TextOffset != nil && *cfg.TextOffset > 0 {
			opts.LinkerDefines["TEXT_OFFSET"] = fmt.Sprintf("0x%x", *cfg.TextOffset)
		}
		for _, tag := range cfg.Tags {
			if t := strings.TrimSpace(tag); t != "" {
				opts.BuildTags = append(opts.BuildTags, strings.ToLower(t))
			}
		}
	}
	return opts, outPath, nil
}

func applyYAMLFlashConfig(cfg *programmer.TargetConfigFile, req *programmer.Request) {
	if cfg == nil || req == nil {
		return
	}
	f := cfg.Flash
	if f.Device != "" {
		req.DeviceOverride = f.Device
	}
	if f.Interface != "" {
		req.Interface = f.Interface
	}
	if f.Speed > 0 {
		req.SpeedKHz = f.Speed
	}
	if f.Address != nil {
		addr := *f.Address
		req.BaseAddress = &addr
	}
	if f.Erase != "" {
		if mode, err := programmer.ParseEraseMode(f.Erase); err == nil {
			req.EraseMode = mode
		}
	}
	if f.Verify != nil {
		req.Verify = *f.Verify
	}
	if f.Reset != nil {
		req.Reset = *f.Reset
	}
	req.SkipRegions = append(req.SkipRegions, f.SkipRegion...)
	if f.JLink.Script != "" {
		req.JLinkScript = cfg.ResolvePath(f.JLink.Script)
	}
	if f.ProbeRs.ChipDescription != "" {
		req.ChipDescription = cfg.ResolvePath(f.ProbeRs.ChipDescription)
	}
	req.OpenOCDConfig = f.OpenOCD
	req.DFUConfig = f.DFU
	req.QEMUConfig = f.QEMU

	for _, lcfg := range f.Loaders {
		ldrPath := cfg.ResolvePath(lcfg.Path)
		if ldr, lErr := flm.ParseFile(ldrPath); lErr == nil {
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
			req.Loaders = append(req.Loaders, ldr)
		}
	}
}
