package main

import (
	"context"
	"fmt"
	"maps"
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

			SoftFloatTags: t.SoftFloatTags,
			HardFloatTags: t.HardFloatTags,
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
		DiscoverDevices: programmer.DiscoverAllConnectedDevices,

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
				env["CC"] = tc.CC
				env["LD"] = tc.LD
				env["OBJCOPY"] = tc.ObjCopy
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
			report, elfOut, err := buildDashboardFlashImage(ctx, paramsCopy, sink, env)
			if err != nil {
				return report, "", err
			}
			driver, err := programDashboardImage(ctx, params, sink, env, workDir, elfOut, true)
			return report, driver, err
		},
	}

	// With a multi-core target.yaml, build every core in order when the
	// dashboard asks for all cores, like `sigoc build` / `sigoc flash` without
	// --core. Flashing programs nothing until every core has built.
	buildOne, flashOne := backend.Build, backend.Flash
	backend.Build = func(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
		if params.AllCores {
			report, artifacts, err := forEachDashboardCore(ctx, params, sink, buildOne)
			if err != nil {
				return report, artifacts, err
			}
			combined, err := combineDashboardCores(params, sink)
			if combined != "" {
				artifacts += ", " + combined
			}
			return report, artifacts, err
		}
		return buildOne(ctx, params, sink)
	}
	backend.Flash = func(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
		if params.AllCores {
			return flashAllDashboardCores(ctx, params, sink)
		}
		return flashOne(ctx, params, sink)
	}

	return tui.RunDashboard(context.Background(), backend)
}

type dashboardJob func(context.Context, tui.BuildRequestParams, tui.PipelineSink) (*elfimg.SizeReport, string, error)

// forEachDashboardCore runs job once per core of the selected package's
// multi-core target.yaml, in the order the cores are listed, stopping at the
// first failure. Each run gets the core's package, CPU and float; Output is
// cleared so the core's own output path applies. It returns the last core's
// size report and the artifacts of all cores.
func forEachDashboardCore(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink, job dashboardJob) (*elfimg.SizeReport, string, error) {
	cores, err := params.Package.Config.ExpandCores("")
	if err != nil {
		return nil, "", err
	}
	if len(cores) == 0 {
		return nil, "", fmt.Errorf("target.yaml for %s has no cores", params.Package.Label)
	}

	var (
		reports   []*elfimg.SizeReport
		artifacts []string
	)
	for _, core := range cores {
		if err := ctx.Err(); err != nil {
			return combineDashboardSizeReports(reports), strings.Join(artifacts, ", "), err
		}
		p, err := dashboardCoreParams(params, core)
		if err != nil {
			return combineDashboardSizeReports(reports), strings.Join(artifacts, ", "), err
		}

		rep, artifact, err := job(ctx, p, &coreSink{inner: sink, prefix: "[" + core.Name + "] "})
		if rep != nil {
			rep.Path = core.Name
			reports = append(reports, rep)
		}
		if artifact != "" {
			artifacts = append(artifacts, artifact)
		}
		if err != nil {
			return combineDashboardSizeReports(reports), strings.Join(artifacts, ", "), fmt.Errorf("core %s: %w", core.Name, err)
		}
	}
	return combineDashboardSizeReports(reports), strings.Join(artifacts, ", "), nil
}

// combineDashboardSizeReports retains the per-image memory contributions while
// presenting one region row for each physical memory range.
func combineDashboardSizeReports(reports []*elfimg.SizeReport) *elfimg.SizeReport {
	if len(reports) == 0 {
		return nil
	}
	if len(reports) == 1 {
		return reports[0]
	}
	out := &elfimg.SizeReport{Path: "all firmware images"}
	regions := make(map[string]int)
	for imageIndex, rep := range reports {
		if rep == nil {
			continue
		}
		out.Text += rep.Text
		out.Data += rep.Data
		out.BSS += rep.BSS
		out.Total += rep.Total
		for _, sec := range rep.Sections {
			sec.Image = rep.Path
			out.Sections = append(out.Sections, sec)
		}
		for _, reg := range rep.Regions {
			key := fmt.Sprintf("%s:%x:%x:%t", reg.Name, reg.Origin, reg.Size, reg.NonVolatile)
			i, ok := regions[key]
			if !ok {
				i = len(out.Regions)
				regions[key] = i
				out.Regions = append(out.Regions, elfimg.RegionUsage{Name: reg.Name, Origin: reg.Origin, Size: reg.Size, NonVolatile: reg.NonVolatile})
			}
			out.Regions[i].Used += reg.Used
			out.Regions[i].Images = append(out.Regions[i].Images, elfimg.ImageRegionUsage{Name: rep.Path, CPU: rep.CPU, Used: reg.Used, Index: imageIndex})
		}
	}
	for i := range out.Regions {
		reg := &out.Regions[i]
		if reg.Size > 0 {
			reg.Percent = float64(reg.Used) * 100 / float64(reg.Size)
		}
	}
	return out
}

// combinedDashboardOutput returns where a build of all cores writes the
// combined image, as 'sigoc build' does: the dashboard's output path when one
// is set, else the target.yaml's top-level 'output:'. It returns "" when
// there is no combined image.
func combinedDashboardOutput(params tui.BuildRequestParams) string {
	cfg := params.Package.Config
	if params.Output != "" && len(cfg.Cores) > 1 {
		return params.Output
	}
	return cfg.CombinedOutput()
}

// combineDashboardCores merges the images of a build of all cores into the
// combined image (see combinedDashboardOutput). It returns the path written,
// or "" when there is no combined image to write.
func combineDashboardCores(params tui.BuildRequestParams, sink tui.PipelineSink) (string, error) {
	out := combinedDashboardOutput(params)
	if out == "" {
		return "", nil
	}
	cores, err := params.Package.Config.ExpandCores("")
	if err != nil {
		return "", err
	}
	inputs := make([]elfimg.CombineInput, len(cores))
	for i, core := range cores {
		inputs[i] = elfimg.CombineInput{Name: core.Name, Path: core.ResolveOutputPath(core.Output)}
	}
	return out, combineDashboardImages(out, inputs, sink)
}

// combineDashboardImages writes the combined image out from inputs,
// reporting it as a pipeline stage.
func combineDashboardImages(out string, inputs []elfimg.CombineInput, sink tui.PipelineSink) error {
	const stage = "Combining images"
	start := time.Now()
	sink.Stage(tui.StageUpdate{Name: stage, Status: "started"})
	if err := elfimg.CombineELF(out, inputs); err != nil {
		sink.Stage(tui.StageUpdate{Name: stage, Status: "failed", Duration: time.Since(start)})
		return err
	}
	sink.Stage(tui.StageUpdate{Name: stage, Status: "done", Duration: time.Since(start), Detail: filepath.Base(out)})
	return nil
}

// dashboardCoreParams returns the dashboard parameters for building one core
// of a multi-core target.yaml: the core's package, CPU and float, with Output
// cleared so the core's own output path applies.
func dashboardCoreParams(params tui.BuildRequestParams, core *programmer.TargetConfigFile) (tui.BuildRequestParams, error) {
	pkg, err := dashboardCorePackage(params.Package, core)
	if err != nil {
		return params, err
	}
	p := params
	p.AllCores = false
	p.Package = pkg
	p.CPU = core.CPU
	if core.Float != "" {
		p.Float = core.Float
	}
	p.Output = ""
	return p, nil
}

// buildDashboardFlashImage builds the image that flashing params programs and
// returns its path.
func buildDashboardFlashImage(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink, env builder.Env) (*elfimg.SizeReport, string, error) {
	opts, elfOut, err := buildOptionsFromDashboardParams(params, env)
	if err != nil {
		return nil, "", err
	}

	var report *elfimg.SizeReport
	lw := attachSinkToBuildOptions(&opts, sink, &report)
	defer lw.Flush()
	if err := builder.BuildPackages(ctx, opts); err != nil {
		return report, "", err
	}
	return report, elfOut, nil
}

// programDashboardImage programs the image at imagePath with the flash
// settings for params (the dashboard's choices over its target.yaml) and
// returns the programmer driver used. reset false leaves the target halted
// instead of applying the configured reset, for every image but the last of
// a multi-core flash.
func programDashboardImage(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink, env builder.Env, workDir, imagePath string, reset bool) (string, error) {
	const stage = "Programming device"
	effectiveProg := strings.ToLower(strings.TrimSpace(params.Programmer))
	start := time.Now()
	sink.Stage(tui.StageUpdate{Name: stage, Status: "started", Detail: effectiveProg})
	fail := func(err error) (string, error) {
		sink.Stage(tui.StageUpdate{Name: stage, Status: "failed", Duration: time.Since(start)})
		return "", err
	}

	imgFormat, err := elfimg.DetectFormat(imagePath)
	if err != nil {
		return fail(err)
	}
	var targetMeta *elfimg.TargetMetadata
	if imgFormat == elfimg.FormatELF {
		targetMeta, _ = elfimg.ReadTargetMetadata(imagePath)
	}

	lw := tui.NewLogWriter(sink)
	defer lw.Flush()
	req := &programmer.Request{
		Programmer:   params.Programmer,
		Probe:        params.Probe,
		DeviceID:     nonEmptyStr(params.DeviceID, params.Probe),
		SelectDevice: params.SelectDevice,
		Image:        programmer.Image{Path: imagePath, Format: imgFormat},
		Target:       targetMeta,
		Verify:       true,
		Reset:        true,
		WorkDir:      workDir,
		Env:          env,
		Stdout:       lw,
		Stderr:       lw,
	}
	if cfg := dashboardConfig(params); cfg != nil {
		applyYAMLFlashConfig(cfg, req)
		if params.Programmer != "" {
			req.Programmer = params.Programmer
		}
		if params.DeviceID != "" {
			req.DeviceID = params.DeviceID
		}
		if params.Probe != "" {
			req.Probe = params.Probe
		}
	}
	if !reset {
		req.Reset = false
	}

	plan, err := programmer.PrepareAndProgram(ctx, req)
	lw.Flush()
	if err != nil {
		return fail(err)
	}
	sink.Stage(tui.StageUpdate{Name: stage, Status: "done", Duration: time.Since(start), Detail: plan.Driver})
	return plan.Driver, nil
}

// flashAllDashboardCores builds every core of the selected package's
// multi-core target.yaml and only then programs the device, so a build
// failure in any core leaves the flash untouched. With a combined output it
// merges the images and programs that one file; otherwise it programs the
// secondary cores' images without reset and the primary core's (the first
// listed) last, with reset.
func flashAllDashboardCores(ctx context.Context, params tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
	cores, err := params.Package.Config.ExpandCores("")
	if err != nil {
		return nil, "", err
	}
	if len(cores) == 0 {
		return nil, "", fmt.Errorf("target.yaml for %s has no cores", params.Package.Label)
	}
	env, err := builder.Environment()
	if err != nil {
		return nil, "", err
	}
	workDir, err := os.MkdirTemp("", "sigo-tui-flash-*")
	if err != nil {
		return nil, "", err
	}
	defer os.RemoveAll(workDir)

	// Share any interactive device selection across all cores of a multi-core flash
	// so the user is only prompted once.
	if params.SelectDevice != nil && params.DeviceID == "" && params.Probe == "" {
		origSelect := params.SelectDevice
		var cached *programmer.CandidateDevice
		params.SelectDevice = func(selCtx context.Context, drv string, cands []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
			if cached != nil {
				if matches := programmer.MatchCandidateDevices(cands, nonEmptyStr(cached.ID, cached.Port)); len(matches) == 1 {
					return matches[0], nil
				}
			}
			chosen, sErr := origSelect(selCtx, drv, cands)
			if sErr == nil {
				cp := chosen
				cached = &cp
			}
			return chosen, sErr
		}
	}

	var (
		reports    []*elfimg.SizeReport
		coreParams = make([]tui.BuildRequestParams, len(cores))
		inputs     = make([]elfimg.CombineInput, len(cores))
	)
	for i, core := range cores {
		if err := ctx.Err(); err != nil {
			return combineDashboardSizeReports(reports), "", err
		}
		p, err := dashboardCoreParams(params, core)
		if err != nil {
			return combineDashboardSizeReports(reports), "", err
		}
		rep, img, err := buildDashboardFlashImage(ctx, p, &coreSink{inner: sink, prefix: "[" + core.Name + "] "}, env)
		if rep != nil {
			rep.Path = core.Name
			reports = append(reports, rep)
		}
		if err != nil {
			return combineDashboardSizeReports(reports), "", fmt.Errorf("core %s: %w", core.Name, err)
		}
		coreParams[i] = p
		inputs[i] = elfimg.CombineInput{Name: core.Name, Path: img}
	}

	if out := combinedDashboardOutput(params); out != "" && len(cores) > 1 {
		if err := combineDashboardImages(out, inputs, sink); err != nil {
			return combineDashboardSizeReports(reports), "", err
		}
		driver, err := programDashboardImage(ctx, coreParams[0], sink, env, workDir, out, true)
		return combineDashboardSizeReports(reports), driver, err
	}

	var driver string
	for i := len(cores) - 1; i >= 0; i-- {
		coreWork := filepath.Join(workDir, cores[i].Name)
		if err := os.MkdirAll(coreWork, 0o755); err != nil {
			return combineDashboardSizeReports(reports), driver, err
		}
		d, err := programDashboardImage(ctx, coreParams[i], &coreSink{inner: sink, prefix: "[" + cores[i].Name + "] "},
			env, coreWork, inputs[i].Path, i == 0)
		if err != nil {
			return combineDashboardSizeReports(reports), driver, fmt.Errorf("core %s: %w", cores[i].Name, err)
		}
		driver = d
	}
	return combineDashboardSizeReports(reports), driver, nil
}

// dashboardCorePackage returns the package the core builds ('package:' in
// its target.yaml entry), as a dashboard package item in pkg's module. The
// item keeps the full target.yaml, so dashboardConfig picks this core again.
func dashboardCorePackage(pkg tui.PackageItem, core *programmer.TargetConfigFile) (tui.PackageItem, error) {
	if core.Package == "" {
		return pkg, nil
	}
	dir := filepath.Clean(core.ResolvePackagePath(core.Package))
	rel, err := filepath.Rel(pkg.ModuleRoot, dir)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return pkg, fmt.Errorf("core %s: package %s is outside module %s", core.Name, core.Package, pkg.ModuleRoot)
	}
	out := pkg
	out.Dir = dir
	if rel == "." {
		out.RelPkg = "."
	} else {
		out.RelPkg = "./" + filepath.ToSlash(rel)
	}
	if label, lErr := filepath.Rel(filepath.Dir(pkg.Dir), dir); lErr == nil {
		out.Label = filepath.ToSlash(label)
	}
	return out, nil
}

// coreSink prefixes stage names and log lines with the core's name. The
// dashboard merges stage updates by name, so without the prefix the second
// core's stages would overwrite the first core's.
type coreSink struct {
	inner  tui.PipelineSink
	prefix string
}

func (s *coreSink) Stage(u tui.StageUpdate) {
	u.Name = s.prefix + u.Name
	s.inner.Stage(u)
}

func (s *coreSink) LogLine(line string) { s.inner.LogLine(s.prefix + line) }

// dashboardConfig returns the target.yaml settings for the package and CPU
// selected in the dashboard. For a multi-core target.yaml that is the matching
// core's entry merged over the top level, so its tags, stack size, output and
// flash settings apply, as they do for `sigoc build --core`.
func dashboardConfig(params tui.BuildRequestParams) *programmer.TargetConfigFile {
	return params.Package.Config.CoreFor(params.Package.Dir, params.CPU)
}

func buildOptionsFromDashboardParams(params tui.BuildRequestParams, env builder.Env) (builder.BuildOptions, string, error) {
	cfg := dashboardConfig(params)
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
		if cfg.Bootloader != nil {
			opts.NoBootloader = !*cfg.Bootloader
		}
		if cfg.TextOffset != nil {
			opts.LinkerDefines["TEXT_OFFSET"] = fmt.Sprintf("0x%x", *cfg.TextOffset)
		}
		overrides, err := cfg.LinkerOverrides()
		if err != nil {
			return builder.BuildOptions{}, "", err
		}
		maps.Copy(opts.LinkerDefines, overrides)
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
	if cfg.Bootloader != nil {
		req.NoBootloader = !*cfg.Bootloader
	}
	f := cfg.Flash
	if f.Probe != "" && req.Probe == "" {
		req.Probe = f.Probe
	}
	if f.DeviceID != "" && req.DeviceID == "" {
		req.DeviceID = f.DeviceID
	}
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

func nonEmptyStr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}
