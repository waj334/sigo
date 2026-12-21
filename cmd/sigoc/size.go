package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

type sizeFlagValues struct {
	buildFlagValues
	showSections bool
	jsonOut      bool
	flashLoaders []string
}

var (
	sizeOpts sizeFlagValues

	sizeCmd = &cobra.Command{
		Use:   "size [flags] [target.yaml] [image.elf | package]",
		Short: "Inspect Flash, RAM, and section memory usage of an ELF image or package",
		Long: `Analyze and report Flash, SRAM, external memory, and section usage.

If an existing ELF image is passed, sigoc analyzes it directly using its embedded
.sigo.target metadata (plus any external .FLM flash loaders in target.yaml).
Otherwise, sigoc compiles the specified Go package into a temporary ELF and
reports its memory footprint.`,
		Run: func(cmd *cobra.Command, args []string) {
			if err := runSizeCommand(cmd, args); err != nil {
				fmt.Fprintf(os.Stderr, "Size error: %v\n", err)
				os.Exit(1)
			}
		},
	}
)

func init() {
	bindBuildFlags(sizeCmd, &sizeOpts.buildFlagValues)
	sizeCmd.Flags().BoolVar(&sizeOpts.showSections, "sections", false, "include per-section VMA/LMA breakdown")
	sizeCmd.Flags().BoolVar(&sizeOpts.jsonOut, "json", false, "emit size report as JSON")
	sizeCmd.Flags().StringArrayVar(&sizeOpts.flashLoaders, "flash-loader", nil, "CMSIS .FLM external flash loader path[@base[:size]] (repeatable)")
}

func extraRegionsFromConfig(cfg *programmer.TargetConfigFile, cliLoaders []string) []elfimg.MemoryRegion {
	var regions []elfimg.MemoryRegion
	addLoader := func(ldr flm.Loader) {
		if ldr.Size == 0 {
			return
		}
		name := strings.TrimSpace(ldr.Name)
		if name == "" {
			name = filepath.Base(ldr.Path)
		}
		regions = append(regions, elfimg.MemoryRegion{
			Name:        name,
			Origin:      ldr.BaseAddr,
			Size:        ldr.Size,
			NonVolatile: true,
		})
	}
	if cfg != nil {
		for _, lcfg := range cfg.Flash.Loaders {
			ldr, err := flm.ParseFile(cfg.ResolvePath(lcfg.Path))
			if err != nil {
				continue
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
			addLoader(ldr)
		}
	}
	for _, spec := range cliLoaders {
		if ldr, err := flm.ParseSpec(spec); err == nil {
			addLoader(ldr)
		}
	}
	return regions
}

func isELFFileArg(arg string) bool {
	info, err := os.Stat(arg)
	if err != nil || info.IsDir() {
		return false
	}
	f, dErr := elfimg.DetectFormat(arg)
	return dErr == nil && f == elfimg.FormatELF
}

func runSizeCommand(cmd *cobra.Command, args []string) error {
	ctx := context.Background()

	// With --json, stdout carries only the report: what building prints
	// goes to stderr.
	jsonOut := os.Stdout
	if sizeOpts.jsonOut {
		os.Stdout = os.Stderr
		defer func() { os.Stdout = jsonOut }()
	}

	yamlPath, remainingArgs, err := extractYAMLArg(&sizeOpts.buildFlagValues, args)
	if err != nil {
		return err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, remainingArgs)
	if err != nil {
		return err
	}

	if cfg != nil && cfg.IsMultiCore() && !(len(remainingArgs) == 1 && isELFFileArg(remainingArgs[0])) {
		cores, cErr := cfg.ExpandCores(sizeOpts.coreName)
		if cErr != nil {
			return cErr
		}
		env, envErr := builder.Environment()
		if envErr != nil {
			return envErr
		}
		workDir, wErr := os.MkdirTemp("", "sigo-size-mc-*")
		if wErr != nil {
			return wErr
		}
		if !sizeOpts.keepWorkDir {
			defer os.RemoveAll(workDir)
		}

		reports := make([]*elfimg.SizeReport, 0, len(cores))
		for _, coreCfg := range cores {
			buildOptions, bErr := resolveBuildOptions(cmd, &sizeOpts.buildFlagValues, remainingArgs, coreCfg, env)
			if bErr != nil {
				return bErr
			}
			buildOptions.PrintSize = false
			elfPath := filepath.Join(workDir, coreCfg.Name+".elf")
			buildOptions.Output = elfPath
			if tuiEnabled() && !sizeOpts.jsonOut && !buildOptions.DebugLowering {
				bErr = tui.RunPipeline(ctx, tui.PipelineConfig{
					Action: "SIZE [" + coreCfg.Name + "]",
					Target: packageDisplayLabel(buildOptions.Packages),
					CPU:    buildOptions.Cpu,
					Float:  buildOptions.Float,
					Opt:    buildOptions.Optimization,
				}, func(sCtx context.Context, sink tui.PipelineSink) error {
					lw := attachSinkToBuildOptions(&buildOptions, sink, nil)
					defer lw.Flush()
					return builder.BuildPackages(sCtx, buildOptions)
				})
			} else {
				bErr = builder.BuildPackages(ctx, buildOptions)
			}
			if bErr != nil {
				return bErr
			}
			meta, mErr := elfimg.ReadTargetMetadata(elfPath)
			if mErr != nil {
				return mErr
			}
			rep, aErr := elfimg.AnalyzeSize(elfPath, meta, extraRegionsFromConfig(coreCfg, sizeOpts.flashLoaders))
			if aErr != nil {
				return aErr
			}
			rep.Path = fmt.Sprintf("%s (%s)", coreCfg.Name, coreCfg.Package)
			reports = append(reports, rep)
		}

		if sizeOpts.jsonOut {
			enc := json.NewEncoder(jsonOut)
			enc.SetIndent("", "  ")
			if len(reports) == 1 {
				return enc.Encode(reports[0])
			}
			return enc.Encode(reports)
		}
		for i, rep := range reports {
			if i > 0 {
				fmt.Println()
			}
			if tuiEnabled() {
				fmt.Println(tui.RenderSizeReport(rep, sizeOpts.showSections, tui.TerminalWidth()))
			} else {
				rep.PrintTable(os.Stdout, sizeOpts.showSections)
			}
		}
		return nil
	}

	var elfPath string
	var displayPath string
	if len(remainingArgs) == 1 && isELFFileArg(remainingArgs[0]) {
		elfPath = remainingArgs[0]
		displayPath = elfPath
	} else {
		env, envErr := builder.Environment()
		if envErr != nil {
			return envErr
		}
		workDir, wErr := os.MkdirTemp("", "sigo-size-*")
		if wErr != nil {
			return wErr
		}
		if !sizeOpts.keepWorkDir {
			defer os.RemoveAll(workDir)
		}
		buildOptions, bErr := resolveBuildOptions(cmd, &sizeOpts.buildFlagValues, remainingArgs, cfg, env)
		if bErr != nil {
			return bErr
		}
		buildOptions.PrintSize = false
		elfPath = filepath.Join(workDir, "firmware.elf")
		buildOptions.Output = elfPath
		if tuiEnabled() && !sizeOpts.jsonOut && !buildOptions.DebugLowering {
			bErr = tui.RunPipeline(ctx, tui.PipelineConfig{
				Action: "SIZE",
				Target: packageDisplayLabel(buildOptions.Packages),
				CPU:    buildOptions.Cpu,
				Float:  buildOptions.Float,
				Opt:    buildOptions.Optimization,
			}, func(sCtx context.Context, sink tui.PipelineSink) error {
				lw := attachSinkToBuildOptions(&buildOptions, sink, nil)
				defer lw.Flush()
				return builder.BuildPackages(sCtx, buildOptions)
			})
		} else {
			bErr = builder.BuildPackages(ctx, buildOptions)
		}
		if bErr != nil {
			return bErr
		}
		displayPath = "package"
		if len(remainingArgs) > 0 {
			displayPath = remainingArgs[0]
		}
	}

	meta, err := elfimg.ReadTargetMetadata(elfPath)
	if err != nil {
		return err
	}
	effectiveCPU := sizeOpts.cpu
	if !cmd.Flags().Changed("cpu") && effectiveCPU == "" && cfg != nil && cfg.CPU != "" {
		effectiveCPU = cfg.CPU
	}
	if meta == nil && effectiveCPU != "" {
		if env, envErr := builder.Environment(); envErr == nil {
			modDir := ""
			if cfg != nil && cfg.FallbackDir != "" {
				modDir = cfg.FallbackDir
			}
			floatMode := sizeOpts.float
			if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
				floatMode = cfg.Float
			}
			if resolved, rErr := builder.ResolveTargetMetadata(ctx, modDir, ".", effectiveCPU, floatMode, nil, env); rErr == nil {
				meta = resolved
			}
		}
	}

	extra := extraRegionsFromConfig(cfg, sizeOpts.flashLoaders)
	report, err := elfimg.AnalyzeSize(elfPath, meta, extra)
	if err != nil {
		return err
	}
	report.Path = displayPath

	if sizeOpts.jsonOut {
		enc := json.NewEncoder(jsonOut)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	if tuiEnabled() {
		fmt.Println(tui.RenderSizeReport(report, sizeOpts.showSections, tui.TerminalWidth()))
		return nil
	}
	report.PrintTable(os.Stdout, sizeOpts.showSections)
	return nil
}
