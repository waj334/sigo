package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/programmer"
)

var (
	idePeripheralsOpts buildFlagValues

	idePeripheralsCmd = &cobra.Command{
		Use:   "peripherals [target.yaml] [package]",
		Short: "List the target's peripherals, registers and fields",
		Long: `Print the memory-mapped peripherals of the target's chip, from its
platform.td: each peripheral's registers at their absolute addresses, their
bit fields with access modes, and the fields' named values. Arrays of
registers, subgroups and repeated peripheral blocks are expanded, each
element named with its index (Bank[1].CR).

The target comes from target.yaml (given, or found as 'sigoc build' finds it)
or from --cpu; --core selects a core of a multi-core target.yaml.`,
		Args: cobra.MaximumNArgs(2),
		Run: func(cmd *cobra.Command, args []string) {
			runJSON(func() (any, error) { return resolvePeripherals(cmd.Context(), cmd, args) })
		},
	}
)

func resolvePeripherals(ctx context.Context, cmd *cobra.Command, args []string) (*builder.PeripheralMap, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	env, err := builder.Environment()
	if err != nil {
		return nil, fmt.Errorf("toolchain error: %w", err)
	}
	opts := &idePeripheralsOpts
	yamlPath, pkgArgs, err := extractYAMLArg(opts, args)
	if err != nil {
		return nil, err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, pkgArgs)
	if err != nil {
		return nil, err
	}
	if cfg != nil && cfg.IsMultiCore() {
		cores, err := cfg.ExpandCores(opts.coreName)
		if err != nil {
			return nil, err
		}
		cfg = cores[0]
	}

	cpu := opts.cpu
	if !cmd.Flags().Changed("cpu") && cfg != nil && cfg.CPU != "" {
		cpu = cfg.CPU
	}
	if cpu == "" {
		return nil, errors.New("no target CPU specified: pass --cpu or a target.yaml with 'cpu:'")
	}
	var tags []string
	if cmd.Flags().Changed("tags") {
		tags = strings.Split(opts.tags, ",")
	} else if cfg != nil {
		tags = cfg.Tags
	}

	pkgDir := peripheralsPackageDir(cfg, pkgArgs)
	moduleDir, _ := findModuleRoot(pkgDir)
	tdPath, includes, err := builder.FindPlatformTD(ctx, moduleDir, pkgDir, cpu, tags, env)
	if err != nil {
		return nil, err
	}
	return builder.LoadPeripherals(tdPath, includes, cpu)
}

func peripheralsPackageDir(cfg *programmer.TargetConfigFile, pkgArgs []string) string {
	dir := ""
	switch {
	case len(pkgArgs) > 0:
		dir = pkgArgs[0]
	case cfg != nil && cfg.Package != "":
		dir = cfg.ResolvePackagePath(cfg.Package)
	case cfg != nil && cfg.FallbackDir != "":
		dir = cfg.FallbackDir
	default:
		dir, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(dir); err == nil {
		dir = abs
	}
	return dir
}

func init() {
	c := idePeripheralsCmd
	c.Flags().Bool("json", true, "print JSON (always on)")
	f := c.Flags()
	f.StringVar(&idePeripheralsOpts.cpu, "cpu", "", "target cpu (overrides target.yaml)")
	f.StringVarP(&idePeripheralsOpts.tags, "tags", "t", "", "build tags (overrides target.yaml)")
	f.StringVarP(&idePeripheralsOpts.configPath, "config", "c", "", "path to target YAML configuration file")
	f.StringVar(&idePeripheralsOpts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")
	f.StringVar(&idePeripheralsOpts.coreName, "core", "", "core of a multi-core target.yaml")
	ideCmd.AddCommand(c)
}
