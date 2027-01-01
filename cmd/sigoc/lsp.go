package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/internal/version"
	"pkg.si-go.dev/sigo/lsp"
	"pkg.si-go.dev/sigo/programmer"
)

var lspOpts struct {
	configPath string
	coreName   string
	cpu        string
	floatMode  string
	tags       string
}

var lspCmd = &cobra.Command{
	Use:   "lsp",
	Short: "Run the SiGo Language Server Protocol (LSP) server over stdio",
	Long: `Run SiGo's native Language Server Protocol (LSP) server over stdin/stdout.
Provides live diagnostics, completion (Go + native C packages, lowercase C
symbols, Go reserved keyword C accessors, and //sigo: directives), hover
(including C struct layouts, offsets, bitfields, and #define constants),
go-to-definition (including jumping directly to C .h header declarations),
and formatting backed by internal/go/format (identical to 'sigoc fmt').`,
	Args: cobra.NoArgs,
	RunE: func(cmd *cobra.Command, args []string) error {
		cfg, err := buildLSPConfig()
		if err != nil {
			return err
		}
		srv := lsp.NewServer(cfg, os.Stdin, os.Stdout)
		return srv.Serve()
	},
}

func buildLSPConfig() (lsp.Config, error) {
	cwd, _ := os.Getwd()
	cfg := lsp.Config{
		RootDir:     cwd,
		PointerSize: 4,
		Version:     version.Short(),
	}
	for _, d := range ssa.Directives {
		cfg.Directives = append(cfg.Directives, lsp.DirectiveDoc{
			Name:     d.Name,
			Prefixes: d.Prefixes,
			Syntax:   d.Syntax,
			Doc:      d.Doc,
		})
	}

	// Load optional target.yaml for target CPU, float, tags, and cModules.
	yamlPath := lspOpts.configPath
	if yamlPath == "" && cwd != "" {
		cand := filepath.Join(cwd, "target.yaml")
		if _, statErr := os.Stat(cand); statErr == nil {
			yamlPath = cand
		}
	}
	var targetCfg *programmer.TargetConfigFile
	if yamlPath != "" {
		if loaded, lErr := programmer.LoadTargetConfig(yamlPath); lErr == nil {
			if cores, cErr := loaded.ExpandCores(lspOpts.coreName); cErr == nil && len(cores) > 0 {
				targetCfg = cores[0]
			} else {
				targetCfg = loaded
			}
		}
	}

	cpu := lspOpts.cpu
	if cpu == "" && targetCfg != nil {
		cpu = targetCfg.CPU
	}
	floatMode := lspOpts.floatMode
	if floatMode == "" && targetCfg != nil {
		floatMode = targetCfg.Float
	}
	var userTags []string
	var cModules []cimport.CModuleConfig
	noBootloader := false
	if targetCfg != nil {
		userTags = append(userTags, targetCfg.Tags...)
		if strings.EqualFold(strings.TrimSpace(targetCfg.GC), "none") {
			userTags = append(userTags, "nogc")
		}
		if targetCfg.Bootloader != nil && !*targetCfg.Bootloader {
			noBootloader = true
		}
		for _, m := range targetCfg.CModules {
			cModules = append(cModules, cimport.CModuleConfig{
				Name:        m.Name,
				IncludeDirs: m.IncludeDirs,
				Defines:     m.Defines,
				CFlags:      m.CFlags,
				Libs:        m.Libs,
				LDFlags:     m.LDFlags,
			})
		}
	}
	if lspOpts.tags != "" {
		for _, t := range strings.Split(lspOpts.tags, ",") {
			if tr := strings.TrimSpace(t); tr != "" {
				userTags = append(userTags, tr)
			}
		}
	}

	moduleDir := cwd
	if targetCfg != nil && targetCfg.Path != "" {
		moduleDir = filepath.Dir(targetCfg.Path)
	}
	if root, err := findModuleRoot(moduleDir); err == nil {
		moduleDir = root
	}

	env, err := builder.Environment()
	if err == nil {
		cfg.GoRoot = env.Value("SIGOROOT")
		if ideEnv, rErr := builder.ResolveIDECImportEnv(moduleDir, env, cpu, floatMode, userTags, noBootloader, cModules); rErr == nil && ideEnv != nil {
			cfg.ClangPath = ideEnv.CImport.ClangPath
			cfg.TargetFlags = ideEnv.CImport.TargetFlags
			cfg.IncludePaths = ideEnv.CImport.IncludePaths
			cfg.CModules = ideEnv.CImport.CModules
			cfg.CacheDir = ideEnv.CImport.CacheDir
			cfg.PointerSize = ideEnv.CImport.PointerSize
			cfg.Tags = ideEnv.CImport.Tags
			cfg.GOOS = ideEnv.GOOS
			cfg.GOARCH = ideEnv.GOARCH
			cfg.StdlibRoots = ideEnv.StdlibRoots
		}
	}

	if cfg.ClangPath == "" {
		cfg.ClangPath = "clang"
	}
	if cfg.GOOS == "" {
		cfg.GOOS = "linux"
	}
	if cfg.GOARCH == "" {
		cfg.GOARCH = "arm"
	}
	if cfg.ClangPath == "" {
		return cfg, fmt.Errorf("clang not found")
	}
	return cfg, nil
}

func init() {
	lspCmd.Flags().StringVarP(&lspOpts.configPath, "config", "c", "", "path to target.yaml configuration file")
	lspCmd.Flags().StringVar(&lspOpts.configPath, "target", "", "path to target.yaml configuration file (alias for --config)")
	lspCmd.Flags().StringVar(&lspOpts.coreName, "core", "", "select a single core from a multi-core target.yaml")
	lspCmd.Flags().StringVar(&lspOpts.cpu, "cpu", "", "target CPU name")
	lspCmd.Flags().StringVar(&lspOpts.floatMode, "float", "", "floating-point mode (softfp, hardfp)")
	lspCmd.Flags().StringVarP(&lspOpts.tags, "tags", "t", "", "comma-separated build tags")
	sigoCmd.AddCommand(lspCmd)
}
