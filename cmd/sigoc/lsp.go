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

	env, err := builder.Environment()
	if err == nil {
		sigoRoot := env.Value("SIGOROOT")
		cfg.GoRoot = sigoRoot
		for _, cand := range []string{
			filepath.Join(sigoRoot, "bin", "clang"),
			filepath.Join(sigoRoot, "build", "llvm", "install", "bin", "clang"),
		} {
			if st, statErr := os.Stat(cand); statErr == nil && !st.IsDir() {
				cfg.ClangPath = cand
				break
			}
		}
		// Default ARM Cortex-M7 sysroot include path if present; refined by
		// target.yaml / --cpu below when available.
		defaultSysInc := filepath.Join(sigoRoot, "sysroots", "armv7em-fp", "include")
		if st, statErr := os.Stat(defaultSysInc); statErr == nil && st.IsDir() {
			cfg.IncludePaths = append(cfg.IncludePaths, defaultSysInc)
		}
		if home, hErr := os.UserCacheDir(); hErr == nil {
			cfg.CacheDir = filepath.Join(home, "sigo", "cimport-v1")
		}
	}
	if cfg.ClangPath == "" {
		cfg.ClangPath = "clang"
	}

	// Load optional target.yaml for target CPU, tags, and cModules.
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
	if targetCfg != nil {
		cfg.Tags = append(cfg.Tags, targetCfg.Tags...)
		for _, m := range targetCfg.CModules {
			cfg.CModules = append(cfg.CModules, cimport.CModuleConfig{
				Name:        m.Name,
				IncludeDirs: m.IncludeDirs,
				Defines:     m.Defines,
				CFlags:      m.CFlags,
				LDFlags:     m.LDFlags,
			})
		}
	}
	if lspOpts.tags != "" {
		for _, t := range strings.Split(lspOpts.tags, ",") {
			if tr := strings.TrimSpace(t); tr != "" {
				cfg.Tags = append(cfg.Tags, tr)
			}
		}
	}

	// Choose Clang target flags matching the target architecture.
	cpuLower := strings.ToLower(cpu)
	switch {
	case strings.Contains(cpuLower, "esp32s3") || strings.Contains(cpuLower, "esp32s2") || cpuLower == "esp32":
		cfg.TargetFlags = []string{"--target=xtensa-unknown-elf", "-mcpu=" + cpuLower}
		cfg.Tags = append(cfg.Tags, "xtensa")
	case strings.Contains(cpuLower, "rv32") || strings.Contains(cpuLower, "esp32c3") || strings.Contains(cpuLower, "esp32c6"):
		cfg.TargetFlags = []string{"--target=riscv32-unknown-elf", "-march=rv32imac", "-mabi=ilp32"}
		cfg.Tags = append(cfg.Tags, "riscv")
		if cfg.GoRoot != "" {
			rvInc := filepath.Join(cfg.GoRoot, "sysroots", "rv32imac-ilp32", "include")
			if st, statErr := os.Stat(rvInc); statErr == nil && st.IsDir() {
				cfg.IncludePaths = []string{rvInc}
			}
		}
	default:
		cfg.TargetFlags = []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7"}
		cfg.Tags = append(cfg.Tags, "arm", "cortexm", "cortexm7", "armv7em", "thumb", "fpu", "hardfp")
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
