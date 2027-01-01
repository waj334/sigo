package builder

import (
	"os"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/compiler/cimport"
)

// IDECImportEnv holds the resolved target-accurate Clang, sysroot, stdlib,
// build-tag, and cache settings shared by `sigoc ide cstubs` and `sigoc lsp`.
type IDECImportEnv struct {
	CImport      cimport.Config
	ActiveTarget *ActiveTarget
	GOOS         string
	GOARCH       string
	StdlibRoots  []string
	StubsRoot    string
}

// ResolveIDECImportEnv resolves target-accurate cimport and stdlib settings
// matching `sigoc build` (bundled Clang, Clang builtin includes, target
// sysroot include directory, Clang target flags, active build tags, GOOS/GOARCH,
// and shared `cimport-v1` cache). When cpu is empty or cannot be resolved, it
// falls back gracefully to a Cortex-M7 hardfp default so standalone stdlib
// editing still works.
func ResolveIDECImportEnv(
	moduleDir string,
	env Env,
	cpu, floatMode string,
	userTags []string,
	noBootloader bool,
	cModules []cimport.CModuleConfig,
) (*IDECImportEnv, error) {
	sigoRoot := env.Value("SIGOROOT")
	hostGoRoot := env.Value("GOROOT")

	var clangPath string
	if tc, err := findToolchain(env); err == nil && tc.CC != "" {
		clangPath = tc.CC
	}
	if clangPath == "" && sigoRoot != "" {
		for _, cand := range []string{
			filepath.Join(sigoRoot, "bin", "clang"),
			filepath.Join(sigoRoot, "build", "llvm", "install", "bin", "clang"),
		} {
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				clangPath = cand
				break
			}
		}
	}
	if clangPath == "" {
		clangPath = "clang"
	}

	var active *ActiveTarget
	if strings.TrimSpace(cpu) != "" {
		fm := strings.TrimSpace(floatMode)
		if fm == "" {
			fm = "hardfp"
		}
		if resolved, err := ResolveActiveTarget(moduleDir, env, cpu, fm, userTags, noBootloader); err == nil {
			active = resolved
		}
	}

	var (
		targetFlags  []string
		includePaths []string
		tags         []string
		goarchVal    = "arm"
		triple       = "thumbv7em-unknown-none-eabi"
		fpuEnabled   = true
		sysrootOver  = ""
	)

	if active != nil {
		triple = active.Triple
		fpuEnabled = active.FPU != "" && active.FPU != "none" && active.FPU != "nofpu" && active.Float == "hardfp"
		sysrootOver = active.Sysroot
		targetFlags = clangTargetFlags(active.Triple, active.Core, active.FPU, active.Float, active.CFlags)
		tags = append([]string(nil), active.Tags...)
		if ga := GoArch(active.Arch); ga != "" {
			goarchVal = ga
		}
	} else {
		cpuLower := strings.ToLower(strings.TrimSpace(cpu))
		switch {
		case strings.Contains(cpuLower, "esp32s3") || strings.Contains(cpuLower, "esp32s2") || cpuLower == "esp32":
			triple = "xtensa-unknown-elf"
			sysrootOver = "xtensa-" + cpuLower
			fpuEnabled = false
			targetFlags = []string{"--target=" + triple, "-mcpu=" + cpuLower}
			tags = append(tags, "baremetal", "xtensa")
			goarchVal = "arm"
		case strings.Contains(cpuLower, "rv32") || strings.Contains(cpuLower, "esp32c3") || strings.Contains(cpuLower, "esp32c6"):
			triple = "riscv32-unknown-elf"
			sysrootOver = "rv32imac-ilp32"
			fpuEnabled = false
			targetFlags = []string{"--target=" + triple, "-march=rv32imac", "-mabi=ilp32"}
			tags = append(tags, "baremetal", "riscv")
			goarchVal = "riscv"
		default:
			targetFlags = []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard"}
			tags = append(tags, "baremetal", "arm", "cortexm", "cortexm7", "armv7em", "thumb", "thumb2", "fpu", "hardfp")
			goarchVal = "arm"
		}
		for _, t := range userTags {
			if tr := strings.ToLower(strings.TrimSpace(t)); tr != "" {
				tags = append(tags, tr)
			}
		}
	}

	if sigoRoot != "" {
		sysInc := filepath.Join(sigoRoot, "sysroots", sysrootName(triple, fpuEnabled, sysrootOver), "include")
		if st, err := os.Stat(sysInc); err == nil && st.IsDir() {
			includePaths = append(includePaths, sysInc)
		} else {
			fallbackInc := filepath.Join(sigoRoot, "sysroots", "armv7em-fp", "include")
			if st2, err2 := os.Stat(fallbackInc); err2 == nil && st2.IsDir() {
				includePaths = append(includePaths, fallbackInc)
			}
		}
	}
	if builtinInc := cachedClangBuiltinInclude(clangPath); builtinInc != "" {
		includePaths = append(includePaths, builtinInc)
	}

	var stdlibRoots []string
	seenStd := map[string]bool{}
	addStdRoot := func(dir string) {
		if dir == "" {
			return
		}
		clean := filepath.Clean(dir)
		if seenStd[clean] {
			return
		}
		if st, err := os.Stat(clean); err == nil && st.IsDir() {
			seenStd[clean] = true
			stdlibRoots = append(stdlibRoots, clean)
		}
	}
	if sigoRoot != "" {
		addStdRoot(filepath.Join(sigoRoot, "src"))
		addStdRoot(filepath.Join(sigoRoot, "root", "src"))
	}
	if hostGoRoot != "" {
		addStdRoot(filepath.Join(hostGoRoot, "src"))
	}

	cacheRoot := sigoCacheRoot(env)
	return &IDECImportEnv{
		CImport: cimport.Config{
			ClangPath:    clangPath,
			TargetFlags:  targetFlags,
			IncludePaths: includePaths,
			CModules:     cModules,
			CacheDir:     filepath.Join(cacheRoot, "cimport-v1"),
			Tags:         tags,
			PointerSize:  4,
		},
		ActiveTarget: active,
		GOOS:         "linux",
		GOARCH:       goarchVal,
		StdlibRoots:  stdlibRoots,
		StubsRoot:    filepath.Join(cacheRoot, "ide-cstubs"),
	}, nil
}
