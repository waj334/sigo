package builder

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

type Toolchain struct {
	CC      string
	LD      string
	ObjCopy string
}

// FindToolchain resolves the cross C compiler, linker, and objcopy binaries.
func FindToolchain(env Env) (Toolchain, error) {
	return findToolchain(env)
}

func findToolchain(env Env) (Toolchain, error) {
	bundled := bundledToolDirs(env)

	cc, err := findTool(env, "CC", bundled, "clang", "gcc")
	if err != nil {
		return Toolchain{}, err
	}
	ld, err := findTool(env, "LD", bundled, "ld.lld", "ld")
	if err != nil {
		return Toolchain{}, err
	}
	objcopy, err := findTool(env, "OBJCOPY", bundled, "llvm-objcopy", "objcopy")
	if err != nil {
		return Toolchain{}, err
	}
	return Toolchain{
		CC:      cc,
		LD:      ld,
		ObjCopy: objcopy,
	}, nil
}

// findTool resolves one cross-compilation tool in priority order:
//  1. Explicit SiGo override SIGO_<envVar> (SIGO_CC, SIGO_LD, SIGO_OBJCOPY)
//  2. Bundled tool shipped alongside sigoc or in $SIGOROOT/bin (so host shell
//     CC/LD settings such as CC=gcc or stock clang without Xtensa never shadow
//     SiGo's bundled multi-target LLVM toolchain)
//  3. Generic envVar (CC, LD, OBJCOPY) when no bundled toolchain is present
//  4. Newest versioned preferred tool on PATH, else fallback on PATH.
func findTool(env Env, envVar string, bundled []string, preferred, fallback string) (string, error) {
	if v := env.Value("SIGO_" + envVar); v != "" {
		return v, nil
	}
	for _, dir := range bundled {
		p := filepath.Join(dir, preferred+exeSuffix())
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p, nil
		}
	}
	if v := env.Value(envVar); v != "" {
		return v, nil
	}
	if p, err := findVersionedExecutable(preferred, "-"); err == nil {
		return p, nil
	}
	return findVersionedExecutable(fallback, "-")
}

// linkerFlavorArgs returns the arguments that pick ld.lld's GNU flavor
// when ld names lld's generic driver ("lld" or "lld-<version>"), which
// refuses to link without one. ld.lld and other linkers need none.
func linkerFlavorArgs(ld string) []string {
	name := filepath.Base(ld)
	if runtime.GOOS == "windows" {
		// Windows file names ignore case: LLD.EXE is lld.exe.
		name = strings.ToLower(name)
	}
	name = strings.TrimSuffix(name, exeSuffix())
	version, versioned := strings.CutPrefix(name, "lld-")
	if name == "lld" || versioned && version != "" && strings.Trim(version, "0123456789.") == "" {
		return []string{"-flavor", "gnu"}
	}
	return nil
}

// bundledToolDirs returns where a SiGo release ships clang, ld.lld and
// llvm-objcopy: the directory holding the running sigoc, then $SIGOROOT/bin.
// Development builds ship none, so their lookup falls through to PATH.
func bundledToolDirs(env Env) []string {
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		if resolved, err := filepath.EvalSymlinks(exe); err == nil {
			exe = resolved
		}
		dirs = append(dirs, filepath.Dir(exe))
	}
	if root := env.Value("SIGOROOT"); root != "" {
		if d := filepath.Join(root, "bin"); len(dirs) == 0 || d != dirs[0] {
			dirs = append(dirs, d)
		}
	}
	return dirs
}

func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}

func findVersionedExecutable(cmd string, sep string) (string, error) {
	pathEnv := os.Getenv("PATH")
	paths := strings.Split(pathEnv, string(os.PathListSeparator))

	var exe string
	for _, pathPrefix := range paths {
		wildcard := filepath.Join(pathPrefix, cmd) + sep + "*"
		if versions, err := filepath.Glob(wildcard); err == nil {
			maxVersion := 0
			for _, version := range versions {
				s := strings.Split(version, cmd+sep)
				if len(s) > 1 {
					if v, err := strconv.Atoi(s[1]); err == nil && v > maxVersion {
						maxVersion = v
						exe = version
					}
				} else {
					// Just use this version directly.
					exe = version
				}
			}
		}
	}

	if len(exe) != 0 {
		return exe, nil
	}

	if plain, err := exec.LookPath(cmd); err == nil {
		return plain, nil
	}

	return "", fmt.Errorf("could not find executable for %s", cmd)
}

// clangTargetFlags returns the clang flags that select the target. An
// architecture that lists its own cflags (Architecture.cflags in the chip
// module's base.td, e.g. -march/-mabi for RISC-V) gets exactly those after
// --target; otherwise the flags are derived for Cortex-M.
func clangTargetFlags(
	triple string,
	cpu string,
	fpu string,
	floatMode string,
	cflags []string,
) []string {
	args := []string{
		"--target=" + triple,
	}

	if len(cflags) > 0 {
		return append(args, cflags...)
	}

	if cpu != "" {
		args = append(args, "-mcpu="+cpu)
	}

	// Cortex-M always executes Thumb instructions.
	args = append(args, "-mthumb")

	if fpu != "" && fpu != "nofpu" && floatMode == "hardfp" {
		args = append(
			args,
			"-mfpu="+fpu,
			"-mfloat-abi=hard",
		)
	} else {
		args = append(args, "-mfloat-abi=soft")
	}

	return args
}
