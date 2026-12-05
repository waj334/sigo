package ssa

import (
	"os"
	"strings"
)

// goKnownOS and goKnownArch mirror go/build's lists of GOOS and GOARCH
// values that act as filename constraints (internal/syslist). "unix" is
// deliberately absent: like go/build, it is honored only in //go:build lines.
var goKnownOS = map[string]bool{
	"aix": true, "android": true, "darwin": true, "dragonfly": true,
	"freebsd": true, "hurd": true, "illumos": true, "ios": true, "js": true,
	"linux": true, "nacl": true, "netbsd": true, "openbsd": true,
	"plan9": true, "solaris": true, "wasip1": true, "windows": true,
	"zos": true,
}

var goKnownArch = map[string]bool{
	"386": true, "amd64": true, "amd64p32": true, "arm": true, "armbe": true,
	"arm64": true, "arm64be": true, "loong64": true, "mips": true,
	"mipsle": true, "mips64": true, "mips64le": true, "mips64p32": true,
	"mips64p32le": true, "ppc": true, "ppc64": true, "ppc64le": true,
	"riscv": true, "riscv64": true, "s390": true, "s390x": true,
	"sparc": true, "sparc64": true, "wasm": true,
}

// constrainedSourceExts are the (lower-cased) extensions of non-Go source
// files whose leading //go:build lines are honored, as go/build does for
// assembly and C sources.
var constrainedSourceExts = map[string]bool{
	".s": true, ".asm": true,
	".c": true, ".h": true,
	".cc": true, ".cpp": true, ".cxx": true, ".hh": true, ".hpp": true,
}

// knownFileTagSet returns the tags that act as filename constraints: Go's
// GOOS and GOARCH values, every tag some target could set (Config.KnownTags),
// and the active tags.
func (p *Program) knownFileTagSet(active map[string]bool) map[string]bool {
	known := make(map[string]bool, len(goKnownOS)+len(goKnownArch)+len(active))
	for t := range goKnownOS {
		known[t] = true
	}
	for t := range goKnownArch {
		known[t] = true
	}
	if p.Config != nil {
		for _, t := range p.Config.KnownTags {
			if t != "" {
				known[t] = true
			}
		}
	}
	for t := range active {
		known[t] = true
	}
	return known
}

// goodTargetFile reports whether a file name's suffix allows it in the build.
// It follows go/build's goodOSArchFile, with known target tags in place of
// GOOS/GOARCH: after dropping the extension and a trailing _test, a name
// ending in _<a>_<b> with both known needs both active, a name ending in
// _<a> with <a> known needs <a> active, and any other name is allowed. The
// part before the first '_' is never a constraint.
func goodTargetFile(name string, known, active map[string]bool) bool {
	name, _, _ = strings.Cut(name, ".")
	i := strings.Index(name, "_")
	if i < 0 {
		return true
	}
	l := strings.Split(name[i:], "_") // l[0] is always ""
	if n := len(l); n > 0 && l[n-1] == "test" {
		l = l[:n-1]
	}
	n := len(l)
	if n >= 2 && known[l[n-2]] && known[l[n-1]] {
		return active[l[n-2]] && active[l[n-1]]
	}
	if n >= 1 && known[l[n-1]] {
		return active[l[n-1]]
	}
	return true
}

// sourceFileConstraintsOK reports whether the //go:build lines at the top of
// a non-Go source file allow it in the build. Files of other types, and files
// that cannot be read, are not constrained here.
func sourceFileConstraintsOK(path, ext string, active map[string]bool) bool {
	if !constrainedSourceExts[ext] {
		return true
	}
	src, err := os.ReadFile(path)
	if err != nil {
		return true
	}
	return matchBuildConstraints(src, active)
}
