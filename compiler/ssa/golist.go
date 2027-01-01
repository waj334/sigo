package ssa

import "strings"

// goListAliases are the GOARCH values SiGo targets that go list does not
// know, each with the tag that stands in for it. go list (and so
// golang.org/x/tools/go/packages) accepts only the GOOS/GOARCH pairs of real
// Go ports, so these targets are listed as GOARCH=arm, which has the same
// sizes, with the tag set so _<arch>.go files carrying a matching
// //go:build line and //go:build <arch> constraints still select. ARM-only
// files in SiGo's tree say //go:build !riscv && !xtensa.
var goListAliases = map[string]string{
	"riscv":  "riscv",  // 32-bit RISC-V
	"xtensa": "xtensa", // Xtensa (ESP32, ESP32-S2, ESP32-S3)
}

// GoListConfig adjusts an environment and build tags for go list. A target
// whose GOARCH go list rejects (see goListAliases) is listed as GOARCH=arm
// with its architecture tag added; SiGo's own file filtering keeps using the
// real GOARCH. CGO_ENABLED=1 is always set so go list includes CgoFiles and
// honors //go:build cgo constraints without invoking cmd/cgo (callers omit
// packages.NeedCompiledGoFiles).
func GoListConfig(env []string, tags []string) ([]string, []string) {
	out := make([]string, 0, len(env)+1)
	tag := ""
	hasCGO := false
	for _, kv := range env {
		if arch, ok := strings.CutPrefix(kv, "GOARCH="); ok {
			if t, aliased := goListAliases[arch]; aliased {
				tag = t
				kv = "GOARCH=arm"
			}
		} else if strings.HasPrefix(kv, "CGO_ENABLED=") {
			kv = "CGO_ENABLED=1"
			hasCGO = true
		}
		out = append(out, kv)
	}
	if !hasCGO {
		out = append(out, "CGO_ENABLED=1")
	}
	if tag == "" {
		return out, tags
	}
	for _, t := range tags {
		if t == tag {
			return out, tags
		}
	}
	return out, append(append([]string(nil), tags...), tag)
}

// GoListTagsFlag spells tags as go list's -tags flag.
func GoListTagsFlag(tags []string) string {
	return "-tags=" + strings.Join(tags, ",")
}
