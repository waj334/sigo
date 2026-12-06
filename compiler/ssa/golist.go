package ssa

import "strings"

// GoListConfig adjusts an environment and build tags for go list (and so
// golang.org/x/tools/go/packages), which accepts only the GOOS/GOARCH pairs
// of real Go ports. A 32-bit RISC-V target (GOARCH=riscv) is listed as
// GOARCH=arm, which has the same sizes, with the riscv tag set so _riscv.go
// files and //go:build riscv constraints still select. ARM-only files in
// SiGo's tree say //go:build !riscv. SiGo's own file filtering keeps using
// GOARCH=riscv. Other targets pass through unchanged.
func GoListConfig(env []string, tags []string) ([]string, []string) {
	out := make([]string, len(env))
	riscv := false
	for i, kv := range env {
		if kv == "GOARCH=riscv" {
			riscv = true
			kv = "GOARCH=arm"
		}
		out[i] = kv
	}
	if !riscv {
		return env, tags
	}
	for _, t := range tags {
		if t == "riscv" {
			return out, tags
		}
	}
	return out, append(append([]string(nil), tags...), "riscv")
}

// GoListTagsFlag spells tags as go list's -tags flag.
func GoListTagsFlag(tags []string) string {
	return "-tags=" + strings.Join(tags, ",")
}
