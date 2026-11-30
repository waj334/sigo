package langtest

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// LoadCase builds the TestCase for a single test identified by its path
// relative to goTestDir (e.g. "ken/array.go"), as Discover would.
func LoadCase(goTestDir, relPath string) (TestCase, error) {
	relPath = filepath.ToSlash(relPath)
	suite := "core"
	if dir := filepath.ToSlash(filepath.Dir(relPath)); dir != "." {
		suite = dir
	}
	return newCase(goTestDir, relPath, suite)
}

// upstreamTypes2Skips are tests excluded by Go's own cmd/internal/testdir
// (types2Failures / types2Failures32Bit) because Go 1.18+ types2 intentionally
// differs from the Go 1.17 errorcheck expectations in those files.
var upstreamTypes2Skips = map[string]bool{
	"shift1.go":               true,
	"fixedbugs/issue20233.go": true,
	"fixedbugs/issue20245.go": true,
	"fixedbugs/issue31053.go": true,
}

func newCase(goTestDir, relPath, suite string) (TestCase, error) {
	absPath := filepath.Join(goTestDir, filepath.FromSlash(relPath))
	d, err := ParseDirectiveFile(absPath)
	if err != nil {
		return TestCase{}, fmt.Errorf("parse directive %s: %w", relPath, err)
	}
	if d.SkipReason == "" && upstreamTypes2Skips[relPath] {
		d.SkipReason = "upstream_skip"
	}
	tc := TestCase{
		RelPath:   relPath,
		Suite:     suite,
		AbsPath:   absPath,
		Directive: d,
	}
	stem := strings.TrimSuffix(absPath, ".go")
	if d.Action.IsDirAction() {
		if st, err := os.Stat(stem + ".dir"); err == nil && st.IsDir() {
			tc.DirPath = stem + ".dir"
		}
	}
	if st, err := os.Stat(stem + ".out"); err == nil && !st.IsDir() {
		tc.OutPath = stem + ".out"
	}
	return tc, nil
}

var packageClauseRe = regexp.MustCompile(`(?m)^package ([\p{Lu}\p{Ll}\w]+)`)

// PackageName returns the package name declared by the Go file at path.
func PackageName(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	m := packageClauseRe.FindSubmatch(b)
	if m == nil {
		return "", fmt.Errorf("cannot find package name in %s", path)
	}
	return string(m[1]), nil
}
