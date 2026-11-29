package langtest

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// DefaultSuites lists all language test suites discovered under $GOROOT/test.
var DefaultSuites = []string{
	"core",
	"ken",
	"interface",
	"chan",
	"syntax",
	"typeparam",
	"fixedbugs",
}

// TestCase describes one discovered Go language test under $GOROOT/test.
type TestCase struct {
	RelPath   string    // e.g. "ken/array.go" or "closure.go"
	Suite     string    // e.g. "ken", "core", "typeparam", "fixedbugs"
	AbsPath   string    // full path to the test .go file
	DirPath   string    // non-empty for *dir actions: full path to <name>.dir
	OutPath   string    // non-empty if a companion <name>.out file exists
	Directive Directive // parsed test header
}

// Discover walks goTestDir for the requested suites and returns sorted
// TestCases. If suites is empty, DefaultSuites is used.
func Discover(goTestDir string, suites []string, filter string) ([]TestCase, error) {
	if len(suites) == 0 {
		suites = DefaultSuites
	}

	var cases []TestCase
	for _, suite := range suites {
		suite = strings.TrimSpace(suite)
		if suite == "" {
			continue
		}
		subDir := suite
		if suite == "core" {
			subDir = ""
		}
		dir := filepath.Join(goTestDir, subDir)
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, fmt.Errorf("read suite %q (%s): %w", suite, dir, err)
		}

		for _, entry := range entries {
			if entry.IsDir() {
				continue
			}
			name := entry.Name()
			if !strings.HasSuffix(name, ".go") {
				continue
			}
			if suite == "core" && name == "run.go" {
				continue
			}

			relPath := name
			if subDir != "" {
				relPath = subDir + "/" + name
			}
			if filter != "" && !strings.Contains(relPath, filter) {
				continue
			}

			tc, err := newCase(goTestDir, relPath, suite)
			if err != nil {
				return nil, err
			}
			cases = append(cases, tc)
		}
	}

	sort.Slice(cases, func(i, j int) bool {
		return cases[i].RelPath < cases[j].RelPath
	})
	return cases, nil
}
