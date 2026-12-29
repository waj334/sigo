package langtest

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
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

// ParseShard parses a 1-indexed shard spec of the form "K/N" (1 <= K <= N).
// An empty spec returns (0, 0, nil), meaning no sharding.
func ParseShard(spec string) (index, total int, err error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return 0, 0, nil
	}
	parts := strings.Split(spec, "/")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("invalid lang-shard %q (want K/N, e.g. 1/3)", spec)
	}
	k, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
	n, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err1 != nil || err2 != nil || n < 1 || k < 1 || k > n {
		return 0, 0, fmt.Errorf("invalid lang-shard %q (want 1 <= K <= N)", spec)
	}
	return k, n, nil
}

// ShardCases returns the deterministic modulo slice of cases belonging to
// 1-indexed shard index/total. Modulo assignment spreads each suite and slow
// test evenly across shards.
func ShardCases(cases []TestCase, index, total int) []TestCase {
	if total <= 1 {
		return cases
	}
	out := make([]TestCase, 0, (len(cases)+total-1)/total)
	want := index - 1
	for i, tc := range cases {
		if i%total == want {
			out = append(out, tc)
		}
	}
	return out
}
