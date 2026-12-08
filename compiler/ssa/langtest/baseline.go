package langtest

import (
	"bufio"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"
)

// Stage identifies the target compilation/execution depth of a test run.
type Stage string

const (
	StageTypecheck Stage = "typecheck"
	StageSSA       Stage = "ssa"
	StageLower     Stage = "lower"
	StageRun       Stage = "run"
)

// ParseStage parses a CLI stage flag value.
func ParseStage(s string) (Stage, error) {
	switch Stage(strings.ToLower(strings.TrimSpace(s))) {
	case StageTypecheck:
		return StageTypecheck, nil
	case StageSSA:
		return StageSSA, nil
	case StageLower, "":
		return StageLower, nil
	case StageRun:
		return StageRun, nil
	default:
		return "", fmt.Errorf("invalid lang-stage %q (want: typecheck, ssa, lower, run)", s)
	}
}

// FailStage identifies the fine-grained pipeline step where a test stopped or
// succeeded. Ordered monotonically from earliest to latest step.
type FailStage string

const (
	StepSkip       FailStage = "skip"
	StepParse      FailStage = "parse"
	StepTypecheck  FailStage = "typecheck"
	StepSiGoCheck  FailStage = "sigo_check"
	StepErrorCheck FailStage = "errorcheck"
	StepSSA        FailStage = "ssa"
	StepMLIRVerify FailStage = "mlir_verify"
	StepGoIRLower  FailStage = "goir_lower"
	StepLLVMVerify FailStage = "llvm_verify"
	StepQEMUBuild  FailStage = "qemu_build"
	StepQEMURun    FailStage = "qemu_run"
	StepDone       FailStage = "done"
)

func stepRank(s FailStage) int {
	switch s {
	case StepSkip:
		return 0
	case StepParse:
		return 1
	case StepTypecheck:
		return 2
	case StepSiGoCheck:
		return 3
	case StepErrorCheck:
		return 4
	case StepSSA:
		return 5
	case StepMLIRVerify:
		return 6
	case StepGoIRLower:
		return 7
	case StepLLVMVerify:
		return 8
	case StepQEMUBuild:
		return 9
	case StepQEMURun:
		return 10
	case StepDone:
		return 11
	default:
		return 0
	}
}

func stageMaxStep(st Stage) FailStage {
	switch st {
	case StageTypecheck:
		return StepErrorCheck
	case StageSSA:
		return StepMLIRVerify
	case StageLower:
		return StepLLVMVerify
	case StageRun:
		return StepQEMURun
	default:
		return StepLLVMVerify
	}
}

// Status is the high-level outcome of a single test.
type Status string

const (
	StatusPass  Status = "pass"
	StatusXFail Status = "xfail"
	StatusSkip  Status = "skip"
)

// Result captures the full outcome of executing one Go language test.
type Result struct {
	Path      string
	Suite     string
	Action    Action
	Status    Status
	Step      FailStage // failure step when Status==xfail, StepDone when pass, StepSkip when skip
	Signature string    // normalized failure or skip bucket
	Detail    string    // full un-normalized diagnostic (not stored in baseline.tsv)
	Duration  time.Duration
}

// BaselineEntry is one persisted row in baseline.tsv.
type BaselineEntry struct {
	Path      string
	Action    Action
	Status    Status
	Step      FailStage
	Signature string
}

// baselineGoVersionPrefix starts the header line that records the Go version
// whose $GOROOT/test produced the baseline.
const baselineGoVersionPrefix = "# go: "

// LoadBaseline reads a sorted TSV baseline file and the Go version recorded in
// its header ("" if it records none). If the file does not exist, an empty map,
// an empty version and a nil error are returned.
func LoadBaseline(path string) (entries map[string]BaselineEntry, goVersion string, err error) {
	entries = map[string]BaselineEntry{}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return entries, "", nil
		}
		return nil, "", err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := scanner.Text()
		if v, ok := strings.CutPrefix(line, baselineGoVersionPrefix); ok {
			goVersion = strings.TrimSpace(v)
			continue
		}
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 4 {
			return nil, "", fmt.Errorf("%s:%d: malformed baseline row (%d columns)", path, lineNo, len(parts))
		}
		var sig string
		if len(parts) >= 5 {
			sig = parts[4]
		}
		entries[parts[0]] = BaselineEntry{
			Path:      parts[0],
			Action:    Action(parts[1]),
			Status:    Status(parts[2]),
			Step:      FailStage(parts[3]),
			Signature: sig,
		}
	}
	return entries, goVersion, scanner.Err()
}

// SaveBaseline writes results to path in sorted, git-diff-friendly TSV format,
// recording goVersion as the Go version the results were produced with.
func SaveBaseline(path string, targetStage Stage, goVersion string, results []Result) error {
	sorted := make([]Result, len(results))
	copy(sorted, results)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Path < sorted[j].Path
	})

	var b strings.Builder
	fmt.Fprintf(&b, "# Go language parity baseline (stage=%s)\n", targetStage)
	fmt.Fprintf(&b, "%s%s\n", baselineGoVersionPrefix, goVersion)
	b.WriteString("# path\taction\tstatus\tstep\tsignature\n")
	for _, r := range sorted {
		sig := strings.ReplaceAll(r.Signature, "\t", " ")
		sig = strings.ReplaceAll(sig, "\n", " ")
		fmt.Fprintf(&b, "%s\t%s\t%s\t%s\t%s\n", r.Path, r.Action, r.Status, r.Step, sig)
	}
	return os.WriteFile(path, []byte(b.String()), 0644)
}

// Diff summarizes baseline comparison outcomes.
type Diff struct {
	Regressions  []Result // previously passed this stage, now fails
	Progressions []Result // previously failed this stage, now passes (XPASS)
	NewTests     []Result // not present in baseline
}

// CompareBaseline compares current results at targetStage against baseline.
// Because baseline records the exact pipeline step where an xfail occurred,
// running an earlier stage (e.g. -lang-stage=ssa) still catches regressions on
// tests that previously passed SSA even if they later xfailed in GoIR lowering.
func CompareBaseline(baseline map[string]BaselineEntry, targetStage Stage, results []Result) Diff {
	var diff Diff
	if len(baseline) == 0 {
		return diff
	}
	targetRank := stepRank(stageMaxStep(targetStage))

	for _, r := range results {
		base, ok := baseline[r.Path]
		if !ok {
			if r.Status != StatusSkip {
				diff.NewTests = append(diff.NewTests, r)
			}
			continue
		}

		if r.Status == StatusSkip {
			continue
		}

		// Did the baseline expect this test to pass up through targetStage?
		expectedPassAtStage := base.Status == StatusPass ||
			(base.Status == StatusXFail && stepRank(base.Step) > targetRank)

		switch {
		case expectedPassAtStage && r.Status == StatusXFail:
			diff.Regressions = append(diff.Regressions, r)
		case base.Status == StatusXFail && !expectedPassAtStage && r.Status == StatusPass:
			diff.Progressions = append(diff.Progressions, r)
		}
	}
	return diff
}

var (
	absPathRe   = regexp.MustCompile(`/[A-Za-z0-9_.\-/]+\.(?:go|cpp|cxx|h|c|mlir|ll)(?::\d+(?::\d+)?)?`)
	hexAddrRe   = regexp.MustCompile(`0x[0-9a-fA-F]+`)
	ssaValRe    = regexp.MustCompile(`%[0-9]+`)
	multiSpaceR = regexp.MustCompile(`\s+`)
)

// NormalizeSignature turns a raw error or panic message into a concise, stable
// bucket key for parity clustering and baseline tracking.
func NormalizeSignature(step FailStage, raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return string(step)
	}
	// Take the first informative line.
	if nl := strings.IndexByte(s, '\n'); nl >= 0 {
		s = strings.TrimSpace(s[:nl])
	}
	// Extract MLIR assertion text cleanly if present.
	if idx := strings.Index(s, "error: assertion "); idx >= 0 {
		s = s[idx:]
	}
	s = absPathRe.ReplaceAllString(s, "<file>")
	s = hexAddrRe.ReplaceAllString(s, "<addr>")
	s = ssaValRe.ReplaceAllString(s, "%N")
	s = multiSpaceR.ReplaceAllString(s, " ")
	if len(s) > 140 {
		s = s[:140] + "..."
	}
	return fmt.Sprintf("%s: %s", step, s)
}

// MergeBaseline returns the current results plus every baseline entry that
// was not re-run (e.g. because of a suite or filter restriction), so updating
// the baseline from a partial run never drops other tests.
func MergeBaseline(baseline map[string]BaselineEntry, results []Result) []Result {
	ran := make(map[string]bool, len(results))
	merged := make([]Result, 0, len(baseline)+len(results))
	for _, r := range results {
		ran[r.Path] = true
		merged = append(merged, r)
	}
	for path, e := range baseline {
		if ran[path] {
			continue
		}
		suite := "core"
		if i := strings.LastIndexByte(path, '/'); i >= 0 {
			suite = path[:i]
		}
		merged = append(merged, Result{
			Path:      path,
			Suite:     suite,
			Action:    e.Action,
			Status:    e.Status,
			Step:      e.Step,
			Signature: e.Signature,
		})
	}
	return merged
}
