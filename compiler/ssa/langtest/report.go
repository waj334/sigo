package langtest

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

type suiteStats struct {
	Suite      string
	Total      int
	Applicable int
	Pass       int
	XFail      int
	Skip       int
}

type bucket struct {
	Signature string
	Count     int
	Sample    string
}

// FormatSummary renders a concise human-readable parity summary for terminal
// output.
func FormatSummary(stage Stage, goVersion string, results []Result, diff Diff) string {
	stats, total := computeSuiteStats(results)
	var b strings.Builder

	fmt.Fprintf(&b, "\n=== SiGo Go Language Parity Summary (stage=%s, go=%s) ===\n", stage, goVersion)
	fmt.Fprintf(&b, "%-12s %6s %6s %6s %6s %8s\n", "Suite", "Total", "Applic", "Pass", "XFail", "Parity")
	fmt.Fprintf(&b, "%-12s %6s %6s %6s %6s %8s\n", "-----", "-----", "------", "----", "-----", "------")
	for _, s := range stats {
		fmt.Fprintf(&b, "%-12s %6d %6d %6d %6d %7.1f%%\n",
			s.Suite, s.Total, s.Applicable, s.Pass, s.XFail, pct(s.Pass, s.Applicable))
	}
	fmt.Fprintf(&b, "%-12s %6s %6s %6s %6s %8s\n", "-----", "-----", "------", "----", "-----", "------")
	fmt.Fprintf(&b, "%-12s %6d %6d %6d %6d %7.1f%%\n",
		"TOTAL", total.Total, total.Applicable, total.Pass, total.XFail, pct(total.Pass, total.Applicable))

	if len(diff.Regressions) > 0 || len(diff.Progressions) > 0 || len(diff.NewTests) > 0 {
		fmt.Fprintf(&b, "\nBaseline diff: regressions=%d, progressions(XPASS)=%d, new=%d\n",
			len(diff.Regressions), len(diff.Progressions), len(diff.NewTests))
	}

	topFailures := topBuckets(results, StatusXFail, 10)
	if len(topFailures) > 0 {
		b.WriteString("\nTop failure buckets:\n")
		for _, bk := range topFailures {
			fmt.Fprintf(&b, "  %4d  %s  (e.g. %s)\n", bk.Count, bk.Signature, bk.Sample)
		}
	}
	return b.String()
}

// WriteMarkdownReport writes a detailed parity scorecard to path (PARITY.md).
func WriteMarkdownReport(path string, stage Stage, goVersion string, results []Result) error {
	stats, total := computeSuiteStats(results)
	var b strings.Builder

	b.WriteString("# SiGo Go Language Parity Report\n\n")
	fmt.Fprintf(&b, "- **Go test suite version:** `%s` (`$GOROOT/test`)\n", goVersion)
	fmt.Fprintf(&b, "- **Target stage:** `%s`\n", stage)
	fmt.Fprintf(&b, "- **Overall parity:** **%d / %d (%.1f%%)** applicable tests passing (%d skipped)\n\n",
		total.Pass, total.Applicable, pct(total.Pass, total.Applicable), total.Skip)

	b.WriteString("## Parity by Suite\n\n")
	b.WriteString("| Suite | Total | Applicable | Pass | XFail | Skip | Parity |\n")
	b.WriteString("|---|---:|---:|---:|---:|---:|---:|\n")
	for _, s := range stats {
		fmt.Fprintf(&b, "| `%s` | %d | %d | %d | %d | %d | %.1f%% |\n",
			s.Suite, s.Total, s.Applicable, s.Pass, s.XFail, s.Skip, pct(s.Pass, s.Applicable))
	}
	fmt.Fprintf(&b, "| **TOTAL** | **%d** | **%d** | **%d** | **%d** | **%d** | **%.1f%%** |\n\n",
		total.Total, total.Applicable, total.Pass, total.XFail, total.Skip, pct(total.Pass, total.Applicable))

	// Failure step breakdown.
	stepCounts := map[FailStage]int{}
	for _, r := range results {
		if r.Status == StatusXFail {
			stepCounts[r.Step]++
		}
	}
	if len(stepCounts) > 0 {
		b.WriteString("## Failures by Pipeline Step\n\n")
		b.WriteString("| Step | Count |\n|---|---:|\n")
		orderedSteps := []FailStage{
			StepParse, StepTypecheck, StepSiGoCheck, StepErrorCheck,
			StepSSA, StepMLIRVerify, StepGoIRLower, StepLLVMVerify,
			StepQEMUBuild, StepQEMURun,
		}
		for _, st := range orderedSteps {
			if c := stepCounts[st]; c > 0 {
				fmt.Fprintf(&b, "| `%s` | %d |\n", st, c)
			}
		}
		b.WriteString("\n")
	}

	// Top failure signature clusters.
	topFail := topBuckets(results, StatusXFail, 25)
	if len(topFail) > 0 {
		b.WriteString("## Top Failure Signatures\n\n")
		b.WriteString("| Count | Signature | Example |\n|---:|---|---|\n")
		for _, bk := range topFail {
			fmt.Fprintf(&b, "| %d | `%s` | `%s` |\n", bk.Count, escapeMD(bk.Signature), bk.Sample)
		}
		b.WriteString("\n")
	}

	// Skip reason breakdown (including missing stdlib packages).
	topSkip := topBuckets(results, StatusSkip, 25)
	if len(topSkip) > 0 {
		b.WriteString("## Skipped Tests Breakdown\n\n")
		b.WriteString("| Count | Reason | Example |\n|---:|---|---|\n")
		for _, bk := range topSkip {
			fmt.Fprintf(&b, "| %d | `%s` | `%s` |\n", bk.Count, escapeMD(bk.Signature), bk.Sample)
		}
		b.WriteString("\n")
	}

	return os.WriteFile(path, []byte(b.String()), 0644)
}

func computeSuiteStats(results []Result) ([]suiteStats, suiteStats) {
	byName := map[string]*suiteStats{}
	var order []string
	var total suiteStats
	total.Suite = "TOTAL"

	for _, r := range results {
		st, ok := byName[r.Suite]
		if !ok {
			st = &suiteStats{Suite: r.Suite}
			byName[r.Suite] = st
			order = append(order, r.Suite)
		}
		st.Total++
		total.Total++
		switch r.Status {
		case StatusPass:
			st.Applicable++
			st.Pass++
			total.Applicable++
			total.Pass++
		case StatusXFail:
			st.Applicable++
			st.XFail++
			total.Applicable++
			total.XFail++
		case StatusSkip:
			st.Skip++
			total.Skip++
		}
	}

	out := make([]suiteStats, 0, len(order))
	for _, name := range DefaultSuites {
		if st, ok := byName[name]; ok {
			out = append(out, *st)
			delete(byName, name)
		}
	}
	var extra []string
	for name := range byName {
		extra = append(extra, name)
	}
	sort.Strings(extra)
	for _, name := range extra {
		out = append(out, *byName[name])
	}
	return out, total
}

func topBuckets(results []Result, status Status, limit int) []bucket {
	counts := map[string]*bucket{}
	for _, r := range results {
		if r.Status != status {
			continue
		}
		sig := r.Signature
		if sig == "" {
			sig = string(r.Step)
		}
		bk, ok := counts[sig]
		if !ok {
			bk = &bucket{Signature: sig, Sample: r.Path}
			counts[sig] = bk
		}
		bk.Count++
	}
	out := make([]bucket, 0, len(counts))
	for _, bk := range counts {
		out = append(out, *bk)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Signature < out[j].Signature
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

func pct(n, d int) float64 {
	if d == 0 {
		return 100.0
	}
	return 100.0 * float64(n) / float64(d)
}

func escapeMD(s string) string {
	s = strings.ReplaceAll(s, "`", "'")
	s = strings.ReplaceAll(s, "|", "\\|")
	return s
}
