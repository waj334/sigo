package langtest

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseDirectiveLines(t *testing.T) {
	tests := []struct {
		name       string
		lines      []string
		wantAction Action
		wantSkip   string
	}{
		{
			name:       "simple run",
			lines:      []string{"// run", "", "package main"},
			wantAction: ActionRun,
			wantSkip:   "",
		},
		{
			name:       "errorcheck language",
			lines:      []string{"// errorcheck", "", "package p"},
			wantAction: ActionErrorCheck,
			wantSkip:   "",
		},
		{
			name:       "errorcheck gc escape flags skipped",
			lines:      []string{"// errorcheck -0 -m -l", "", "package p"},
			wantAction: ActionErrorCheck,
			wantSkip:   "gc_flag",
		},
		{
			name:       "amd64 build tag skipped",
			lines:      []string{"// run", "//go:build amd64", "package main"},
			wantAction: ActionRun,
			wantSkip:   "buildtag",
		},
		{
			name:       "arm build tag accepted",
			lines:      []string{"//go:build arm && linux", "// compile", "package p"},
			wantAction: ActionCompile,
			wantSkip:   "",
		},
		{
			name:       "codegen-only flags ignored for run",
			lines:      []string{"// run -gcflags=-l -d=ssa/check/on", "package main"},
			wantAction: ActionRun,
			wantSkip:   "",
		},
		{
			name:       "panic debug flag accepted for errorcheck",
			lines:      []string{"// errorcheck -d=panic", "package p"},
			wantAction: ActionErrorCheck,
			wantSkip:   "",
		},
		{
			name:       "nil-check remarks skipped for errorcheck",
			lines:      []string{"// errorcheck -0 -d=nil", "package p"},
			wantAction: ActionErrorCheck,
			wantSkip:   "gc_flag",
		},
		{
			name:       "language version flag skipped",
			lines:      []string{"// compile -lang=go1.17", "package p"},
			wantAction: ActionCompile,
			wantSkip:   "gc_flag",
		},
		{
			name:       "asmcheck skipped",
			lines:      []string{"// asmcheck", "package p"},
			wantAction: ActionAsmCheck,
			wantSkip:   "asmcheck",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ParseDirectiveLines(tc.lines)
			if got.Action != tc.wantAction {
				t.Fatalf("Action = %q, want %q", got.Action, tc.wantAction)
			}
			if got.SkipReason != tc.wantSkip {
				t.Fatalf("SkipReason = %q, want %q", got.SkipReason, tc.wantSkip)
			}
		})
	}
}

func TestParseExpectedErrors(t *testing.T) {
	src := []byte(`package p
var x int = "hi" // ERROR "cannot use|incompatible"
var y = z        // GC_ERROR "undefined"
`)
	errs, err := ParseExpectedErrors("p.go", src)
	if err != nil {
		t.Fatalf("ParseExpectedErrors: %v", err)
	}
	if len(errs) != 2 {
		t.Fatalf("got %d expected errors, want 2", len(errs))
	}
	if errs[0].Line != 2 || !errs[0].Patterns[0].MatchString("cannot use \"hi\"") {
		t.Fatalf("unexpected first error: %+v", errs[0])
	}
	if errs[1].Line != 3 || !errs[1].Patterns[0].MatchString("undefined: z") {
		t.Fatalf("unexpected second error: %+v", errs[1])
	}
}

func TestBaselineRoundTripAndStageComparison(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "baseline.tsv")

	initial := []Result{
		{Path: "ken/a.go", Suite: "ken", Action: ActionRun, Status: StatusPass, Step: StepDone},
		{Path: "ken/b.go", Suite: "ken", Action: ActionRun, Status: StatusXFail, Step: StepGoIRLower, Signature: "goir_lower: boom"},
		{Path: "ken/c.go", Suite: "ken", Action: ActionRun, Status: StatusXFail, Step: StepSSA, Signature: "ssa: todo"},
	}
	if err := SaveBaseline(path, StageLower, "go1.99.0", initial); err != nil {
		t.Fatalf("SaveBaseline: %v", err)
	}
	loaded, goVersion, err := LoadBaseline(path)
	if err != nil {
		t.Fatalf("LoadBaseline: %v", err)
	}
	if goVersion != "go1.99.0" {
		t.Fatalf("loaded Go version %q, want go1.99.0", goVersion)
	}
	if len(loaded) != 3 {
		t.Fatalf("loaded %d entries, want 3", len(loaded))
	}

	// Running at StageSSA: ken/b.go failed at goir_lower (after ssa), so if it
	// now fails in ssa that MUST be flagged as a regression! And ken/c.go
	// passing ssa MUST be flagged as a progression!
	currentAtSSA := []Result{
		{Path: "ken/a.go", Suite: "ken", Action: ActionRun, Status: StatusPass, Step: StepDone},
		{Path: "ken/b.go", Suite: "ken", Action: ActionRun, Status: StatusXFail, Step: StepSSA, Signature: "ssa: regressed"},
		{Path: "ken/c.go", Suite: "ken", Action: ActionRun, Status: StatusPass, Step: StepDone},
	}
	diff := CompareBaseline(loaded, StageSSA, currentAtSSA)
	if len(diff.Regressions) != 1 || diff.Regressions[0].Path != "ken/b.go" {
		t.Fatalf("expected ken/b.go regression, got %+v", diff.Regressions)
	}
	if len(diff.Progressions) != 1 || diff.Progressions[0].Path != "ken/c.go" {
		t.Fatalf("expected ken/c.go progression, got %+v", diff.Progressions)
	}
}

func TestMergeBaselineKeepsUnrunEntries(t *testing.T) {
	base := map[string]BaselineEntry{
		"ken/a.go":       {Path: "ken/a.go", Action: ActionRun, Status: StatusPass, Step: StepDone},
		"fixedbugs/b.go": {Path: "fixedbugs/b.go", Action: ActionCompile, Status: StatusXFail, Step: StepSSA, Signature: "ssa: x"},
	}
	merged := MergeBaseline(base, []Result{
		{Path: "ken/a.go", Suite: "ken", Action: ActionRun, Status: StatusXFail, Step: StepGoIRLower, Signature: "goir_lower: y"},
	})
	if len(merged) != 2 {
		t.Fatalf("got %d merged results, want 2", len(merged))
	}
	byPath := map[string]Result{}
	for _, r := range merged {
		byPath[r.Path] = r
	}
	if byPath["ken/a.go"].Status != StatusXFail {
		t.Fatalf("re-run result was not taken: %+v", byPath["ken/a.go"])
	}
	if r := byPath["fixedbugs/b.go"]; r.Suite != "fixedbugs" || r.Step != StepSSA {
		t.Fatalf("un-run baseline entry not preserved: %+v", r)
	}
}

func TestParseShardAndShardCases(t *testing.T) {
	valid := []struct {
		spec         string
		wantK, wantN int
	}{
		{"", 0, 0},
		{"1/1", 1, 1},
		{"1/2", 1, 2},
		{"2/2", 2, 2},
		{" 2 / 3 ", 2, 3},
	}
	for _, tc := range valid {
		k, n, err := ParseShard(tc.spec)
		if err != nil {
			t.Fatalf("ParseShard(%q): unexpected error: %v", tc.spec, err)
		}
		if k != tc.wantK || n != tc.wantN {
			t.Fatalf("ParseShard(%q) = (%d, %d), want (%d, %d)", tc.spec, k, n, tc.wantK, tc.wantN)
		}
	}

	invalid := []string{"0/2", "3/2", "1/0", "-1/2", "1/-2", "1", "1/2/3", "a/b"}
	for _, spec := range invalid {
		if _, _, err := ParseShard(spec); err == nil {
			t.Fatalf("ParseShard(%q): expected error, got nil", spec)
		}
	}

	var all []TestCase
	for i := range 10 {
		all = append(all, TestCase{RelPath: filepath.Join("fixedbugs", string(rune('a'+i))+".go")})
	}
	seen := map[string]int{}
	for k := 1; k <= 3; k++ {
		shard := ShardCases(all, k, 3)
		for _, tc := range shard {
			seen[tc.RelPath]++
		}
	}
	if len(seen) != len(all) {
		t.Fatalf("union of 3 shards covered %d cases, want %d", len(seen), len(all))
	}
	for path, count := range seen {
		if count != 1 {
			t.Fatalf("case %s appeared %d times across shards, want 1", path, count)
		}
	}
}

func TestQEMUScratchReuse(t *testing.T) {
	srcDir := t.TempDir()
	writeFile := func(rel, content string) string {
		p := filepath.Join(srcDir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}

	case1 := TestCase{
		RelPath:   "ken/one.go",
		AbsPath:   writeFile("one.go", "// run\npackage main\nfunc main() { println(1) }\n"),
		Directive: Directive{Action: ActionRun},
	}
	case2 := TestCase{
		RelPath:   "ken/two.go",
		AbsPath:   writeFile("two.go", "// run\npackage main\nfunc main() { println(2) }\n"),
		Directive: Directive{Action: ActionRun},
	}
	writeFile("multi.dir/a.go", "package a\nconst V = 42\n")
	writeFile("multi.dir/main_test.go", "package main\nimport \"./a\"\nfunc main() { println(a.V) }\n")
	caseDir := TestCase{
		RelPath:   "fixedbugs/multi.go",
		DirPath:   filepath.Join(srcDir, "multi.dir"),
		Directive: Directive{Action: ActionRunDir},
	}
	case3 := TestCase{
		RelPath:   "ken/three.go",
		AbsPath:   writeFile("three.go", "// run\npackage main\nfunc main() { println(3) }\n"),
		Directive: Directive{Action: ActionRun},
	}

	runner := &QEMURunner{
		chipDir: "/tmp/fake-chip",
		workDir: t.TempDir(),
		target:  qemuTargets["mps2an500"],
	}

	scratch, err := runner.acquireScratch()
	if err != nil {
		t.Fatalf("acquireScratch: %v", err)
	}
	defer runner.releaseScratch(scratch)

	// 1. Single-file case 1 writes main.go alongside go.mod and zz_sigo_qemu_platform.go.
	if err := runner.prepareScratch(case1, scratch); err != nil {
		t.Fatalf("prepareScratch(case1): %v", err)
	}
	for _, name := range []string{"go.mod", "zz_sigo_qemu_platform.go", "main.go"} {
		if _, err := os.Stat(filepath.Join(scratch.dir, name)); err != nil {
			t.Fatalf("case1 missing %s: %v", name, err)
		}
	}
	if b, err := os.ReadFile(filepath.Join(scratch.dir, "main.go")); err != nil || !strings.Contains(string(b), "println(1)") {
		t.Fatalf("case1 main.go unexpected: %q (err=%v)", string(b), err)
	}

	// 2. Single-file case 2 overwrites main.go in place without leaving extra files.
	if err := runner.prepareScratch(case2, scratch); err != nil {
		t.Fatalf("prepareScratch(case2): %v", err)
	}
	if b, err := os.ReadFile(filepath.Join(scratch.dir, "main.go")); err != nil || !strings.Contains(string(b), "println(2)") {
		t.Fatalf("case2 main.go unexpected: %q (err=%v)", string(b), err)
	}
	entries, err := os.ReadDir(scratch.dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 3 {
		t.Fatalf("case2 dir entries = %d, want 3 (go.mod, zz_sigo_qemu_platform.go, main.go)", len(entries))
	}

	// 3. Multi-package .dir case removes main.go, writes a/a.go and main_nontest.go with rewritten import.
	if err := runner.prepareScratch(caseDir, scratch); err != nil {
		t.Fatalf("prepareScratch(caseDir): %v", err)
	}
	if _, err := os.Stat(filepath.Join(scratch.dir, "main.go")); !os.IsNotExist(err) {
		t.Fatalf("caseDir left stale main.go (err=%v)", err)
	}
	if _, err := os.Stat(filepath.Join(scratch.dir, "a", "a.go")); err != nil {
		t.Fatalf("caseDir missing a/a.go: %v", err)
	}
	if b, err := os.ReadFile(filepath.Join(scratch.dir, "main_nontest.go")); err != nil || !strings.Contains(string(b), `"zlangtest/a"`) {
		t.Fatalf("caseDir main_nontest.go unexpected: %q (err=%v)", string(b), err)
	}

	// 4. Subsequent single-file case 3 removes a/ and main_nontest.go and restores main.go.
	if err := runner.prepareScratch(case3, scratch); err != nil {
		t.Fatalf("prepareScratch(case3): %v", err)
	}
	if _, err := os.Stat(filepath.Join(scratch.dir, "a")); !os.IsNotExist(err) {
		t.Fatalf("case3 left stale subpackage dir a/ (err=%v)", err)
	}
	if _, err := os.Stat(filepath.Join(scratch.dir, "main_nontest.go")); !os.IsNotExist(err) {
		t.Fatalf("case3 left stale main_nontest.go (err=%v)", err)
	}
	if b, err := os.ReadFile(filepath.Join(scratch.dir, "main.go")); err != nil || !strings.Contains(string(b), "println(3)") {
		t.Fatalf("case3 main.go unexpected: %q (err=%v)", string(b), err)
	}
}
