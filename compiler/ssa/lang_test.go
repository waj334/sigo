package ssa

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/scanner"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"regexp"
	goruntime "runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/check"
	"pkg.si-go.dev/sigo/compiler/diag"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/compiler/ssa/langtest"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/goroot"
)

// Flags controlling the Go language parity suite (TestGoLanguageSuite).
var (
	langEnabled     = flag.Bool("lang", false, "run the Go language parity suite (TestGoLanguageSuite)")
	langDir         = flag.String("lang-dir", "", "Go language test directory (default: $SIGO_GO_TEST_DIR or $(go env GOROOT)/test)")
	langSuites      = flag.String("lang-suite", "", "comma-separated suites to run (core,ken,interface,chan,syntax,typeparam,fixedbugs); default all")
	langFilter      = flag.String("lang-filter", "", "only run tests whose relative path contains this substring")
	langList        = flag.String("lang-list", "", "only run the tests listed (one relative path per line) in this file")
	langShard       = flag.String("lang-shard", "", "run only shard K/N (1-indexed, e.g. 1/3) of discovered tests")
	langStageFlag   = flag.String("lang-stage", "lower", "deepest stage to run: typecheck, ssa, lower, run")
	langJobs        = flag.Int("lang-jobs", 0, "number of parallel worker processes (default: NumCPU/2)")
	langTimeout     = flag.Duration("lang-timeout", 360*time.Second, "per-test compile timeout")
	langRunTimeout  = flag.Duration("lang-run-timeout", 135*time.Second, "per-test QEMU execution timeout (stage=run)")
	langBaselineDir = flag.String("lang-baseline-dir", "langtest", "directory holding baseline-<stage>.tsv and PARITY-<stage>.md")
	langFailLog     = flag.String("lang-fail-log", "", "stream failures in real time to this file (default: <lang-baseline-dir>/failures-<stage>.log; 'none' to disable)")
	langUpdate      = flag.Bool("lang-update", false, "rewrite the baseline and parity report from this run")
	langStrictXPass = flag.Bool("lang-strict-xpass", false, "fail when a baseline xfail now passes (forces baseline refresh)")
	langVerbose     = flag.Bool("lang-v", false, "print the full diagnostic of every failing test")
)

const (
	langWorkerEnv      = "SIGO_LANG_WORKER"
	langWorkerStageEnv = "SIGO_LANG_WORKER_STAGE"
	langWorkerDirEnv   = "SIGO_LANG_WORKER_DIR"
)

// TestGoLanguageSuite runs Go's own language test suite ($GOROOT/test)
// through the SiGo front end, SSA/GoIR generation, GoIR lowering and LLVM IR
// verification (and, at -lang-stage=run, QEMU execution), and compares the
// outcome against a checked-in baseline.
//
// Every test runs inside a worker subprocess (a re-exec of this test binary),
// so a C++ assertion, segfault or hang inside MLIR/LLVM only fails the test
// that triggered it.
func TestGoLanguageSuite(t *testing.T) {
	if os.Getenv(langWorkerEnv) != "" {
		t.Skip("running as a language suite worker")
	}
	if !*langEnabled {
		t.Skip("Go language parity suite disabled (pass -lang, or use `make test-lang`)")
	}

	shardIdx, shardTotal, err := langtest.ParseShard(*langShard)
	if err != nil {
		t.Fatal(err)
	}

	stage, err := langtest.ParseStage(*langStageFlag)
	if err != nil {
		t.Fatal(err)
	}

	testDir, goVersion, err := resolveLangTestDir()
	if err != nil {
		t.Skipf("Go language test suite unavailable: %v", err)
	}

	var suites []string
	if *langSuites != "" {
		suites = strings.Split(*langSuites, ",")
	}
	cases, err := langtest.Discover(testDir, suites, *langFilter)
	if err != nil {
		t.Fatal(err)
	}
	if *langList != "" {
		b, err := os.ReadFile(*langList)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]bool{}
		for _, l := range strings.Split(string(b), "\n") {
			if l = strings.TrimSpace(l); l != "" {
				want[l] = true
			}
		}
		filtered := cases[:0]
		for _, tc := range cases {
			if want[tc.RelPath] {
				filtered = append(filtered, tc)
			}
		}
		cases = filtered
	}
	cases = langtest.ShardCases(cases, shardIdx, shardTotal)
	if len(cases) == 0 {
		t.Skip("no Go language tests matched")
	}

	var qemu *langtest.QEMURunner
	if stage == langtest.StageRun {
		qemu, err = langtest.NewQEMURunner(*langRunTimeout)
		if err != nil {
			t.Skipf("stage=run unavailable: %v", err)
		}
		defer qemu.Close()
	}

	jobs := *langJobs
	if jobs <= 0 {
		jobs = max(1, goruntime.NumCPU()/2)
	}

	baselinePath := filepath.Join(*langBaselineDir, "baseline-"+string(stage)+".tsv")
	reportPath := filepath.Join(*langBaselineDir, "PARITY-"+string(stage)+".md")
	loadedBaselinePath := baselinePath
	baseline, baselineGoVersion, err := langtest.LoadBaseline(baselinePath)
	if err != nil {
		t.Fatal(err)
	}
	if len(baseline) == 0 && stage != langtest.StageLower {
		// Shallower stages are checked against the lower baseline: every test
		// that passed lowering, or failed after the requested stage, must still
		// pass this stage.
		if stage != langtest.StageRun {
			loadedBaselinePath = filepath.Join(*langBaselineDir, "baseline-lower.tsv")
			baseline, baselineGoVersion, err = langtest.LoadBaseline(loadedBaselinePath)
			if err != nil {
				t.Fatal(err)
			}
		}
	}

	// A baseline only describes the $GOROOT/test it was recorded from. Against
	// another Go version, cases it lists may not exist and new ones go
	// unchecked, so the comparison would pass without meaning anything.
	versionMismatch := len(baseline) > 0 && baselineGoVersion != goVersion
	if versionMismatch {
		recorded := baselineGoVersion
		if recorded == "" {
			recorded = "an unrecorded Go version"
		}
		if !*langUpdate {
			t.Fatalf("%s was recorded with %s, but %s is from %s: run the suite with %s, or re-record the baseline with -lang-update",
				loadedBaselinePath, recorded, testDir, goVersion, recorded)
		}
		if *langSuites != "" || *langFilter != "" || *langList != "" || *langShard != "" {
			t.Fatalf("%s was recorded with %s; re-recording it for %s needs the full suite (drop -lang-suite, -lang-filter, -lang-list and -lang-shard)",
				loadedBaselinePath, recorded, goVersion)
		}
	}

	failLogPath := *langFailLog
	if failLogPath == "" {
		failLogPath = filepath.Join(*langBaselineDir, "failures-"+string(stage)+".log")
	}
	var failLog *os.File
	if failLogPath != "none" {
		if err := os.MkdirAll(filepath.Dir(failLogPath), 0o755); err != nil {
			t.Fatal(err)
		}
		failLog, err = os.Create(failLogPath)
		if err != nil {
			t.Fatal(err)
		}
		defer failLog.Close()
		fmt.Printf("Streaming failures live to %s\n", failLogPath)
	}

	start := time.Now()
	if shardTotal > 1 {
		fmt.Printf("Running %d Go language tests from %s (stage=%s, jobs=%d, shard=%d/%d)\n", len(cases), testDir, stage, jobs, shardIdx, shardTotal)
	} else {
		fmt.Printf("Running %d Go language tests from %s (stage=%s, jobs=%d)\n", len(cases), testDir, stage, jobs)
	}
	results := runLangCases(t, cases, stage, testDir, jobs, qemu, baseline, failLog)
	elapsed := time.Since(start)

	diff := langtest.CompareBaseline(baseline, stage, results)
	fmt.Print(langtest.FormatSummary(stage, goVersion, results, diff))
	fmt.Printf("Elapsed: %s\n", elapsed.Round(time.Second))

	if *langVerbose {
		for _, r := range results {
			if r.Status == langtest.StatusXFail {
				fmt.Printf("\n--- XFAIL %s [%s]\n%s\n", r.Path, r.Step, r.Detail)
			}
		}
	}

	for _, r := range diff.Regressions {
		base := baseline[r.Path]
		t.Errorf("REGRESSION %s: baseline %s/%s, now %s\n%s", r.Path, base.Status, base.Step, r.Signature, r.Detail)
	}
	for _, r := range diff.Progressions {
		msg := fmt.Sprintf("XPASS %s (baseline expected %s at %s; update the baseline)", r.Path, baseline[r.Path].Status, baseline[r.Path].Step)
		if *langStrictXPass {
			t.Error(msg)
		} else {
			fmt.Println(msg)
		}
	}
	if len(diff.NewTests) > 0 && len(baseline) > 0 {
		fmt.Printf("%d tests are not in %s (run with -lang-update to record them)\n", len(diff.NewTests), baselinePath)
	}

	if *langUpdate {
		switch stage {
		case langtest.StageLower, langtest.StageRun:
		default:
			t.Fatalf("-lang-update is only supported for -lang-stage=lower or run (got %s)", stage)
		}
		mergeBase := baseline
		if versionMismatch {
			// Entries for cases the new suite no longer has must not carry over.
			mergeBase = nil
		}
		merged := langtest.MergeBaseline(mergeBase, results)
		if err := langtest.SaveBaseline(baselinePath, stage, goVersion, merged); err != nil {
			t.Fatal(err)
		}
		if err := langtest.WriteMarkdownReport(reportPath, stage, goVersion, merged); err != nil {
			t.Fatal(err)
		}
		fmt.Printf("Updated %s and %s\n", baselinePath, reportPath)
	}
}

// resolveLangTestDir returns the Go language test directory and the version of
// the Go toolchain it belongs to.
func resolveLangTestDir() (dir, version string, err error) {
	dir = *langDir
	if dir == "" {
		dir = os.Getenv("SIGO_GO_TEST_DIR")
	}
	goRoot := ""
	if dir == "" {
		goRoot, err = goroot.FindGoRoot()
		if err != nil {
			return "", "", err
		}
		dir = filepath.Join(goRoot, "test")
	} else {
		goRoot = filepath.Dir(dir)
	}
	if st, statErr := os.Stat(dir); statErr != nil || !st.IsDir() {
		return "", "", fmt.Errorf("%s is not a directory", dir)
	}
	version = "unknown"
	if b, readErr := os.ReadFile(filepath.Join(goRoot, "VERSION")); readErr == nil {
		version = strings.TrimSpace(strings.SplitN(string(b), "\n", 2)[0])
	}
	return dir, version, nil
}

// runLangCases distributes cases across worker subprocesses and collects one
// Result per case (in discovery order). If failLog is non-nil, every failing
// test is written to it immediately as it completes.
func runLangCases(t *testing.T, cases []langtest.TestCase, stage langtest.Stage, testDir string, jobs int, qemu *langtest.QEMURunner, baseline map[string]langtest.BaselineEntry, failLog *os.File) []langtest.Result {
	results := make([]langtest.Result, len(cases))
	queue := make(chan int)

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	var done, passCount, xfailCount, xpassCount int
	var mu sync.Mutex
	report := func(i int, r langtest.Result) {
		mu.Lock()
		defer mu.Unlock()
		results[i] = r
		done++
		switch r.Status {
		case langtest.StatusPass:
			passCount++
			if base, ok := baseline[r.Path]; ok && base.Status == langtest.StatusXFail {
				xpassCount++
			}
		case langtest.StatusXFail:
			xfailCount++
			if failLog != nil {
				tag := "XFAIL"
				if base, ok := baseline[r.Path]; ok && base.Status == langtest.StatusPass {
					tag = "REGRESSION"
				}
				_, _ = fmt.Fprintf(failLog, "=== %s %s [%s] (%d/%d) ===\nSignature: %s\n%s\n\n",
					tag, r.Path, r.Step, done, len(cases), r.Signature, strings.TrimSpace(r.Detail))
			}
		}
		if done%50 == 0 || done == len(cases) {
			fmt.Printf("  ... %d/%d (pass=%d xfail=%d xpass=%d)\n", done, len(cases), passCount, xfailCount, xpassCount)
		}
	}

	var frontendMu sync.Mutex
	var wg sync.WaitGroup
	for range jobs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var w *langWorker
			defer func() {
				if w != nil {
					w.close()
				}
			}()
			for i := range queue {
				tc := cases[i]
				if tc.Directive.SkipReason != "" {
					report(i, skipResult(tc, tc.Directive.SkipReason))
					continue
				}
				frontendOnly := stage == langtest.StageTypecheck ||
					tc.Directive.Action == langtest.ActionRunInDir ||
					tc.Directive.Action.IsErrorCheck() ||
					(stage == langtest.StageRun && tc.Directive.Action.IsRunnable())
				var r langtest.Result
				if frontendOnly {
					env, envErr := getStdlibEnv()
					if envErr != nil {
						report(i, xfailResult(tc, langtest.StepTypecheck, "stdlib", envErr.Error()))
						continue
					}
					frontendMu.Lock()
					r, _ = runLangCase(env, tc, stage, func(langtest.FailStage) {})
					frontendMu.Unlock()
				} else {
					if w == nil {
						var startErr error
						if w, startErr = startLangWorker(exe, stage, testDir); startErr != nil {
							report(i, xfailResult(tc, langtest.StepParse, "worker_start", startErr.Error()))
							continue
						}
					}
					var alive bool
					r, alive = w.run(tc, *langTimeout)
					if !alive {
						w.close()
						w = nil
					}
				}
				if stage == langtest.StageRun && r.Status == langtest.StatusPass && tc.Directive.Action.IsRunnable() {
					r = qemu.Run(tc, r)
				}
				report(i, r)
			}
		}()
	}
	for i := range cases {
		queue <- i
	}
	close(queue)
	wg.Wait()
	return results
}

func skipResult(tc langtest.TestCase, reason string) langtest.Result {
	return langtest.Result{
		Path:      tc.RelPath,
		Suite:     tc.Suite,
		Action:    tc.Directive.Action,
		Status:    langtest.StatusSkip,
		Step:      langtest.StepSkip,
		Signature: "skip: " + reason,
	}
}

func xfailResult(tc langtest.TestCase, step langtest.FailStage, kind, detail string) langtest.Result {
	sig := langtest.NormalizeSignature(step, detail)
	if kind != "" {
		sig = langtest.NormalizeSignature(step, kind+": "+detail)
	}
	return langtest.Result{
		Path:      tc.RelPath,
		Suite:     tc.Suite,
		Action:    tc.Directive.Action,
		Status:    langtest.StatusXFail,
		Step:      step,
		Signature: sig,
		Detail:    detail,
	}
}

// ---------------------------------------------------------------------------
// Worker process management (parent side).
// ---------------------------------------------------------------------------

// workerMsg is one line of the worker → parent protocol (written to fd 3).
type workerMsg struct {
	Step   langtest.FailStage `json:"step,omitempty"`   // progress marker
	Result *langtest.Result   `json:"result,omitempty"` // final result
	Exit   bool               `json:"exit,omitempty"`   // worker will exit after this test
}

type langWorker struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	msgs   chan workerMsg
	output *tailBuffer
	exited chan struct{}
}

func startLangWorker(exe string, stage langtest.Stage, testDir string) (*langWorker, error) {
	pr, pw, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(exe, "-test.run=^TestGoLanguageWorker$", "-test.count=1")
	cmd.Env = append(os.Environ(),
		langWorkerEnv+"=1",
		langWorkerStageEnv+"="+string(stage),
		langWorkerDirEnv+"="+testDir,
	)
	if os.Getenv("MALLOC_ARENA_MAX") == "" {
		// cgo calls run on whichever OS thread Go picks, and glibc gives each
		// thread its own malloc arena. MLIR memory freed after a test stays
		// cached in those arenas, so a long-lived worker grows by megabytes
		// per test. Two arenas keep it flat (no effect outside glibc).
		cmd.Env = append(cmd.Env, "MALLOC_ARENA_MAX=2")
	}
	cmd.ExtraFiles = []*os.File{pw}
	out := &tailBuffer{headMax: 4096, max: 8192}
	cmd.Stdout = out
	cmd.Stderr = out
	stdin, err := cmd.StdinPipe()
	if err != nil {
		pr.Close()
		pw.Close()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		pr.Close()
		pw.Close()
		return nil, err
	}
	pw.Close()

	w := &langWorker{
		cmd:    cmd,
		stdin:  stdin,
		msgs:   make(chan workerMsg, 16),
		output: out,
		exited: make(chan struct{}),
	}
	go func() {
		defer close(w.msgs)
		defer pr.Close()
		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 1<<20), 16<<20)
		for sc.Scan() {
			var m workerMsg
			if json.Unmarshal(sc.Bytes(), &m) == nil {
				w.msgs <- m
			}
		}
	}()
	go func() {
		_ = cmd.Wait()
		close(w.exited)
	}()
	return w, nil
}

// run executes one test in the worker. alive reports whether the worker can
// accept further tests.
func (w *langWorker) run(tc langtest.TestCase, timeout time.Duration) (r langtest.Result, alive bool) {
	w.output.Reset()
	if _, err := fmt.Fprintln(w.stdin, tc.RelPath); err != nil {
		return xfailResult(tc, langtest.StepParse, "worker_crash", "worker unavailable: "+err.Error()), false
	}
	step := langtest.StepParse
	start := time.Now()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for {
		select {
		case m, ok := <-w.msgs:
			if !ok {
				// Worker died mid-test (abort, segfault, fatal error).
				<-w.exited
				detail := strings.TrimSpace(w.output.String())
				cause := w.output.Cause()
				if cause == "" {
					cause = lastMeaningfulLine(detail)
				}
				return xfailResult(tc, step, "crash", cause+"\n"+detail), false
			}
			if m.Step != "" {
				step = m.Step
			}
			if m.Result != nil {
				res := *m.Result
				res.Duration = time.Since(start)
				if res.Status == langtest.StatusXFail {
					// MLIR diagnostics go to the worker's stderr; fold them
					// into the signature and detail when the failure itself
					// carries no message.
					if out := strings.TrimSpace(w.output.String()); out != "" {
						if !strings.Contains(res.Detail, ":") || strings.HasSuffix(res.Detail, "failed") {
							res.Signature = langtest.NormalizeSignature(res.Step, res.Detail+": "+lastMeaningfulLine(out))
						}
						res.Detail += "\n--- worker output ---\n" + out
					}
				}
				return res, !m.Exit
			}
		case <-timer.C:
			_ = w.cmd.Process.Kill()
			return xfailResult(tc, step, "timeout", fmt.Sprintf("timed out after %s", timeout)), false
		}
	}
}

func (w *langWorker) close() {
	_ = w.stdin.Close()
	select {
	case <-w.exited:
	case <-time.After(5 * time.Second):
		_ = w.cmd.Process.Kill()
		<-w.exited
	}
}

var (
	// Lines that name the cause of a crash, most specific first.
	crashCauseRes = []*regexp.Regexp{
		regexp.MustCompile(`failure while emitting \S+: `),
		regexp.MustCompile(`^panic: `),
		regexp.MustCompile(`^fatal error: `),
		regexp.MustCompile(`^(SIGSEGV|SIGBUS|SIGILL|SIGFPE|SIGABRT|SIGTRAP)`),
		regexp.MustCompile(`error: assertion`),
		regexp.MustCompile(`(?i)(unreachable|LLVM ERROR|error:)`),
	}
	goroutineTraceRe = regexp.MustCompile(`^(goroutine \d+|\s|created by |\[signal|[a-z]+\s+0x[0-9a-f]+$)`)
)

// lastMeaningfulLine picks the most informative line from a crashed worker's
// output for failure clustering.
func lastMeaningfulLine(out string) string {
	lines := strings.Split(out, "\n")
	for _, re := range crashCauseRes {
		for _, l := range lines {
			if re.MatchString(l) {
				return strings.TrimSpace(l)
			}
		}
	}
	for i := len(lines) - 1; i >= 0; i-- {
		if l := strings.TrimSpace(lines[i]); l != "" && !goroutineTraceRe.MatchString(lines[i]) {
			return l
		}
	}
	return "worker exited"
}

// tailBuffer keeps the first head and the last tail bytes written to it: a
// crash prints its cause first and the failing goroutine's stack last.
//
// It also remembers the first line matching each crashCauseRes pattern, since
// the cause can be printed after a large IR dump and fall outside both ends.
type tailBuffer struct {
	mu        sync.Mutex
	head      []byte
	buf       []byte
	headMax   int
	max       int
	truncated bool
	partial   []byte
	causes    []string
}

func (b *tailBuffer) scanCauses(p []byte) {
	if b.causes == nil {
		b.causes = make([]string, len(crashCauseRes))
	}
	data := append(b.partial, p...)
	for {
		i := bytes.IndexByte(data, '\n')
		if i < 0 {
			break
		}
		line := string(data[:i])
		data = data[i+1:]
		for k, re := range crashCauseRes {
			if b.causes[k] == "" && len(line) < 4096 && re.MatchString(line) {
				b.causes[k] = strings.TrimSpace(line)
			}
		}
	}
	if len(data) > 4096 {
		data = data[len(data)-4096:]
	}
	b.partial = append(b.partial[:0], data...)
}

// Cause returns the most specific crash cause line seen since Reset.
func (b *tailBuffer) Cause() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, c := range b.causes {
		if c != "" {
			return c
		}
	}
	return ""
}

func (b *tailBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.scanCauses(p)
	n := len(p)
	if room := b.headMax - len(b.head); room > 0 {
		take := min(room, len(p))
		b.head = append(b.head, p[:take]...)
		p = p[take:]
	}
	b.buf = append(b.buf, p...)
	if len(b.buf) > b.max {
		b.buf = append([]byte(nil), b.buf[len(b.buf)-b.max:]...)
		b.truncated = true
	}
	return n, nil
}

func (b *tailBuffer) Reset() {
	b.mu.Lock()
	b.head = b.head[:0]
	b.buf = b.buf[:0]
	b.truncated = false
	b.partial = b.partial[:0]
	b.causes = nil
	b.mu.Unlock()
}

func (b *tailBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.truncated {
		return string(b.head) + "\n...\n" + string(b.buf)
	}
	return string(b.head) + string(b.buf)
}

// ---------------------------------------------------------------------------
// Worker process (child side).
// ---------------------------------------------------------------------------

// TestGoLanguageWorker is the entry point of a worker subprocess started by
// TestGoLanguageSuite. It reads test paths from stdin and writes JSON results
// to fd 3. It is skipped in normal test runs.
func TestGoLanguageWorker(t *testing.T) {
	if os.Getenv(langWorkerEnv) == "" {
		t.Skip("only runs as a TestGoLanguageSuite worker subprocess")
	}
	out := os.NewFile(3, "results")
	enc := json.NewEncoder(out)
	var encMu sync.Mutex
	send := func(m workerMsg) {
		encMu.Lock()
		_ = enc.Encode(m)
		encMu.Unlock()
	}

	stage, err := langtest.ParseStage(os.Getenv(langWorkerStageEnv))
	if err != nil {
		t.Fatal(err)
	}
	testDir := os.Getenv(langWorkerDirEnv)

	env, envErr := getStdlibEnv()
	defer cleanupStdlibEnv()

	in := bufio.NewScanner(os.Stdin)
	for in.Scan() {
		rel := strings.TrimSpace(in.Text())
		if rel == "" {
			continue
		}
		tc, err := langtest.LoadCase(testDir, rel)
		if err != nil {
			send(workerMsg{Result: &langtest.Result{Path: rel, Status: langtest.StatusXFail, Step: langtest.StepParse,
				Signature: langtest.NormalizeSignature(langtest.StepParse, err.Error()), Detail: err.Error()}})
			continue
		}
		if envErr != nil {
			r := xfailResult(tc, langtest.StepTypecheck, "stdlib", envErr.Error())
			send(workerMsg{Result: &r, Exit: true})
			return
		}

		r, poisoned := runLangCase(env, tc, stage, func(s langtest.FailStage) { send(workerMsg{Step: s}) })
		send(workerMsg{Result: &r, Exit: poisoned})
		if poisoned {
			// A recovered panic may have left MLIR/LLVM state inconsistent;
			// let the parent start a fresh worker.
			return
		}
	}
}

// langPkg is one package of a Go language test (a single file or one package
// of a <name>.dir directory).
type langPkg struct {
	name    string
	stem    string // first file name without .go; the package's import name
	path    string
	files   []string
	syntax  []*ast.File
	errors  []langError
	checked *Package
}

type langError struct {
	file string // base file name
	line int
	msg  string // in gc's wording
	raw  string // as reported by go/parser or go/types
}

func (e langError) String() string { return fmt.Sprintf("%s:%d: %s", e.file, e.line, e.msg) }

var errMissingStdlib = errors.New("missing stdlib")

// runLangCase compiles one language test up to stage. poisoned reports that a
// panic was recovered and the worker should not be reused.
func runLangCase(env *stdlibEnv, tc langtest.TestCase, stage langtest.Stage, progress func(langtest.FailStage)) (res langtest.Result, poisoned bool) {
	step := langtest.StepParse
	setStep := func(s langtest.FailStage) {
		step = s
		progress(s)
	}
	fail := func(kind, detail string) langtest.Result {
		return xfailResult(tc, step, kind, detail)
	}
	pass := func() langtest.Result {
		return langtest.Result{Path: tc.RelPath, Suite: tc.Suite, Action: tc.Directive.Action,
			Status: langtest.StatusPass, Step: langtest.StepDone}
	}

	defer func() {
		if rec := recover(); rec != nil {
			msg := fmt.Sprint(rec)
			res = fail("panic", lastMeaningfulLine(msg)+"\n"+msg+"\n"+string(debug.Stack()))
			poisoned = true
		}
	}()

	action := tc.Directive.Action
	if action == langtest.ActionRunInDir {
		return skipResult(tc, "unsupported_action:runindir"), false
	}

	// Collect the packages that make up this test.
	setStep(langtest.StepParse)
	pkgs, err := langTestPackages(tc)
	if err != nil {
		return fail("", err.Error()), false
	}

	// Parse.
	for _, p := range pkgs {
		for _, f := range p.files {
			file, err := parser.ParseFile(env.fset, f, nil, parser.ParseComments|parser.AllErrors)
			if err != nil {
				var list scanner.ErrorList
				if errors.As(err, &list) {
					for _, e := range list {
						if len(list) > 1 && diag.IsCascade(e.Msg) {
							// gc does not report go/parser's follow-on
							// errors.
							continue
						}
						p.errors = append(p.errors, langError{filepath.Base(e.Pos.Filename), e.Pos.Line, translateDiag(e.Msg, e.Pos), e.Msg})
						if diag.StopsParsing(e.Msg) {
							break
						}
					}
				} else {
					p.errors = append(p.errors, langError{filepath.Base(f), 0, err.Error(), err.Error()})
				}
			}
			if file != nil {
				p.syntax = append(p.syntax, file)
			}
		}
	}

	// The package whose errors are checked by errorcheck(dir) is the last one.
	target := pkgs[len(pkgs)-1]
	errorCheck := action.IsErrorCheck()
	for _, p := range pkgs {
		if len(p.errors) > 0 && !(errorCheck && p == target) {
			return fail("", joinLangErrors(p.errors)), false
		}
	}

	// Type-check in dependency (lexical) order.
	setStep(langtest.StepTypecheck)
	local := map[string]*Package{}
	for _, p := range pkgs {
		if hasBlockingParseErrors(p.errors) {
			// Like gc, do not type-check a package with syntax errors.
			continue
		}
		var missing string
		onError := func(err error) {
			var te types.Error
			if errors.As(err, &te) {
				pos := te.Fset.Position(te.Pos)
				if strings.Contains(te.Msg, "is not in SiGo stdlib") {
					// Imports of the test's own packages ("./a") fail when
					// that package did not type-check; its errors fail the
					// test. Only a real stdlib gap is a skip.
					if m := missingPkgRe.FindStringSubmatch(te.Msg); m != nil && missing == "" && !isLocalTestImport(m[1], pkgs) {
						missing = m[1]
					}
				}
				// go/types reports related details ("\tprevious case at ...",
				// "\tother declaration of x") as separate errors; gc prints
				// them as part of the error they belong to.
				if strings.HasPrefix(te.Msg, "\t") && len(p.errors) > 0 {
					last := &p.errors[len(p.errors)-1]
					last.msg += "\n" + te.Msg
					return
				}
				p.errors = append(p.errors, langError{filepath.Base(pos.Filename), pos.Line, translateDiag(te.Msg, pos), te.Msg})
				return
			}
			p.errors = append(p.errors, langError{"", 0, err.Error(), err.Error()})
		}
		checked, _ := env.checkPackageFiles(p.path, p.syntax, local, onError)
		if missing != "" {
			return skipResult(tc, "missing_stdlib:"+missing), false
		}
		if checked != nil {
			p.checked = checked
			local[p.path] = checked
			local["./"+p.stem] = checked
			if !env.HasPackage(p.stem) {
				// A bare import of a test package; it must not shadow a
				// real package of the same name (./io next to "io").
				local[p.stem] = checked
			}
		}
	}

	// gc does not report an unused label that an invalid break, continue or
	// goto refers to.
	for _, p := range pkgs {
		msgs := make([]string, len(p.errors))
		for i, e := range p.errors {
			msgs[i] = e.msg
		}
		kept := p.errors[:0]
		for _, e := range p.errors {
			if !diag.RedundantLabelError(e.msg, msgs) {
				kept = append(kept, e)
			}
		}
		p.errors = kept
	}

	// Tests that depend on run-time stack introspection, which SiGo only
	// stubs (no symbol or unwind tables on the target), are unsupported.
	if !errorCheck {
		for _, p := range pkgs {
			if p.checked == nil {
				continue
			}
			for _, obj := range p.checked.TypesInfo.Uses {
				if obj.Pkg() != nil && obj.Pkg().Path() == "runtime" && unsupportedRuntimeAPIs[obj.Name()] {
					return skipResult(tc, "unsupported:runtime_introspection"), false
				}
			}
		}
	}

	// SiGo-specific AST checks.
	setStep(langtest.StepSiGoCheck)
	completeFlag := false
	for _, fl := range tc.Directive.Flags {
		if fl == "-complete" {
			completeFlag = true
			break
		}
	}
	for _, p := range pkgs {
		if p.checked == nil {
			continue
		}
		for _, f := range p.syntax {
			for _, err := range unjoin(check.CheckAST(env.fset, p.checked.Types, f, p.checked.TypesInfo, env.sizes)) {
				var te types.Error
				if errors.As(err, &te) {
					pos := te.Fset.Position(te.Pos)
					p.errors = append(p.errors, langError{filepath.Base(pos.Filename), pos.Line, te.Msg, te.Msg})
					continue
				}
				p.errors = append(p.errors, langError{filepath.Base(env.fset.Position(f.Pos()).Filename), 0, err.Error(), err.Error()})
			}
			if completeFlag {
				for _, decl := range f.Decls {
					if fn, ok := decl.(*ast.FuncDecl); ok && fn.Body == nil {
						pos := env.fset.Position(fn.Pos())
						p.errors = append(p.errors, langError{filepath.Base(pos.Filename), pos.Line, "missing function body", "missing function body"})
					}
				}
			}
		}
		// Refine go/parser's "expected at most 2 expressions" when ranging over
		// a type that permits only one iteration variable (e.g. chan or int).
		for i := range p.errors {
			if p.errors[i].raw != "expected at most 2 expressions" {
				continue
			}
			for _, f := range p.syntax {
				if filepath.Base(env.fset.Position(f.Pos()).Filename) != p.errors[i].file {
					continue
				}
				srcBytes, readErr := os.ReadFile(env.fset.Position(f.Pos()).Filename)
				if readErr != nil {
					continue
				}
				lines := strings.Split(string(srcBytes), "\n")
				if p.errors[i].line < 1 || p.errors[i].line > len(lines) {
					continue
				}
				lineText := lines[p.errors[i].line-1]
				if _, afterRange, ok := strings.Cut(lineText, "range "); ok {
					var identName string
					for _, ch := range strings.TrimSpace(afterRange) {
						if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' {
							identName += string(ch)
						} else {
							break
						}
					}
					if identName != "" {
						// Find the enclosing function scope at this line to look up identName.
						for _, decl := range f.Decls {
							fn, ok := decl.(*ast.FuncDecl)
							if !ok || fn.Body == nil {
								continue
							}
							startLine := env.fset.Position(fn.Pos()).Line
							endLine := env.fset.Position(fn.End()).Line
							if p.errors[i].line >= startLine && p.errors[i].line <= endLine {
								var varType types.Type
								if fnObj, ok := p.checked.TypesInfo.Defs[fn.Name].(*types.Func); ok && fnObj.Scope() != nil {
									if _, obj := fnObj.Scope().LookupParent(identName, fn.Body.Pos()); obj != nil {
										varType = obj.Type()
									}
								}
								if varType == nil && fn.Type.Params != nil {
									for _, fld := range fn.Type.Params.List {
										for _, nm := range fld.Names {
											if nm.Name == identName {
												varType = p.checked.TypesInfo.TypeOf(fld.Type)
											}
										}
									}
								}
								if varType != nil {
									switch u := types.Unalias(varType).Underlying().(type) {
									case *types.Chan:
										p.errors[i].msg = fmt.Sprintf("range over %s (variable of type %v) permits only one iteration variable", identName, varType)
									case *types.Basic:
										if u.Info()&types.IsInteger != 0 {
											p.errors[i].msg = fmt.Sprintf("range over %s (variable of type %v) permits only one iteration variable", identName, varType)
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	if errorCheck {
		setStep(langtest.StepErrorCheck)
		for _, p := range pkgs[:len(pkgs)-1] {
			if len(p.errors) > 0 {
				return fail("dependency", joinLangErrors(p.errors)), false
			}
		}
		if kind, detail := matchExpectedErrors(target); kind != "" {
			res := fail("", detail)
			res.Signature = string(langtest.StepErrorCheck) + ": " + kind
			return res, false
		}
		return pass(), false
	}

	for _, p := range pkgs {
		if len(p.errors) > 0 {
			if allOverflowErrors(p.errors) {
				// The test assumes a 64-bit int; SiGo's targets are 32-bit.
				return skipResult(tc, "int_size"), false
			}
			step = langtest.StepTypecheck
			return fail("", joinLangErrors(p.errors)), false
		}
	}
	// For runnable tests at stage=run, sigoc build in QEMURunner immediately
	// runs SSA, GoIR lowering and LLVM codegen, so skip duplicating them here.
	if stage == langtest.StageTypecheck || (stage == langtest.StageRun && action.IsRunnable()) {
		return pass(), false
	}

	// SSA / GoIR generation.
	setStep(langtest.StepSSA)
	testPkgs := make([]*Package, 0, len(pkgs))
	forceEmit := map[string]bool{}
	for _, p := range pkgs {
		testPkgs = append(testPkgs, p.checked)
		forceEmit[p.path] = true
	}
	program, err := env.buildProgram(testPkgs...)
	if err != nil {
		return fail("", err.Error()), false
	}

	mlirCtx := mlir.NewContext()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)
	defer mlirCtx.Destroy()

	// The context owns types and attributes but not operations: the module
	// and all its IR must be destroyed separately, before the context (defers
	// run in reverse order).
	module := env.NewMLIRModule(mlirCtx)
	defer module.Destroy()
	builder := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx,
		Sizes:             env.sizes,
		Module:            module,
		Program:           program,
		ForceEmitPackages: forceEmit,
		// SSA-only runs emit just the stdlib functions the test references.
		// Lowering needs what sigoc emits (the whole runtime plus used
		// stdlib functions) because GoIR passes call into the runtime.
		SkipRuntimeAutoEmit: stage == langtest.StageSSA,
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		return fail("", err.Error()), false
	}

	setStep(langtest.StepMLIRVerify)
	if !module.Operation().Verify() {
		return fail("", "module verification failed"), false
	}
	if stage == langtest.StageSSA {
		return pass(), false
	}

	setStep(langtest.StepGoIRLower)
	if pipeline.RunGoIR(module, false).IsFailure() {
		return fail("", "GoIR lowering failed"), false
	}

	setStep(langtest.StepLLVMVerify)
	if err := pipeline.TranslateAndVerifyLLVM(module); err != nil {
		return fail("", err.Error()), false
	}
	return pass(), false
}

// unsupportedRuntimeAPIs are the runtime stack-introspection functions SiGo
// stubs; tests using them are classified as unsupported.
var unsupportedRuntimeAPIs = map[string]bool{
	"Caller":        true,
	"Callers":       true,
	"CallersFrames": true,
	"FuncForPC":     true,
	"Stack":         true,
	"Breakpoint":    true,
	"MemProfile":    true,
}

var missingPkgRe = regexp.MustCompile(`package (\S+) is not in SiGo stdlib`)

// isLocalTestImport reports whether path names one of the test's own packages.
func isLocalTestImport(path string, pkgs []*langPkg) bool {
	if strings.HasPrefix(path, "./") || strings.HasPrefix(path, "../") {
		return true
	}
	for _, p := range pkgs {
		if path == p.stem || path == p.path {
			return true
		}
	}
	return false
}

// langTestPackages returns the packages making up tc, in compilation order.
func langTestPackages(tc langtest.TestCase) ([]*langPkg, error) {
	if !tc.Directive.Action.IsDirAction() {
		name, err := langtest.PackageName(tc.AbsPath)
		if err != nil {
			if !tc.Directive.Action.IsErrorCheck() {
				return nil, err
			}
			// A missing or malformed package clause is what some errorcheck
			// tests check; let the parser report it.
			name = "p"
		}
		// Further source files of the package may be listed on the
		// directive line: // run cmplxdivide1.go.
		files := []string{tc.AbsPath}
		for _, flag := range tc.Directive.Flags {
			if strings.HasSuffix(flag, ".go") && !strings.HasPrefix(flag, "-") {
				files = append(files, filepath.Join(filepath.Dir(tc.AbsPath), flag))
			}
		}
		stem := strings.TrimSuffix(filepath.Base(tc.AbsPath), ".go")
		return []*langPkg{{name: name, stem: stem, path: langPkgPath(name, stem), files: files}}, nil
	}
	if tc.DirPath == "" {
		return nil, fmt.Errorf("missing %s.dir directory", strings.TrimSuffix(tc.RelPath, ".go"))
	}
	entries, err := os.ReadDir(tc.DirPath)
	if err != nil {
		return nil, err
	}
	singleFile := false
	for _, f := range tc.Directive.Flags {
		if f == "-s" {
			singleFile = true
		}
	}
	var pkgs []*langPkg
	byName := map[string]*langPkg{}
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".go" {
			continue
		}
		file := filepath.Join(tc.DirPath, e.Name())
		if d, err := langtest.ParseDirectiveFile(file); err == nil && d.SkipReason == "buildtag" {
			continue
		}
		name, err := langtest.PackageName(file)
		if err != nil {
			return nil, err
		}
		p, ok := byName[name]
		if singleFile || !ok {
			// Like cmd/internal/testdir, a package of a .dir test is
			// imported by its first file's name ("./a" is test/a) whatever
			// its package clause says.
			stem := strings.TrimSuffix(e.Name(), ".go")
			p = &langPkg{name: name, stem: stem, path: langPkgPath(name, stem)}
			byName[name] = p
			pkgs = append(pkgs, p)
		}
		p.files = append(p.files, file)
	}
	if len(pkgs) == 0 {
		return nil, fmt.Errorf("no Go files in %s", tc.DirPath)
	}
	return pkgs, nil
}

// unjoin returns the errors joined in err (by errors.Join), or err itself.
func unjoin(err error) []error {
	if err == nil {
		return nil
	}
	if joined, ok := err.(interface{ Unwrap() []error }); ok {
		var out []error
		for _, e := range joined.Unwrap() {
			out = append(out, unjoin(e)...)
		}
		return out
	}
	return []error{err}
}

// hasBlockingParseErrors reports whether errs (the parse errors of a
// package) include one after which gc would not type-check the package.
func hasBlockingParseErrors(errs []langError) bool {
	for _, e := range errs {
		if !diag.IsRecoverableParseError(e.raw) {
			return true
		}
	}
	return false
}

// translateDiag rewrites a go/parser or go/types diagnostic at pos into gc's
// wording, which errorcheck tests match.
func translateDiag(msg string, pos token.Position) string {
	src, _ := os.ReadFile(pos.Filename)
	return diag.Translate(msg, pos.Filename, src, pos.Offset)
}

// allOverflowErrors reports whether every error is a constant overflowing a
// type, which in a test that gc accepts means the test assumes a 64-bit int.
func allOverflowErrors(errs []langError) bool {
	for _, e := range errs {
		if !strings.Contains(e.msg, "(overflows)") && !strings.Contains(e.msg, "overflows int") {
			return false
		}
	}
	return len(errs) > 0
}

// langPkgPath returns the import path of a test package with the given
// package name whose first file is stem.go. Non-main packages live under
// "test/" (like cmd/compile's -D test), so "./a" imports test/a and cannot
// collide with real SiGo stdlib packages.
func langPkgPath(name, stem string) string {
	if name == "main" {
		return "main"
	}
	return "test/" + stem
}

func joinLangErrors(errs []langError) string {
	var b strings.Builder
	for i, e := range errs {
		if i == 10 {
			fmt.Fprintf(&b, "... and %d more\n", len(errs)-10)
			break
		}
		b.WriteString(e.String())
		b.WriteByte('\n')
	}
	return strings.TrimSpace(b.String())
}

// matchExpectedErrors implements cmd/internal/testdir's errorCheck: every
// `// ERROR "rx"` must match an error reported on its line, and every error
// reported in the target package must be claimed by some expectation. On
// failure it returns the kind of the first mismatch (for failure clustering)
// and a full description.
func matchExpectedErrors(p *langPkg) (kind, detail string) {
	var want []langtest.ExpectedError
	for _, f := range p.files {
		src, err := os.ReadFile(f)
		if err != nil {
			return "read error", err.Error()
		}
		exp, err := langtest.ParseExpectedErrors(filepath.Base(f), src)
		if err != nil {
			return "bad ERROR annotation", err.Error()
		}
		want = append(want, exp...)
	}

	if os.Getenv("SIGO_LANG_DUMP_ERRORS") != "" {
		// Debugging aid: show every error collected for the package.
		for _, e := range p.errors {
			fmt.Fprintf(os.Stderr, "collected: %s\n", e)
		}
	}

	// Deduplicate identical messages (parser + type checker can repeat).
	seen := map[string]bool{}
	var out []langError
	for _, e := range p.errors {
		if !seen[e.String()] {
			seen[e.String()] = true
			out = append(out, e)
		}
	}

	var problems []string
	note := func(k, msg string) {
		if kind == "" {
			kind = k
		}
		problems = append(problems, msg)
	}
	for _, we := range want {
		var onLine, rest []langError
		for _, e := range out {
			if e.file == we.File && e.line == we.Line {
				onLine = append(onLine, e)
			} else {
				rest = append(rest, e)
			}
		}
		if len(onLine) == 0 {
			note("missing error", fmt.Sprintf("%s:%d: missing error %s", we.File, we.Line, we.Raw))
			out = rest
			continue
		}
		matched := false
		for _, e := range onLine {
			ok := false
			for _, re := range we.Patterns {
				if re.MatchString(e.msg) {
					ok = true
					break
				}
			}
			if ok {
				matched = true
			} else {
				rest = append(rest, e)
			}
		}
		out = rest
		if !matched {
			var msgs []string
			for _, e := range onLine {
				msgs = append(msgs, e.msg)
			}
			note("message mismatch", fmt.Sprintf("%s:%d: no match for %s in: %s", we.File, we.Line, we.Raw, strings.Join(msgs, " | ")))
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].line < out[j].line })
	for _, e := range out {
		note("unexpected error", "unmatched error: "+e.String())
	}
	if len(problems) == 0 {
		return "", ""
	}
	if len(problems) > 10 {
		problems = append(problems[:10], "... and "+strconv.Itoa(len(problems)-10)+" more")
	}
	return kind, strings.Join(problems, "\n")
}
