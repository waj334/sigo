package testing

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"
)

var (
	verboseFlag bool
	shortFlag   bool
	runFilter   string
)

// Verbose reports whether the -v flag is set.
func Verbose() bool { return verboseFlag }

// Short reports whether the -short flag is set.
func Short() bool { return shortFlag }

// Testing reports whether the current binary is a test binary built by sigoc test.
func Testing() bool { return true }

func writeOut(s string) {
	if os.Stdout != nil {
		_, _ = os.Stdout.WriteString(s)
		return
	}
	print(s)
}

// TB is the interface common to T, B, and F.
type TB interface {
	Cleanup(func())
	Error(args ...any)
	Errorf(format string, args ...any)
	Fail()
	FailNow()
	Failed() bool
	Fatal(args ...any)
	Fatalf(format string, args ...any)
	Helper()
	Log(args ...any)
	Logf(format string, args ...any)
	Name() string
	Setenv(key, value string)
	Skip(args ...any)
	SkipNow()
	Skipf(format string, args ...any)
	Skipped() bool
	private()
}

type common struct {
	mu       sync.Mutex
	name     string
	parent   *common
	output   []string
	cleanups []func()
	failed   bool
	skipped  bool
	finished bool
}

func (c *common) private() {}

func (c *common) Name() string { return c.name }

func (c *common) Helper() {}

func (c *common) Cleanup(f func()) {
	c.mu.Lock()
	c.cleanups = append(c.cleanups, f)
	c.mu.Unlock()
}

func (c *common) runCleanups() {
	for {
		c.mu.Lock()
		n := len(c.cleanups)
		if n == 0 {
			c.mu.Unlock()
			return
		}
		fn := c.cleanups[n-1]
		c.cleanups = c.cleanups[:n-1]
		c.mu.Unlock()
		fn()
	}
}

func (c *common) Setenv(key, value string) {
	prev, hadPrev := os.LookupEnv(key)
	if err := os.Setenv(key, value); err != nil {
		c.Fatalf("cannot set environment variable %s: %v", key, err)
	}
	c.Cleanup(func() {
		if hadPrev {
			_ = os.Setenv(key, prev)
		} else {
			_ = os.Unsetenv(key)
		}
	})
}

func (c *common) log(s string) {
	trimmed := strings.TrimRight(s, "\n")
	c.mu.Lock()
	for _, line := range strings.Split(trimmed, "\n") {
		c.output = append(c.output, "    "+line)
	}
	c.mu.Unlock()
}

func (c *common) Log(args ...any) {
	c.log(fmt.Sprintln(args...))
}

func (c *common) Logf(format string, args ...any) {
	c.log(fmt.Sprintf(format, args...))
}

func (c *common) Fail() {
	c.mu.Lock()
	c.failed = true
	p := c.parent
	c.mu.Unlock()
	if p != nil {
		p.Fail()
	}
}

func (c *common) Failed() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.failed
}

func (c *common) FailNow() {
	c.Fail()
	c.mu.Lock()
	c.finished = true
	c.mu.Unlock()
	runtime.Goexit()
}

func (c *common) Error(args ...any) {
	c.log(fmt.Sprintln(args...))
	c.Fail()
}

func (c *common) Errorf(format string, args ...any) {
	c.log(fmt.Sprintf(format, args...))
	c.Fail()
}

func (c *common) Fatal(args ...any) {
	c.log(fmt.Sprintln(args...))
	c.FailNow()
}

func (c *common) Fatalf(format string, args ...any) {
	c.log(fmt.Sprintf(format, args...))
	c.FailNow()
}

func (c *common) Skip(args ...any) {
	c.log(fmt.Sprintln(args...))
	c.SkipNow()
}

func (c *common) Skipf(format string, args ...any) {
	c.log(fmt.Sprintf(format, args...))
	c.SkipNow()
}

func (c *common) SkipNow() {
	c.mu.Lock()
	c.skipped = true
	c.finished = true
	c.mu.Unlock()
	runtime.Goexit()
}

func (c *common) Skipped() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.skipped
}

func (c *common) flushOutput() {
	c.mu.Lock()
	lines := append([]string(nil), c.output...)
	c.output = nil
	c.mu.Unlock()
	for _, line := range lines {
		writeOut(line + "\n")
	}
}

// T is a type passed to Test functions to manage test state and support formatted test logs.
type T struct {
	common
}

// Parallel signals that this test is safe to run in parallel; on single-core
// embedded targets tests execute sequentially.
func (t *T) Parallel() {}

// Deadline reports the time at which the test binary will have exceeded its timeout.
func (t *T) Deadline() (deadline time.Time, ok bool) {
	return time.Time{}, false
}

func sanitizeSubtestName(name string) string {
	var b strings.Builder
	for i := 0; i < len(name); i++ {
		ch := name[i]
		if ch == ' ' || ch == '\t' {
			b.WriteByte('_')
		} else {
			b.WriteByte(ch)
		}
	}
	return b.String()
}

func matchesFilter(name, filter string) bool {
	if filter == "" {
		return true
	}
	// Support '/' subtest hierarchy and '|'-separated alternatives.
	filterParts := strings.Split(filter, "/")
	nameParts := strings.Split(name, "/")
	for i := 0; i < len(filterParts) && i < len(nameParts); i++ {
		fp := filterParts[i]
		if fp == "" {
			continue
		}
		np := nameParts[i]
		matchedAlt := false
		for _, alt := range strings.Split(fp, "|") {
			alt = strings.TrimPrefix(strings.TrimSuffix(alt, "$"), "^")
			if alt == "" || strings.Contains(np, alt) {
				matchedAlt = true
				break
			}
		}
		if !matchedAlt {
			return false
		}
	}
	return true
}

func runT(t *T, fn func(*T)) bool {
	if verboseFlag {
		writeOut("=== RUN   " + t.name + "\n")
	}
	start := time.Now()
	done := make(chan struct{})
	var panicked any
	var didPanic bool

	go func() {
		defer func() {
			if r := recover(); r != nil {
				panicked = r
				didPanic = true
				t.Fail()
			}
			t.runCleanups()
			close(done)
		}()
		fn(t)
	}()
	<-done

	if didPanic {
		panic(panicked)
	}

	elapsed := time.Since(start).Seconds()
	switch {
	case t.Failed():
		writeOut(fmt.Sprintf("--- FAIL: %s (%.2fs)\n", t.name, elapsed))
		t.flushOutput()
		return false
	case t.Skipped():
		if verboseFlag {
			writeOut(fmt.Sprintf("--- SKIP: %s (%.2fs)\n", t.name, elapsed))
			t.flushOutput()
		}
		return true
	default:
		if verboseFlag {
			writeOut(fmt.Sprintf("--- PASS: %s (%.2fs)\n", t.name, elapsed))
			t.flushOutput()
		}
		return true
	}
}

// Run runs f as a subtest of t called name.
func (t *T) Run(name string, f func(t *T)) bool {
	fullName := t.name + "/" + sanitizeSubtestName(name)
	if !matchesFilter(fullName, runFilter) {
		return true
	}
	sub := &T{
		common: common{
			name:   fullName,
			parent: &t.common,
		},
	}
	return runT(sub, f)
}

// B is a type passed to Benchmark functions to manage benchmark timing and iteration count.
type B struct {
	common
	N int
}

func (b *B) ResetTimer()                         {}
func (b *B) StartTimer()                         {}
func (b *B) StopTimer()                          {}
func (b *B) ReportAllocs()                       {}
func (b *B) SetBytes(n int64)                    {}
func (b *B) ReportMetric(n float64, unit string) {}

func (b *B) Run(name string, f func(b *B)) bool {
	sub := &B{
		common: common{
			name:   b.name + "/" + sanitizeSubtestName(name),
			parent: &b.common,
		},
		N: 1,
	}
	done := make(chan struct{})
	go func() {
		defer func() {
			sub.runCleanups()
			close(done)
		}()
		f(sub)
	}()
	<-done
	return !sub.Failed()
}

// F is a stub fuzzing type so packages containing FuzzXxx functions compile cleanly.
type F struct {
	common
}

func (f *F) Add(args ...any) {}
func (f *F) Fuzz(ff any)     {}

// InternalTest is an internal type exported for test main synthesis by sigoc test.
type InternalTest struct {
	Name string
	F    func(*T)
}

// InternalBenchmark is an internal type exported for benchmark compatibility.
type InternalBenchmark struct {
	Name string
	F    func(*B)
}

// M is a type passed to a TestMain function to run the actual tests.
type M struct {
	tests []InternalTest
}

// Run runs the tests and returns an exit code to pass to os.Exit.
func (m *M) Run() int {
	allOK := true
	ran := 0
	for _, tc := range m.tests {
		if !matchesFilter(tc.Name, runFilter) {
			continue
		}
		ran++
		t := &T{common: common{name: tc.Name}}
		if !runT(t, tc.F) {
			allOK = false
		}
	}
	if !allOK {
		writeOut("FAIL\n")
		return 1
	}
	if ran == 0 && runFilter != "" {
		writeOut("testing: warning: no tests to run\n")
	}
	writeOut("PASS\n")
	return 0
}

// RunMain configures test flags and executes tests (via testMain if non-nil, or m.Run directly).
func RunMain(tests []InternalTest, verbose, short bool, filter string, testMain func(*M)) int {
	verboseFlag = verbose
	shortFlag = short
	runFilter = filter
	m := &M{tests: tests}
	if testMain != nil {
		testMain(m)
		return 0
	}
	return m.Run()
}
