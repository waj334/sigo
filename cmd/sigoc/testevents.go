package main

import (
	"bytes"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// 'sigoc test --json' adds two events to the build events (see eventStream):
//
//	testPackage {package, dir, action: start|pass|fail|skip, elapsed, reason}
//	test        {package, test, action: run|output|pass|fail|skip, elapsed, output}
//
// A test event without a test name is package output. Tests run one package
// at a time, so the build events between a package's start and its result
// belong to it. Elapsed times are in seconds.

func (s *eventStream) testPackage(pkg, dir, action string, elapsed time.Duration, reason string) {
	e := event{"event": "testPackage", "package": pkg, "action": action}
	if dir != "" {
		e["dir"] = dir
	}
	if action == "pass" || action == "fail" {
		e["elapsed"] = elapsed.Seconds()
	}
	if reason != "" {
		e["reason"] = reason
	}
	s.emit(e)
}

func (s *eventStream) test(pkg, name, action string, elapsed float64, output string) {
	e := event{"event": "test", "package": pkg, "action": action}
	if name != "" {
		e["test"] = name
	}
	switch action {
	case "output":
		e["output"] = output
	case "pass", "fail", "skip":
		e["elapsed"] = elapsed
	}
	s.emit(e)
}

var (
	testRunLine    = regexp.MustCompile(`^=== RUN\s+(\S+)$`)
	testResultLine = regexp.MustCompile(`^--- (PASS|FAIL|SKIP): (\S+) \(([0-9.]+)s\)$`)
)

// testOutputParser turns a test binary's verbose output into test events.
// SiGo's testing package prints a test's log after its result line,
// indented, so a result is held back until its log has been read and is
// reported after it.
type testOutputParser struct {
	s   *eventStream
	pkg string

	mu      sync.Mutex
	buf     bytes.Buffer
	running []string // tests that have started and not finished, innermost last
	pending *pendingResult
}

type pendingResult struct {
	name, action string
	elapsed      float64
}

func newTestOutputParser(s *eventStream, pkg string) *testOutputParser {
	return &testOutputParser{s: s, pkg: pkg}
}

func (p *testOutputParser) Write(b []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.buf.Write(b)
	for {
		i := bytes.IndexByte(p.buf.Bytes(), '\n')
		if i < 0 {
			return len(b), nil
		}
		p.line(strings.TrimRight(string(p.buf.Next(i+1)), "\r\n"))
	}
}

func (p *testOutputParser) line(line string) {
	if p.pending != nil && strings.HasPrefix(line, "    ") {
		p.s.test(p.pkg, p.pending.name, "output", 0, strings.TrimPrefix(line, "    ")+"\n")
		return
	}
	p.flushResult()
	if m := testRunLine.FindStringSubmatch(line); m != nil {
		p.running = append(p.running, m[1])
		p.s.test(p.pkg, m[1], "run", 0, "")
		return
	}
	if m := testResultLine.FindStringSubmatch(line); m != nil {
		elapsed, _ := strconv.ParseFloat(m[3], 64)
		p.pending = &pendingResult{name: m[2], action: strings.ToLower(m[1]), elapsed: elapsed}
		return
	}
	name := ""
	if n := len(p.running); n > 0 && line != "PASS" && line != "FAIL" {
		name = p.running[n-1]
	}
	p.s.test(p.pkg, name, "output", 0, line+"\n")
}

func (p *testOutputParser) flushResult() {
	r := p.pending
	if r == nil {
		return
	}
	p.pending = nil
	for i := len(p.running) - 1; i >= 0; i-- {
		if p.running[i] == r.name {
			p.running = append(p.running[:i], p.running[i+1:]...)
			break
		}
	}
	p.s.test(p.pkg, r.name, r.action, r.elapsed, "")
}

// Close reports what's left: a partial last line, a held-back result, and
// tests that never finished (a crash or a timeout), which fail.
func (p *testOutputParser) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if rest := strings.TrimRight(p.buf.String(), "\r\n"); rest != "" {
		p.line(rest)
	}
	p.buf.Reset()
	p.flushResult()
	for i := len(p.running) - 1; i >= 0; i-- {
		p.s.test(p.pkg, p.running[i], "fail", 0, "")
	}
	p.running = nil
}
