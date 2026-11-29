package langtest

import (
	"bufio"
	"go/build/constraint"
	"os"
	"regexp"
	"strings"
)

// Action represents the test directive on the first non-build-tag comment line
// of a Go language test file (matching $GOROOT/test/run.go).
type Action string

const (
	ActionUnknown          Action = ""
	ActionCompile          Action = "compile"
	ActionCompileDir       Action = "compiledir"
	ActionBuild            Action = "build"
	ActionBuildDir         Action = "builddir"
	ActionRun              Action = "run"
	ActionRunDir           Action = "rundir"
	ActionRunInDir         Action = "runindir"
	ActionCmpOut           Action = "cmpout"
	ActionErrorCheck       Action = "errorcheck"
	ActionErrorCheckDir    Action = "errorcheckdir"
	ActionErrorCheckAndRun Action = "errorcheckandrundir"
	ActionAsmCheck         Action = "asmcheck"
	ActionRunOutput        Action = "runoutput"
	ActionErrorCheckOutput Action = "errorcheckoutput"
	ActionSkip             Action = "skip"
)

// Directive holds the parsed test header from a Go language test file.
type Directive struct {
	Action     Action
	Flags      []string
	BuildExpr  constraint.Expr
	SkipReason string // non-empty if the test is inherently unsupported or skipped
}

// TargetBuildTags defines the Go build-constraint tags used to evaluate
// //go:build and // +build lines in $GOROOT/test against SiGo's ARM bare-metal
// 32-bit target.
var TargetBuildTags = map[string]bool{
	"arm":       true,
	"linux":     true,
	"unix":      true,
	"baremetal": true,
	"sigo":      true,
	"go1.1":     true,
	"go1.2":     true,
	"go1.3":     true,
	"go1.4":     true,
	"go1.5":     true,
	"go1.6":     true,
	"go1.7":     true,
	"go1.8":     true,
	"go1.9":     true,
	"go1.10":    true,
	"go1.11":    true,
	"go1.12":    true,
	"go1.13":    true,
	"go1.14":    true,
	"go1.15":    true,
	"go1.16":    true,
	"go1.17":    true,
	"go1.18":    true,
	"go1.19":    true,
	"go1.20":    true,
	"go1.21":    true,
	"go1.22":    true,
	"go1.23":    true,
	"go1.24":    true,
	"go1.25":    true,
	"go1.26":    true,
}

// Flags on a test's directive line are cmd/compile flags. Most only tune gc's
// optimizer or debug output and do not change the language semantics being
// tested, so they are ignored. The ones below change what is being tested:
//
//   - semanticFlags change the language (version, experiments) or the build
//     mode (runtime-internal compilation, sanitizers, shared linking) and make
//     the test inapplicable to SiGo whatever the action.
//   - remarkFlags make gc emit optimizer remarks (escape analysis, inlining,
//     liveness, nil/bounds-check elimination, write barriers) that errorcheck
//     tests match against `// ERROR` comments; those tests check gc's
//     optimizer, not Go language semantics.
var semanticFlags = []string{
	"-lang=",
	"-goexperiment",
	"-std",
	"-+",
	"-compiling-runtime",
	"-race",
	"-msan",
	"-asan",
	"-shared",
	"-dynlink",
	"-linkshared",
}

var remarkFlags = []string{
	"-m",
	"-live",
	"-S",
	"-wb",
	"-json",
	"-d=",
	"-spectre",
}

// benignDebugFlags are -d= debug flags that do not produce remarks.
var benignDebugFlags = map[string]bool{
	"-d=panic":               true,
	"-d=ssa/check/on":        true,
	"-d=checkptr":            true,
	"-d=checkptr=0":          true,
	"-d=checkptr=1":          true,
	"-d=softfloat":           true,
	"-d=wrapglobalmapinit=0": true,
}

func hasFlag(flags []string, set []string) bool {
	for _, fl := range flags {
		fl = strings.TrimPrefix(fl, "-gcflags=")
		fl = strings.TrimPrefix(fl, "all=")
		if !strings.HasPrefix(fl, "-") {
			continue
		}
		if benignDebugFlags[fl] {
			continue
		}
		for _, prefix := range set {
			if fl == prefix || strings.HasPrefix(fl, prefix) {
				return true
			}
		}
	}
	return false
}

// ParseDirectiveFile reads the header comments of filename and extracts its
// build constraints and test action directive.
func ParseDirectiveFile(filename string) (Directive, error) {
	f, err := os.Open(filename)
	if err != nil {
		return Directive{}, err
	}
	defer f.Close()

	var lines []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := scanner.Text()
		lines = append(lines, line)
		if strings.HasPrefix(strings.TrimSpace(line), "package ") {
			break
		}
		if len(lines) >= 64 {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return Directive{}, err
	}
	return ParseDirectiveLines(lines), nil
}

// ParseDirectiveLines parses build constraints and the action directive from
// the leading lines of a Go language test file.
func ParseDirectiveLines(lines []string) Directive {
	var d Directive
	var plusBuild constraint.Expr
	var goBuild constraint.Expr

	for _, raw := range lines {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "package ") {
			break
		}
		if !strings.HasPrefix(line, "//") {
			continue
		}

		if constraint.IsGoBuild(line) {
			if expr, err := constraint.Parse(line); err == nil {
				goBuild = expr
			}
			continue
		}
		if constraint.IsPlusBuild(line) {
			if expr, err := constraint.Parse(line); err == nil {
				if plusBuild == nil {
					plusBuild = expr
				} else {
					plusBuild = &constraint.AndExpr{X: plusBuild, Y: expr}
				}
			}
			continue
		}

		// First non-build comment line carries the test directive.
		if d.Action == ActionUnknown {
			body := strings.TrimSpace(strings.TrimPrefix(line, "//"))
			fields := strings.Fields(body)
			if len(fields) == 0 {
				continue
			}
			// Ignore license comments if a file has no directive.
			if fields[0] == "Copyright" {
				continue
			}
			d.Action = Action(fields[0])
			if len(fields) > 1 {
				d.Flags = fields[1:]
			}
		}
	}

	if goBuild != nil {
		d.BuildExpr = goBuild
	} else {
		d.BuildExpr = plusBuild
	}

	d.SkipReason = classifyDirectiveSkip(d)
	return d
}

func classifyDirectiveSkip(d Directive) string {
	if d.BuildExpr != nil {
		ok := d.BuildExpr.Eval(func(tag string) bool {
			return TargetBuildTags[tag]
		})
		if !ok {
			return "buildtag"
		}
	}

	if hasFlag(d.Flags, semanticFlags) {
		return "gc_flag"
	}

	switch d.Action {
	case ActionCompile, ActionCompileDir, ActionBuild, ActionBuildDir,
		ActionRun, ActionRunDir, ActionCmpOut:
		return ""
	case ActionRunInDir:
		return "unsupported_action:runindir"
	case ActionErrorCheck, ActionErrorCheckDir:
		if hasFlag(d.Flags, remarkFlags) {
			return "gc_flag"
		}
		return ""
	case ActionSkip:
		return "upstream_skip"
	case ActionAsmCheck:
		return "asmcheck"
	case ActionRunOutput, ActionErrorCheckOutput:
		return "meta_output"
	case ActionErrorCheckAndRun:
		return "unsupported_action:" + string(d.Action)
	case ActionUnknown:
		return "no_directive"
	default:
		return "unsupported_action:" + string(d.Action)
	}
}

// IsDirAction reports whether the action compiles/runs a companion <name>.dir
// directory rather than the stub .go file itself.
func (a Action) IsDirAction() bool {
	switch a {
	case ActionCompileDir, ActionBuildDir, ActionRunDir, ActionRunInDir, ActionErrorCheckDir:
		return true
	default:
		return false
	}
}

// IsErrorCheck reports whether the action expects compile/type errors matching
// inline `// ERROR "..."` comments.
func (a Action) IsErrorCheck() bool {
	return a == ActionErrorCheck || a == ActionErrorCheckDir
}

// IsRunnable reports whether the action expects runtime execution in StageRun.
func (a Action) IsRunnable() bool {
	switch a {
	case ActionRun, ActionRunDir, ActionRunInDir, ActionCmpOut:
		return true
	default:
		return false
	}
}

// ExpectedError represents a single `// ERROR "regex"` expectation on a line
// of an errorcheck test file.
type ExpectedError struct {
	File     string
	Line     int
	Patterns []*regexp.Regexp
	Raw      string
}

var (
	errorCommentRe = regexp.MustCompile(`//\s*(?:GC_)?ERROR\s+(.*)$`)
	quotedStringRe = regexp.MustCompile(`"((?:[^"\\]|\\.)*)"`)
	lineMacroRe    = regexp.MustCompile(`LINE([+-]\d+)?`)
)

// ParseExpectedErrors scans src for inline `// ERROR "regex1" "regex2"`
// annotations (matching $GOROOT/test/run.go).
func ParseExpectedErrors(filename string, src []byte) ([]ExpectedError, error) {
	var out []ExpectedError
	short := filename
	if idx := strings.LastIndexAny(filename, `/\`); idx >= 0 {
		short = filename[idx+1:]
	}
	lines := strings.Split(string(src), "\n")
	for idx, line := range lines {
		if strings.Contains(line, "////") {
			continue
		}
		m := errorCommentRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		rest := m[1]
		matches := quotedStringRe.FindAllStringSubmatch(rest, -1)
		if len(matches) == 0 {
			continue
		}
		lineNum := idx + 1
		var patterns []*regexp.Regexp
		for _, qm := range matches {
			pat := unescapeQuoted(qm[1])
			pat = lineMacroRe.ReplaceAllStringFunc(pat, func(tok string) string {
				n := lineNum
				if len(tok) > 4 {
					delta := 0
					for i := 5; i < len(tok); i++ {
						delta = delta*10 + int(tok[i]-'0')
					}
					if tok[4] == '+' {
						n += delta
					} else {
						n -= delta
					}
				}
				return regexp.QuoteMeta(short) + ":" + itoa(n)
			})
			re, err := regexp.Compile(pat)
			if err != nil {
				// Fall back to literal match if upstream regex uses Go-specific
				// syntax edge cases.
				re = regexp.MustCompile(regexp.QuoteMeta(pat))
			}
			patterns = append(patterns, re)
		}
		out = append(out, ExpectedError{
			File:     filename,
			Line:     lineNum,
			Patterns: patterns,
			Raw:      strings.TrimSpace(rest),
		})
	}
	return out, nil
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := false
	if n < 0 {
		neg = true
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

func unescapeQuoted(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) {
			next := s[i+1]
			switch next {
			case '"', '\\':
				b.WriteByte(next)
				i++
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}
