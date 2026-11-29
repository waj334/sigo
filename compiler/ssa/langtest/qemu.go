package langtest

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/internal/goroot"
)

// QEMU target used to execute `// run` tests headlessly.
const (
	qemuMachine     = "mps2-an500"
	qemuCPU         = "mps2an500"
	qemuPlatformPkg = "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
	qemuStackSize   = "16384" // Go tests assume growable stacks; some recurse deeply

	qemuBuildLimit = 10 * time.Minute
)

// QEMURunner builds runnable language tests with sigoc for the QEMU
// mps2-an500 (Cortex-M7) platform and executes them under qemu-system-arm with
// semihosting, checking the exit status and output.
//
// Tool locations can be overridden with SIGOC, QEMU_SYSTEM_ARM and
// SIGO_CHIP_DIR (the pkg.si-go.dev/chip checkout; defaults to ../chip next to
// SIGOROOT).
type QEMURunner struct {
	sigoc   string
	qemu    string
	chipDir string
	workDir string
	timeout time.Duration
	env     []string
}

// NewQEMURunner locates sigoc, qemu-system-arm and the chip module. It returns
// an error if any of them is unavailable so callers can skip the run stage.
func NewQEMURunner(timeout time.Duration) (*QEMURunner, error) {
	sigoRoot, err := goroot.FindSigoRoot()
	if err != nil {
		return nil, err
	}

	qemu := os.Getenv("QEMU_SYSTEM_ARM")
	if qemu == "" {
		if qemu, err = exec.LookPath("qemu-system-arm"); err != nil {
			return nil, errors.New("qemu-system-arm not found (install it or set QEMU_SYSTEM_ARM)")
		}
	}

	sigoc := os.Getenv("SIGOC")
	if sigoc == "" {
		sigoc = filepath.Join(sigoRoot, "bin", "sigoc")
	}
	if _, err := os.Stat(sigoc); err != nil {
		return nil, fmt.Errorf("sigoc not found at %s (run `make sigo` or set SIGOC)", sigoc)
	}

	chipDir := os.Getenv("SIGO_CHIP_DIR")
	if chipDir == "" {
		chipDir = filepath.Join(filepath.Dir(sigoRoot), "chip")
	}
	platformDir := filepath.Join(chipDir, "arm", "cortexm", "platform", "qemu", "mps2an500")
	if _, err := os.Stat(platformDir); err != nil {
		return nil, fmt.Errorf("QEMU platform package not found at %s (set SIGO_CHIP_DIR)", platformDir)
	}

	workDir, err := os.MkdirTemp("", "sigo-langtest-run-*")
	if err != nil {
		return nil, err
	}

	env := os.Environ()
	if os.Getenv("LD") == "" {
		if _, err := exec.LookPath("ld.lld"); err == nil {
			env = append(env, "LD=ld.lld")
		}
	}

	return &QEMURunner{
		sigoc:   sigoc,
		qemu:    qemu,
		chipDir: chipDir,
		workDir: workDir,
		timeout: timeout,
		env:     env,
	}, nil
}

// Close removes the runner's temporary build directories.
func (q *QEMURunner) Close() {
	if q != nil && q.workDir != "" {
		_ = os.RemoveAll(q.workDir)
	}
}

// Run builds and executes tc. compiled is the test's result from the compile
// stages; it is returned updated with the run outcome.
func (q *QEMURunner) Run(tc TestCase, compiled Result) Result {
	start := time.Now()
	res := compiled
	fail := func(step FailStage, detail string) Result {
		res.Status = StatusXFail
		res.Step = step
		res.Signature = NormalizeSignature(step, detail)
		res.Detail = detail
		res.Duration += time.Since(start)
		return res
	}

	dir, err := os.MkdirTemp(q.workDir, strings.NewReplacer("/", "_", ".go", "").Replace(tc.RelPath)+"-*")
	if err != nil {
		return fail(StepQEMUBuild, err.Error())
	}
	defer os.RemoveAll(dir)

	if err := q.writeModule(tc, dir); err != nil {
		return fail(StepQEMUBuild, err.Error())
	}

	elf := filepath.Join(dir, "test.elf")
	buildCtx, cancel := context.WithTimeout(context.Background(), qemuBuildLimit)
	defer cancel()
	build := exec.CommandContext(buildCtx, q.sigoc, "build",
		"--cpu", qemuCPU, "--float", "hardfp", "-O0",
		"--stack-size="+qemuStackSize, "-j", "2", "-o", elf, ".")
	build.Dir = dir
	build.Env = q.env
	out, err := build.CombinedOutput()
	if err != nil {
		return fail(StepQEMUBuild, buildError(out, err))
	}

	runCtx, cancelRun := context.WithTimeout(context.Background(), q.timeout)
	defer cancelRun()
	run := exec.CommandContext(runCtx, q.qemu,
		"-machine", qemuMachine, "-nographic", "-monitor", "none", "-serial", "none",
		"-semihosting-config", "enable=on,target=native",
		"-kernel", elf)
	var stdout, stderr bytes.Buffer
	run.Stdout = &stdout
	run.Stderr = &stderr
	err = run.Run()
	got := strings.ReplaceAll(stdout.String(), "\r\n", "\n")
	if runCtx.Err() != nil {
		return fail(StepQEMURun, fmt.Sprintf("timeout after %s\n--- output ---\n%s", q.timeout, tail(got)))
	}
	if err != nil {
		return fail(StepQEMURun, fmt.Sprintf("%v: %s\n--- output ---\n%s%s", err, lastLine(got), tail(got), stderr.String()))
	}

	want := ""
	if tc.OutPath != "" {
		b, err := os.ReadFile(tc.OutPath)
		if err != nil {
			return fail(StepQEMURun, err.Error())
		}
		want = string(b)
	}
	if got != want {
		return fail(StepQEMURun, fmt.Sprintf("output mismatch\n--- want ---\n%s\n--- got ---\n%s", tail(want), tail(got)))
	}

	res.Status = StatusPass
	res.Step = StepDone
	res.Signature = ""
	res.Detail = ""
	res.Duration += time.Since(start)
	return res
}

var relImportRe = regexp.MustCompile(`"\./([\w.-]+)"`)

// writeModule lays tc out as a Go module in dir: the main package at the root,
// every other package of a <name>.dir test in its own subdirectory (with
// "./pkg" imports rewritten to module paths), plus a file importing the QEMU
// platform package.
func (q *QEMURunner) writeModule(tc TestCase, dir string) error {
	goMod := fmt.Sprintf("module langtest\n\ngo 1.26\n\nrequire pkg.si-go.dev/chip v0.0.0\n\nreplace pkg.si-go.dev/chip => %s\n", q.chipDir)
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte(goMod), 0o644); err != nil {
		return err
	}

	var files []string
	if tc.Directive.Action.IsDirAction() {
		if tc.DirPath == "" {
			return fmt.Errorf("missing directory for %s", tc.RelPath)
		}
		entries, err := os.ReadDir(tc.DirPath)
		if err != nil {
			return err
		}
		for _, e := range entries {
			if !e.IsDir() && filepath.Ext(e.Name()) == ".go" {
				files = append(files, filepath.Join(tc.DirPath, e.Name()))
			}
		}
	} else {
		files = []string{tc.AbsPath}
		// Further files of the package listed on the directive line.
		for _, flag := range tc.Directive.Flags {
			if strings.HasSuffix(flag, ".go") && !strings.HasPrefix(flag, "-") {
				files = append(files, filepath.Join(filepath.Dir(tc.AbsPath), flag))
			}
		}
	}

	pkgDirs := map[string]string{}
	for _, f := range files {
		if d, err := ParseDirectiveFile(f); err == nil && d.SkipReason == "buildtag" {
			continue
		}
		name, err := PackageName(f)
		if err != nil {
			return err
		}
		src, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		src = relImportRe.ReplaceAll(src, []byte(`"langtest/$1"`))
		// A non-main package is imported by its first file's name ("./a").
		dst := dir
		if name != "main" {
			if _, ok := pkgDirs[name]; !ok {
				pkgDirs[name] = strings.TrimSuffix(filepath.Base(f), ".go")
			}
			dst = filepath.Join(dir, pkgDirs[name])
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
		}
		if err := os.WriteFile(filepath.Join(dst, filepath.Base(f)), src, 0o644); err != nil {
			return err
		}
	}

	platform := fmt.Sprintf("package main\n\nimport _ %q\n", qemuPlatformPkg)
	return os.WriteFile(filepath.Join(dir, "zz_sigo_qemu_platform.go"), []byte(platform), 0o644)
}

var buildErrRe = regexp.MustCompile(`(?i)(error|undefined|panic)`)

// buildError extracts the most informative line of sigoc's output.
func buildError(out []byte, err error) string {
	lines := strings.Split(string(out), "\n")
	var picked string
	for _, l := range lines {
		l = strings.TrimSpace(l)
		if strings.HasPrefix(l, "Command failed:") || strings.HasPrefix(l, "Compiler error:") {
			continue
		}
		if buildErrRe.MatchString(l) {
			picked = l
			break
		}
	}
	if picked == "" {
		picked = err.Error()
	}
	return picked + "\n--- sigoc output ---\n" + tail(string(out))
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		return s[i+1:]
	}
	return s
}

func tail(s string) string {
	const max = 4096
	if len(s) > max {
		return "..." + s[len(s)-max:]
	}
	return s
}
