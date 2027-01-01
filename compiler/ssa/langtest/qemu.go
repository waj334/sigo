package langtest

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pkg.si-go.dev/sigo/internal/goroot"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// qemuTarget is a QEMU machine that executes `// run` tests headlessly.
type qemuTarget struct {
	machine     string   // qemu -machine
	system      string   // qemu-system-<system>
	cpu         string   // sigoc --cpu
	buildFlags  []string // extra sigoc build flags
	qemuFlags   []string // extra qemu flags
	platformPkg string   // chip platform package the test imports
	platformDir string   // its directory below the chip module

	// bundledToolchain marks targets only SiGo's own clang and ld.lld can
	// build (Xtensa: stock LLVM has neither the esp32s3 CPU nor Xtensa
	// linking). Their builds ignore CC, LD and OBJCOPY overrides and use the
	// bundled tools next to sigoc.
	bundledToolchain bool

	// Overrides of qemuStackSize and qemuMainStackSize (0 keeps them), and a
	// factor for the run timeout (0 or 1 keeps it). Xtensa's windowed ABI
	// gives every frame at least 48 bytes, and its emulation is slower.
	stackSize     int
	mainStackSize int
	timeoutScale  int

	// espFlash, when set, names the Espressif chip whose machine boots from
	// flash: the test ELF becomes a whole flash image (ROM, second-stage
	// bootloader, partition table, app) instead of a -kernel image.
	espFlash string
}

// qemuTargets are the targets SIGO_LANGTEST_TARGET selects; mps2an500 is the
// default.
var qemuTargets = map[string]qemuTarget{
	"mps2an500": {
		machine:     "mps2-an500",
		system:      "arm",
		cpu:         "mps2an500",
		buildFlags:  []string{"--float", "hardfp"},
		platformPkg: "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500",
		platformDir: "arm/cortexm/platform/qemu/mps2an500",
	},
	"rv32virt": {
		machine:       "virt",
		system:        "riscv32",
		cpu:           "rv32virt",
		qemuFlags:     []string{"-bios", "none"},
		platformPkg:   "pkg.si-go.dev/chip/riscv/platform/qemu/rv32virt",
		platformDir:   "riscv/platform/qemu/rv32virt",
		mainStackSize: 8 << 20,
	},
	"esp32sim": {
		machine:          "sim",
		system:           "xtensa",
		cpu:              "esp32sim",
		qemuFlags:        []string{"-cpu", "esp32", "-smp", "2"},
		platformPkg:      "pkg.si-go.dev/chip/xtensa/platform/qemu/esp32sim",
		platformDir:      "xtensa/platform/qemu/esp32sim",
		bundledToolchain: true,
		stackSize:        65536,
		mainStackSize:    18 << 20,
		timeoutScale:     4,
	},
	"esp32": {
		machine:          "esp32",
		system:           "xtensa",
		cpu:              "esp32qemu",
		buildFlags:       []string{"--tags", "semihosting"},
		qemuFlags:        []string{"-m", "4M"},
		platformPkg:      "pkg.si-go.dev/chip/xtensa/platform/espressif/esp32",
		platformDir:      "xtensa/platform/espressif/esp32",
		bundledToolchain: true,
		stackSize:        16384,
		mainStackSize:    1 << 20,
		timeoutScale:     4,
		espFlash:         "esp32",
	},
	"esp32s3sim": {
		machine:          "sim",
		system:           "xtensa",
		cpu:              "esp32s3sim",
		qemuFlags:        []string{"-cpu", "esp32s3", "-smp", "2"},
		platformPkg:      "pkg.si-go.dev/chip/xtensa/platform/qemu/esp32s3sim",
		platformDir:      "xtensa/platform/qemu/esp32s3sim",
		bundledToolchain: true,
		stackSize:        65536,
		mainStackSize:    18 << 20,
		timeoutScale:     4,
	},
	// Code built for the ESP32-S2's core (soft-float, atomics through
	// interrupt masking, one core) on the sim machine's S3 core, whose
	// options are a superset of the S2's: Espressif's QEMU models no S2.
	"esp32s2sim": {
		machine:          "sim",
		system:           "xtensa",
		cpu:              "esp32s2sim",
		qemuFlags:        []string{"-cpu", "esp32s3"},
		platformPkg:      "pkg.si-go.dev/chip/xtensa/platform/qemu/esp32s2sim",
		platformDir:      "xtensa/platform/qemu/esp32s2sim",
		bundledToolchain: true,
		stackSize:        65536,
		mainStackSize:    18 << 20,
		timeoutScale:     4,
	},
	// The whole-chip ESP32-S3 machine: both cores, the interrupt matrix and
	// its cross-core interrupts, and the ROM and bootloader boot path. The
	// ESP32S3QEMU variant keeps the heap, and so the goroutine stacks, in
	// 16 MB of PSRAM.
	"esp32s3": {
		machine:          "esp32s3",
		system:           "xtensa",
		cpu:              "esp32s3qemu",
		buildFlags:       []string{"--tags", "semihosting"},
		qemuFlags:        []string{"-m", "16M"},
		platformPkg:      "pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3",
		platformDir:      "xtensa/platform/espressif/esp32s3",
		bundledToolchain: true,
		stackSize:        32768,
		mainStackSize:    4 << 20,
		timeoutScale:     4,
		espFlash:         "esp32s3",
	},
}

const (
	qemuStackSize     = 16384  // per-goroutine stack size (fits 1000s of concurrent goroutines in 16MB PSRAM)
	qemuMainStackSize = 262144 // main goroutine stack size (handles deep recursion tests like grow(10000))

	qemuBuildLimit = 3 * time.Minute

	// qemuBuildMemLimit caps each sigoc build's data segment on Linux. A
	// normal test build needs a few hundred MiB; without the cap a compile
	// that blows up (e.g. LLVM splitting a 128 MiB aggregate copy into one
	// operation per byte) can take tens of GiB and kill a CI runner.
	qemuBuildMemLimit = 4 << 30
)

// QEMURunner builds runnable language tests with sigoc for a QEMU platform
// (by default mps2-an500, a Cortex-M7, under qemu-system-arm; set
// SIGO_LANGTEST_TARGET=rv32virt for RISC-V or esp32s3sim for the ESP32-S3's
// Xtensa core under Espressif's QEMU) and executes them with semihosting,
// checking the exit status and output.
//
// Tool locations can be overridden with SIGOC, QEMU_SYSTEM_<ARCH> and
// SIGO_CHIP_DIR (the pkg.si-go.dev/chip checkout; defaults to ../chip next to
// SIGOROOT).
type qemuScratch struct {
	dir          string
	hasMainGo    bool
	cleanupPaths []string
}

type QEMURunner struct {
	target      qemuTarget
	sigoc       string
	stagedSigoc string
	qemu        string
	chipDir     string
	workDir     string
	timeout     time.Duration
	env         []string

	scratchMu   sync.Mutex
	scratchPool []*qemuScratch
	scratchSeq  atomic.Int64
}

// NewQEMURunner locates sigoc, the QEMU system emulator and the chip module.
// It returns an error if any of them is unavailable so callers can skip the
// run stage.
func NewQEMURunner(timeout time.Duration) (*QEMURunner, error) {
	sigoRoot, err := goroot.FindSigoRoot()
	if err != nil {
		return nil, err
	}

	targetName := os.Getenv("SIGO_LANGTEST_TARGET")
	if targetName == "" {
		targetName = "mps2an500"
	}
	target, ok := qemuTargets[targetName]
	if !ok {
		return nil, fmt.Errorf("unknown SIGO_LANGTEST_TARGET %q", targetName)
	}

	qemuBin := "qemu-system-" + target.system
	qemuEnv := "QEMU_SYSTEM_" + strings.ToUpper(target.system)
	qemu := os.Getenv(qemuEnv)
	if qemu == "" {
		if qemu, err = exec.LookPath(qemuBin); err != nil {
			return nil, fmt.Errorf("%s not found (install it or set %s)", qemuBin, qemuEnv)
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
	platformDir := filepath.Join(chipDir, filepath.FromSlash(target.platformDir))
	if _, err := os.Stat(platformDir); err != nil {
		return nil, fmt.Errorf("QEMU platform package not found at %s (set SIGO_CHIP_DIR)", platformDir)
	}

	workDir, err := os.MkdirTemp("", "sigo-langtest-run-*")
	if err != nil {
		return nil, err
	}

	// The bundled tools sit next to the installed sigoc, not the staged copy
	// below.
	toolDir := filepath.Dir(sigoc)

	// Hardlink sigoc into build/ so rebuilding bin/sigoc mid-run cannot fail
	// in-flight test builds with ENOENT or ETXTBSY.
	var stagedSigoc string
	stageCandidate := filepath.Join(sigoRoot, "build", fmt.Sprintf(".sigoc-langtest-%d", os.Getpid()))
	_ = os.Remove(stageCandidate)
	if err := os.MkdirAll(filepath.Dir(stageCandidate), 0o755); err == nil {
		if err := os.Link(sigoc, stageCandidate); err == nil {
			sigoc = stageCandidate
			stagedSigoc = stageCandidate
		}
	}

	env := os.Environ()
	if target.bundledToolchain {
		env = slices.DeleteFunc(env, func(kv string) bool {
			return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") || strings.HasPrefix(kv, "OBJCOPY=")
		})
		for _, tool := range []struct{ env, name string }{{"CC", "clang"}, {"LD", "ld.lld"}, {"OBJCOPY", "llvm-objcopy"}} {
			path := filepath.Join(toolDir, tool.name)
			if _, err := os.Stat(path); err != nil {
				return nil, fmt.Errorf("%s needs SiGo's bundled %s next to sigoc (run `make install-toolchain`)", targetName, tool.name)
			}
			env = append(env, tool.env+"="+path)
		}
	}
	if os.Getenv("SIGOROOT") == "" {
		env = append(env, "SIGOROOT="+sigoRoot)
	}
	if os.Getenv("LD") == "" && !target.bundledToolchain {
		if _, err := exec.LookPath("ld.lld"); err == nil {
			env = append(env, "LD=ld.lld")
		}
	}
	// Pre-populate Go toolchain env vars once so each sigoc build subprocess
	// skips spawning `go env` (see builder.queryGoEnv).
	if out, gErr := exec.Command("go", "env", "GOROOT", "GOPROXY", "GOSUMDB", "GOMODCACHE").Output(); gErr == nil {
		keys := []string{"GOROOT", "GOPROXY", "GOSUMDB", "GOMODCACHE"}
		lines := strings.Split(strings.ReplaceAll(strings.TrimRight(string(out), "\r\n"), "\r\n", "\n"), "\n")
		for i, key := range keys {
			if i < len(lines) && os.Getenv(key) == "" {
				if val := strings.TrimSpace(lines[i]); val != "" {
					env = append(env, key+"="+val)
				}
			}
		}
	}
	env = append(env, "SIGO_ASSUME_GOROOT_FRESH=1")

	return &QEMURunner{
		target:      target,
		sigoc:       sigoc,
		stagedSigoc: stagedSigoc,
		qemu:        qemu,
		chipDir:     chipDir,
		workDir:     workDir,
		timeout:     timeout * time.Duration(max(target.timeoutScale, 1)),
		env:         env,
	}, nil
}

// Close removes the runner's temporary build directories.
func (q *QEMURunner) Close() {
	if q == nil {
		return
	}
	if q.stagedSigoc != "" {
		_ = os.Remove(q.stagedSigoc)
	}
	if q.workDir != "" {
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

	scratch, err := q.acquireScratch()
	if err != nil {
		return fail(StepQEMUBuild, err.Error())
	}
	defer q.releaseScratch(scratch)

	if err := q.prepareScratch(tc, scratch); err != nil {
		return fail(StepQEMUBuild, err.Error())
	}
	dir := scratch.dir

	elf := filepath.Join(dir, "test.elf")
	buildCtx, cancel := context.WithTimeout(context.Background(), qemuBuildLimit)
	defer cancel()
	buildArgs := append([]string{"build", "--no-tui", "--cpu", q.target.cpu}, withExtraTags(q.target.buildFlags, os.Getenv("SIGO_LANGTEST_TAGS"))...)
	buildArgs = append(buildArgs, "-O0", "--stack-size="+strconv.Itoa(q.stackSize()), "-j", "2", "-o", elf, ".")
	build := exec.CommandContext(buildCtx, q.sigoc, buildArgs...)
	build.Dir = dir
	build.Env = q.env
	var buildOut bytes.Buffer
	build.Stdout = &buildOut
	build.Stderr = &buildOut
	err = build.Start()
	if err == nil {
		limitBuildMemory(build.Process.Pid)
		err = build.Wait()
	}
	if err != nil {
		return fail(StepQEMUBuild, buildError(buildOut.Bytes(), err))
	}

	runCtx, cancelRun := context.WithTimeout(context.Background(), q.timeout)
	defer cancelRun()
	runArgs := append([]string{"-machine", q.target.machine, "-nographic", "-monitor", "none", "-serial", "none",
		"-semihosting-config", "enable=on,target=native"}, q.target.qemuFlags...)
	if q.target.espFlash != "" {
		flash := filepath.Join(dir, "flash.bin")
		if err := writeESPFlash(elf, q.target.espFlash, flash); err != nil {
			return fail(StepQEMUBuild, err.Error())
		}
		runArgs = append(runArgs, "-drive", "file="+flash+",if=mtd,format=raw")
	} else {
		runArgs = append(runArgs, "-kernel", elf)
	}
	run := exec.CommandContext(runCtx, q.qemu, runArgs...)
	var output bytes.Buffer
	run.Stdout = &output
	run.Stderr = &output
	err = run.Run()
	got := strings.ReplaceAll(output.String(), "\r\n", "\n")
	if q.target.espFlash != "" {
		// Espressif's QEMU announces the flash chip it attaches.
		got = strings.TrimPrefix(got, "Adding SPI flash device\n")
	}
	if runCtx.Err() != nil {
		return fail(StepQEMURun, fmt.Sprintf("timeout after %s\n--- output ---\n%s", q.timeout, tail(got)))
	}
	if err != nil {
		return fail(StepQEMURun, fmt.Sprintf("%v: %s\n--- output ---\n%s", err, lastLine(got), tail(got)))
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

// withExtraTags adds the comma-separated build tags extra to flags, joining
// them with the target's own --tags (sigoc keeps only the last --tags).
// SIGO_LANGTEST_TAGS sets extra: nilguard, say, runs the suite with nil
// checks left to the MPU.
func withExtraTags(flags []string, extra string) []string {
	if extra == "" {
		return flags
	}
	out := slices.Clone(flags)
	for i := 0; i+1 < len(out); i++ {
		if out[i] == "--tags" {
			out[i+1] += "," + extra
			return out
		}
	}
	return append(out, "--tags", extra)
}

var relImportRe = regexp.MustCompile(`"(?:\.|test)/([\w.-]+)"`)

// acquireScratch returns a reusable per-worker scratch module directory with
// go.mod and zz_sigo_qemu_platform.go already written.
func (q *QEMURunner) acquireScratch() (*qemuScratch, error) {
	q.scratchMu.Lock()
	if n := len(q.scratchPool); n > 0 {
		s := q.scratchPool[n-1]
		q.scratchPool = q.scratchPool[:n-1]
		q.scratchMu.Unlock()
		return s, nil
	}
	q.scratchMu.Unlock()

	dir := filepath.Join(q.workDir, fmt.Sprintf("worker-%d", q.scratchSeq.Add(1)))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := q.writeStaticModuleFiles(dir); err != nil {
		return nil, err
	}
	return &qemuScratch{dir: dir}, nil
}

func (q *QEMURunner) releaseScratch(s *qemuScratch) {
	if s == nil {
		return
	}
	q.scratchMu.Lock()
	q.scratchPool = append(q.scratchPool, s)
	q.scratchMu.Unlock()
}

func (q *QEMURunner) writeStaticModuleFiles(dir string) error {
	goMod := fmt.Sprintf("module zlangtest\n\ngo 1.27\n\nrequire pkg.si-go.dev/chip v0.0.0\n\nreplace pkg.si-go.dev/chip => %s\n", q.chipDir)
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte(goMod), 0o644); err != nil {
		return err
	}
	platform := fmt.Sprintf("package main\n\nimport (\n\t__sigo_rt \"runtime\"\n\t_ %q\n)\n\nfunc init() {\n\t__sigo_rt.MainStackSize = %d\n}\n", q.target.platformPkg, q.mainStackSize())
	return os.WriteFile(filepath.Join(dir, "zz_sigo_qemu_platform.go"), []byte(platform), 0o644)
}

// prepareScratch updates the persistent scratch module directory s for tc,
// overwriting main.go in place for single-file package main tests and cleaning
// any extra files or subpackages written by multi-file or .dir tests.
func (q *QEMURunner) prepareScratch(tc TestCase, s *qemuScratch) error {
	_ = os.Remove(filepath.Join(s.dir, "test.elf"))
	if q.target.espFlash != "" {
		_ = os.Remove(filepath.Join(s.dir, "flash.bin"))
	}
	for _, p := range s.cleanupPaths {
		_ = os.RemoveAll(p)
	}
	s.cleanupPaths = s.cleanupPaths[:0]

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

	type fileEntry struct {
		path string
		pkg  string
		stem string
	}
	var activeFiles []fileEntry
	pkgDirs := map[string]string{}
	importMap := map[string]string{}
	for _, f := range files {
		if d, err := ParseDirectiveFile(f); err == nil && d.SkipReason == "buildtag" {
			continue
		}
		name, err := PackageName(f)
		if err != nil {
			return err
		}
		stem := strings.TrimSuffix(filepath.Base(f), ".go")
		if name != "main" {
			relDir, ok := pkgDirs[name]
			if !ok {
				if name != stem {
					relDir = filepath.ToSlash(filepath.Join(stem, name))
				} else {
					relDir = stem
				}
				pkgDirs[name] = relDir
			}
			importMap[stem] = "zlangtest/" + relDir
			importMap[name] = "zlangtest/" + relDir
		}
		activeFiles = append(activeFiles, fileEntry{path: f, pkg: name, stem: stem})
	}

	rewriteImports := func(src []byte) []byte {
		if !bytes.Contains(src, []byte("./")) && !bytes.Contains(src, []byte(`"test/`)) {
			return src
		}
		return relImportRe.ReplaceAllFunc(src, func(match []byte) []byte {
			sub := relImportRe.FindSubmatch(match)
			if len(sub) == 2 {
				if mapped, ok := importMap[string(sub[1])]; ok {
					return []byte(`"` + mapped + `"`)
				}
				return []byte(`"zlangtest/` + string(sub[1]) + `"`)
			}
			return match
		})
	}

	// Fast path: single-file package main test — overwrite main.go in place.
	if !tc.Directive.Action.IsDirAction() && len(activeFiles) == 1 && activeFiles[0].pkg == "main" {
		src, err := os.ReadFile(activeFiles[0].path)
		if err != nil {
			return err
		}
		src = rewriteImports(src)
		if err := os.WriteFile(filepath.Join(s.dir, "main.go"), src, 0o644); err != nil {
			return err
		}
		s.hasMainGo = true
		return nil
	}

	if s.hasMainGo {
		_ = os.Remove(filepath.Join(s.dir, "main.go"))
		s.hasMainGo = false
	}

	seenCleanup := map[string]bool{}
	trackCleanup := func(p string) {
		if !seenCleanup[p] {
			seenCleanup[p] = true
			s.cleanupPaths = append(s.cleanupPaths, p)
		}
	}

	for _, fe := range activeFiles {
		src, err := os.ReadFile(fe.path)
		if err != nil {
			return err
		}
		src = rewriteImports(src)
		dst := s.dir
		if fe.pkg != "main" {
			relDir := pkgDirs[fe.pkg]
			topSeg, _, _ := strings.Cut(relDir, "/")
			trackCleanup(filepath.Join(s.dir, topSeg))
			dst = filepath.Join(s.dir, filepath.FromSlash(relDir))
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
		}
		baseName := filepath.Base(fe.path)
		if strings.HasSuffix(baseName, "_test.go") {
			baseName = strings.TrimSuffix(baseName, "_test.go") + "_nontest.go"
		}
		filePath := filepath.Join(dst, baseName)
		if fe.pkg == "main" && baseName != "go.mod" && baseName != "zz_sigo_qemu_platform.go" {
			trackCleanup(filePath)
		}
		if err := os.WriteFile(filePath, src, 0o644); err != nil {
			return err
		}
	}

	return nil
}

var buildErrRe = regexp.MustCompile(`(?i)(error|undefined|panic)`)

// crashRe matches the line that says why sigoc crashed: a Go runtime crash,
// or a C or C++ abort in the compiler libraries, after which Go prints
// "SIGABRT: abort" and every goroutine's stack.
var crashRe = regexp.MustCompile(`^(SIG[A-Z]+: |fatal error: |panic: |LLVM ERROR: |terminate called |.*Assertion .* failed|.*(double free|corrupted|invalid pointer|unaligned tcache))`)

// buildError extracts the most informative line of sigoc's output.
func buildError(out []byte, err error) string {
	lines := strings.Split(string(out), "\n")
	var picked string
	if bytes.Contains(out, []byte("out of memory")) {
		picked = fmt.Sprintf("out of memory (build limit %d GiB)", qemuBuildMemLimit>>30)
	}
	// The first crash line comes before the goroutine dump that would
	// otherwise fill the excerpt: an abort's own message comes before the
	// SIGABRT line.
	for _, l := range lines {
		if picked != "" {
			break
		}
		if l = strings.TrimSpace(l); crashRe.MatchString(l) {
			picked = l
		}
	}
	for _, l := range lines {
		if picked != "" {
			break
		}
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
	return picked + "\n--- sigoc output ---\n" + headTail(string(out))
}

// headTail shortens a long sigoc output to its start, where a crash says
// why, and its end.
func headTail(s string) string {
	const half = 4096
	if len(s) <= 2*half {
		return s
	}
	return s[:half] + "\n...\n" + s[len(s)-half:]
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		return s[i+1:]
	}
	return s
}

// espFlashSize is the flash chip size of an espFlash machine's image.
const espFlashSize = 4 << 20

// writeESPFlash converts elf into a whole flash image for chip.
func writeESPFlash(elf, chip, out string) error {
	var opts elfimg.ESPImageOptions
	switch chip {
	case "esp32":
		opts = elfimg.ESP32ImageOptions
	case "esp32s3":
		opts = elfimg.ESP32S3ImageOptions
	default:
		return fmt.Errorf("no flash image settings for %q", chip)
	}
	img, err := elfimg.ESPFlashImage(elf, chip, opts, espFlashSize)
	if err != nil {
		return err
	}
	return os.WriteFile(out, img, 0o644)
}

func tail(s string) string {
	const max = 4096
	if len(s) > max {
		return "..." + s[len(s)-max:]
	}
	return s
}

func (q *QEMURunner) stackSize() int {
	if q.target.stackSize != 0 {
		return q.target.stackSize
	}
	return qemuStackSize
}

func (q *QEMURunner) mainStackSize() int {
	if q.target.mainStackSize != 0 {
		return q.target.mainStackSize
	}
	return qemuMainStackSize
}
