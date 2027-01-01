package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"go/build/constraint"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/spf13/cobra"
	"golang.org/x/mod/modfile"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/printer"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

const (
	defaultTestQEMUCPU = "mps2an500"
	defaultTestQEMUPkg = "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

type testFlagValues struct {
	buildFlagValues

	verboseTest    bool
	shortTest      bool
	compileOnly    bool
	runPattern     string
	timeout        time.Duration
	programmerName string
	probe          string
	device         string
	dryRun         bool
	jsonEvents     bool
}

var (
	testOpts testFlagValues

	testCmd = &cobra.Command{
		Use:   "test [flags] [target.yaml] [packages...]",
		Short: "Compile and run Go unit tests on QEMU or target hardware",
		Long: `Compile *_test.go unit tests using SiGo's embedded testing package and execute
them headlessly in QEMU (mps2-an500 Cortex-M7 with semihosting by default) or on
target hardware via a debug probe.`,
		Run: func(cmd *cobra.Command, args []string) {
			var ev *eventStream
			if testOpts.jsonEvents {
				ev = newEventStream("test")
			}
			err := runTestCommand(cmd, args, ev)
			if ev != nil {
				ev.finish("", err)
			} else if err != nil {
				fmt.Fprintf(os.Stderr, "%v\n", err)
			}
			if err != nil {
				os.Exit(1)
			}
		},
	}
)

func init() {
	// Bind build flags except -v (which on 'sigoc test' means verbose test output like 'go test -v')
	// and -c (which we keep as --config; --compile-only compiles the test binary without running).
	opts := &testOpts.buildFlagValues
	testCmd.Flags().StringVarP(&opts.output, "output", "o", "", "output test binary path")
	testCmd.Flags().StringVar(&opts.cpu, "cpu", "", "target cpu (defaults to mps2an500 in QEMU)")
	testCmd.Flags().StringVar(&opts.float, "float", "hardfp", "floating-point mode (softfp, hardfp)")
	testCmd.Flags().BoolVarP(&opts.debug, "debug", "g", false, "generate debug information")
	testCmd.Flags().BoolVar(&opts.dumpIR, "dump-ir", false, "dump the IR")
	testCmd.Flags().StringVarP(&opts.tags, "tags", "t", "", "build tags")
	testCmd.Flags().StringVar(&opts.gc, "gc", "default", "garbage collector mode (default, none)")
	testCmd.Flags().StringVar(&opts.safety, "safety", "off", "borrow-checker safety mode (off, check, strict)")
	testCmd.Flags().IntVarP(&opts.jobs, "jobs", "j", runtime.NumCPU(), "number of concurrent builds")
	testCmd.Flags().StringVarP(&opts.optimize, "opt", "O", "0", "optimization level")
	testCmd.Flags().IntVarP(&opts.stackSize, "stack-size", "s", 16384, "stack size of each goroutine")
	testCmd.Flags().IntVar(&opts.coroStackSize, "coro-stack-size", 2048, "default stack size of each coroutine")
	testCmd.Flags().BoolVar(&opts.keepWorkDir, "work", false, "do not delete the work directory upon completion")
	testCmd.Flags().BoolVar(&opts.debugLowering, "debug-lowering", false, "output the IR before and after each lowering pass")
	testCmd.Flags().BoolVar(&opts.verifyIR, "verify-ir", false, "run MLIR IR verification after every lowering pass")
	testCmd.Flags().BoolVar(&opts.incremental, "incremental", false, "enable partitioned LLVM object caching for faster iterative rebuilds")
	testCmd.Flags().BoolVar(&opts.noCache, "no-cache", false, "disable persistent GOROOT, GoIR bytecode, and object caches")
	testCmd.Flags().BoolVar(&opts.printSize, "size", false, "print Flash and RAM memory usage summary")
	testCmd.Flags().StringVar(&opts.configPath, "config", "", "path to target YAML configuration file")
	testCmd.Flags().StringVar(&opts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")

	testCmd.Flags().BoolVarP(&testOpts.verboseTest, "verbose", "v", false, "print verbose test execution logs (=== RUN / --- PASS)")
	testCmd.Flags().BoolVar(&testOpts.shortTest, "short", false, "tell long-running tests to shorten their run time")
	testCmd.Flags().BoolVar(&testOpts.compileOnly, "compile-only", false, "compile the test binary without running it")
	testCmd.Flags().StringVar(&testOpts.runPattern, "run", "", "run only tests and subtests matching pattern")
	testCmd.Flags().DurationVar(&testOpts.timeout, "timeout", 2*time.Minute, "per-package test execution timeout")
	testCmd.Flags().StringVarP(&testOpts.programmerName, "programmer", "p", "auto", "runner/programmer backend (auto, qemu, jlink, probe-rs, openocd, ...)")
	testCmd.Flags().StringVar(&testOpts.probe, "probe", "", "probe selector")
	testCmd.Flags().StringVar(&testOpts.device, "device", "", "override target device/machine")
	testCmd.Flags().BoolVar(&testOpts.dryRun, "dry-run", false, "print planned runner command without executing")
	testCmd.Flags().BoolVar(&testOpts.jsonEvents, "json", false, "report build progress, diagnostics and test results as JSON lines on stdout (implies -v)")
}

type discoveredTestPkg struct {
	absDir        string
	pkgName       string
	nonTestFiles  []string
	internalFiles []string
	externalFiles []string
	internalTests []string
	externalTests []string
	internalMain  bool
	externalMain  bool
}

func isGoTestFuncName(name string) bool {
	if !strings.HasPrefix(name, "Test") {
		return false
	}
	if len(name) == 4 {
		return true
	}
	r, _ := utf8.DecodeRuneInString(name[4:])
	return !unicode.IsLower(r)
}

func exprIsPtrToSelector(expr ast.Expr, pkgIdent, typeName string) bool {
	star, ok := expr.(*ast.StarExpr)
	if !ok {
		return false
	}
	sel, ok := star.X.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	id, ok := sel.X.(*ast.Ident)
	return ok && id.Name == pkgIdent && sel.Sel.Name == typeName
}

func fileMatchesBuildTags(src []byte, activeTags map[string]bool) bool {
	for _, line := range strings.Split(string(src), "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "package ") {
			break
		}
		if strings.HasPrefix(trimmed, "//go:build ") || strings.HasPrefix(trimmed, "// +build ") {
			if expr, err := constraint.Parse(trimmed); err == nil {
				if !expr.Eval(func(tag string) bool { return activeTags[strings.ToLower(tag)] }) {
					return false
				}
			}
		}
	}
	return true
}

func scanPackageTests(dir string, activeTags map[string]bool) (*discoveredTestPkg, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}

	res := &discoveredTestPkg{absDir: dir}
	fset := token.NewFileSet()

	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		fullPath := filepath.Join(dir, e.Name())
		src, rErr := os.ReadFile(fullPath)
		if rErr != nil {
			return nil, rErr
		}
		if !fileMatchesBuildTags(src, activeTags) {
			continue
		}
		f, pErr := parser.ParseFile(fset, fullPath, src, parser.ParseComments)
		if pErr != nil {
			return nil, pErr
		}
		isTestFile := strings.HasSuffix(e.Name(), "_test.go")
		pkgName := f.Name.Name

		if !isTestFile {
			if res.pkgName == "" {
				res.pkgName = pkgName
			}
			res.nonTestFiles = append(res.nonTestFiles, fullPath)
			continue
		}

		isExt := strings.HasSuffix(pkgName, "_test")
		if !isExt && res.pkgName == "" {
			res.pkgName = pkgName
		}

		// Determine local alias for "testing" import (default "testing").
		testingAlias := ""
		for _, imp := range f.Imports {
			pathVal, _ := strconv.Unquote(imp.Path.Value)
			if pathVal == "testing" {
				if imp.Name != nil {
					testingAlias = imp.Name.Name
				} else {
					testingAlias = "testing"
				}
			}
		}

		if isExt {
			res.externalFiles = append(res.externalFiles, fullPath)
		} else {
			res.internalFiles = append(res.internalFiles, fullPath)
		}

		if testingAlias == "" || testingAlias == "_" {
			continue
		}

		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Recv != nil || fn.Type.Params == nil {
				continue
			}
			if fn.Type.Results != nil && len(fn.Type.Results.List) > 0 {
				continue
			}
			var paramTypes []ast.Expr
			for _, field := range fn.Type.Params.List {
				count := len(field.Names)
				if count == 0 {
					count = 1
				}
				for i := 0; i < count; i++ {
					paramTypes = append(paramTypes, field.Type)
				}
			}
			if len(paramTypes) != 1 {
				continue
			}

			name := fn.Name.Name
			if name == "TestMain" && exprIsPtrToSelector(paramTypes[0], testingAlias, "M") {
				if isExt {
					res.externalMain = true
				} else {
					res.internalMain = true
				}
				continue
			}
			if isGoTestFuncName(name) && exprIsPtrToSelector(paramTypes[0], testingAlias, "T") {
				if isExt {
					res.externalTests = append(res.externalTests, name)
				} else {
					res.internalTests = append(res.internalTests, name)
				}
			}
		}
	}

	if res.pkgName == "" && len(res.externalFiles) > 0 {
		// Package has only external *_test.go files (e.g. testing a stdlib package like cmp_test).
		f, _ := parser.ParseFile(fset, res.externalFiles[0], nil, parser.PackageClauseOnly)
		if f != nil {
			res.pkgName = strings.TrimSuffix(f.Name.Name, "_test")
		}
	}

	return res, nil
}

func expandTestPackageDirs(args []string) ([]string, error) {
	if len(args) == 0 {
		cwd, err := os.Getwd()
		if err != nil {
			return nil, err
		}
		return []string{cwd}, nil
	}

	var dirs []string
	seen := map[string]bool{}
	add := func(d string) {
		abs, err := filepath.Abs(d)
		if err != nil {
			abs = filepath.Clean(d)
		}
		if !seen[abs] {
			seen[abs] = true
			dirs = append(dirs, abs)
		}
	}

	for _, arg := range args {
		slash := filepath.ToSlash(arg)
		if strings.HasSuffix(slash, "/...") || slash == "..." {
			base := strings.TrimSuffix(slash, "/...")
			if base == "" || base == "..." {
				base = "."
			}
			_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				if d.IsDir() {
					name := d.Name()
					if (strings.HasPrefix(name, ".") && path != base) || name == "vendor" || name == "testdata" || name == "thirdparty" || name == "build" || name == "sysroots" {
						return fs.SkipDir
					}
					matches, _ := filepath.Glob(filepath.Join(path, "*_test.go"))
					if len(matches) > 0 {
						add(path)
					}
				}
				return nil
			})
		} else {
			info, err := os.Stat(arg)
			if err != nil {
				return nil, err
			}
			if info.IsDir() {
				add(arg)
			} else {
				add(filepath.Dir(arg))
			}
		}
	}
	sort.Strings(dirs)
	return dirs, nil
}

func rewritePackageOrMainFile(srcPath, dstPath, newPkgName string, renameMain bool) error {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, srcPath, nil, parser.ParseComments)
	if err != nil {
		return err
	}
	if newPkgName != "" {
		f.Name.Name = newPkgName
	}
	if renameMain {
		for _, decl := range f.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv == nil && fn.Name.Name == "main" {
				fn.Name.Name = "_sigo_test_orig_main"
			}
		}
	}
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, fset, f); err != nil {
		return err
	}
	return os.WriteFile(dstPath, buf.Bytes(), 0o644)
}

func canonicalDir(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if resolved, rErr := filepath.EvalSymlinks(abs); rErr == nil {
		return filepath.Clean(resolved)
	}
	return filepath.Clean(abs)
}

func readModPathFromFile(goModPath string) string {
	b, err := os.ReadFile(goModPath)
	if err != nil {
		return ""
	}
	return modfile.ModulePath(b)
}

func stageTestGoWork(workDir, stageRoot, origModRoot, modName, srcWorkPath, fallbackChipDir string) (string, error) {
	rawWork, err := os.ReadFile(srcWorkPath)
	if err != nil {
		return "", err
	}
	wf, err := modfile.ParseWork(srcWorkPath, rawWork, nil)
	if err != nil {
		return "", fmt.Errorf("parsing %s: %w", srcWorkPath, err)
	}

	srcWorkDir := filepath.Dir(srcWorkPath)
	origModCanon := ""
	if origModRoot != "" {
		origModCanon = canonicalDir(origModRoot)
	}

	type resolvedUse struct {
		path    string
		modPath string
	}
	var uses []resolvedUse
	mappedStageRoot := false
	workHasChip := false

	for _, u := range wf.Use {
		if u.Path == "" {
			continue
		}
		absUse := u.Path
		if !filepath.IsAbs(absUse) {
			absUse = filepath.Join(srcWorkDir, absUse)
		}
		absUse = filepath.Clean(absUse)

		modPath := u.ModulePath
		if modPath == "" {
			modPath = readModPathFromFile(filepath.Join(absUse, "go.mod"))
		}
		if modPath == "pkg.si-go.dev/chip" {
			workHasChip = true
		}

		if origModCanon != "" && canonicalDir(absUse) == origModCanon {
			uses = append(uses, resolvedUse{path: stageRoot, modPath: modName})
			mappedStageRoot = true
		} else {
			uses = append(uses, resolvedUse{path: absUse, modPath: modPath})
		}
	}

	for _, r := range wf.Replace {
		if r.Old.Path == "pkg.si-go.dev/chip" {
			workHasChip = true
		}
	}

	for _, u := range append([]*modfile.Use(nil), wf.Use...) {
		_ = wf.DropUse(u.Path)
	}
	for _, u := range uses {
		wf.AddNewUse(u.path, u.modPath)
	}
	if !mappedStageRoot {
		wf.AddNewUse(stageRoot, modName)
	}
	if fallbackChipDir != "" && !workHasChip {
		wf.AddNewUse(filepath.Clean(fallbackChipDir), "pkg.si-go.dev/chip")
	}

	for _, r := range append([]*modfile.Replace(nil), wf.Replace...) {
		if r.New.Version != "" || r.New.Path == "" {
			continue
		}
		absRep := r.New.Path
		if !filepath.IsAbs(absRep) {
			absRep = filepath.Join(srcWorkDir, absRep)
		}
		absRep = filepath.Clean(absRep)
		if origModCanon != "" && canonicalDir(absRep) == origModCanon {
			absRep = stageRoot
		}
		if err := wf.AddReplace(r.Old.Path, r.Old.Version, absRep, ""); err != nil {
			return "", err
		}
	}

	wf.Cleanup()
	dstWork := filepath.Join(workDir, "go.work")
	if err := os.WriteFile(dstWork, modfile.Format(wf.Syntax), 0o644); err != nil {
		return "", err
	}

	// Synthesize go.work.sum from any existing go.work.sum plus the go.sum files
	// of workspace modules so `go list` succeeds even before `go work sync`.
	var sumBuf bytes.Buffer
	seenSum := map[string]struct{}{}
	appendSums := func(sumPath string) {
		b, sErr := os.ReadFile(sumPath)
		if sErr != nil {
			return
		}
		for _, line := range strings.Split(string(b), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			if _, dup := seenSum[line]; !dup {
				seenSum[line] = struct{}{}
				sumBuf.WriteString(line)
				sumBuf.WriteByte('\n')
			}
		}
	}
	appendSums(filepath.Join(srcWorkDir, "go.work.sum"))
	if origModRoot != "" {
		appendSums(filepath.Join(origModRoot, "go.sum"))
	}
	for _, u := range uses {
		if u.path != stageRoot {
			appendSums(filepath.Join(u.path, "go.sum"))
		}
	}
	if sumBuf.Len() > 0 {
		_ = os.WriteFile(filepath.Join(workDir, "go.work.sum"), sumBuf.Bytes(), 0o644)
	}
	return dstWork, nil
}

func stageTestModule(stageRoot, origModRoot string, pkg *discoveredTestPkg, platformPkg string, env builder.Env) (string, string, string, error) {
	var modName string
	var goModContent string

	if origModRoot != "" {
		rawMod, err := os.ReadFile(filepath.Join(origModRoot, "go.mod"))
		if err != nil {
			return "", "", "", err
		}
		goModContent = string(rawMod)
		modName = modfile.ModulePath(rawMod)
	} else {
		modName = "sigotestmod"
		goModContent = "module sigotestmod\n\ngo 1.24\n"
	}

	searchStart := origModRoot
	if searchStart == "" {
		searchStart = pkg.absDir
	}
	srcWorkPath := builder.FindGoWorkFile(searchStart, env)

	// Ensure target platform package is resolvable when auto-imported by the test runner.
	var fallbackChipDir string
	if strings.HasPrefix(platformPkg, "pkg.si-go.dev/chip/") && !strings.Contains(goModContent, "pkg.si-go.dev/chip") {
		chipDir := os.Getenv("SIGO_CHIP_DIR")
		if chipDir == "" {
			sigoRoot := env.Value("SIGOROOT")
			cand := filepath.Join(filepath.Dir(sigoRoot), "chip")
			if info, sErr := os.Stat(cand); sErr == nil && info.IsDir() {
				chipDir = cand
			}
		}
		fallbackChipDir = chipDir
		goModContent += "\nrequire pkg.si-go.dev/chip v0.0.0\n"
		if srcWorkPath == "" && chipDir != "" {
			goModContent += fmt.Sprintf("\nreplace pkg.si-go.dev/chip => %s\n", chipDir)
		}
	}

	if err := os.WriteFile(filepath.Join(stageRoot, "go.mod"), []byte(goModContent), 0o644); err != nil {
		return "", "", "", err
	}
	if origModRoot != "" {
		if sumBytes, sErr := os.ReadFile(filepath.Join(origModRoot, "go.sum")); sErr == nil {
			_ = os.WriteFile(filepath.Join(stageRoot, "go.sum"), sumBytes, 0o644)
		}
	}

	var stagedWorkPath string
	if srcWorkPath != "" {
		var wErr error
		stagedWorkPath, wErr = stageTestGoWork(filepath.Dir(stageRoot), stageRoot, origModRoot, modName, srcWorkPath, fallbackChipDir)
		if wErr != nil {
			return "", "", "", wErr
		}
	}

	relPkg := "."
	if origModRoot != "" {
		if r, err := filepath.Rel(origModRoot, pkg.absDir); err == nil {
			relPkg = r
		}
	}
	stagePkgDir := filepath.Join(stageRoot, relPkg)
	if err := os.MkdirAll(stagePkgDir, 0o755); err != nil {
		return "", "", "", err
	}

	isModMetaFile := func(name string) bool {
		return name == "go.mod" || name == "go.sum" || name == "go.work" || name == "go.work.sum"
	}

	// Mirror sibling directories/files in origModRoot via symlinks (except go.mod/go.sum/go.work and pkg.absDir's .go files).
	symlinkNonGoEntries := func(srcDir, dstDir string) {
		entries, _ := os.ReadDir(srcDir)
		for _, sub := range entries {
			name := sub.Name()
			if isModMetaFile(name) || strings.HasPrefix(name, ".") {
				continue
			}
			if !sub.IsDir() && strings.HasSuffix(name, ".go") {
				continue
			}
			_ = os.Symlink(filepath.Join(srcDir, name), filepath.Join(dstDir, name))
		}
	}

	if origModRoot != "" {
		if origModRoot == pkg.absDir {
			symlinkNonGoEntries(pkg.absDir, stagePkgDir)
		} else {
			_ = filepath.WalkDir(origModRoot, func(path string, d fs.DirEntry, walkErr error) error {
				if walkErr != nil || path == origModRoot {
					return nil
				}
				rel, rErr := filepath.Rel(origModRoot, path)
				if rErr != nil {
					return nil
				}
				if isModMetaFile(rel) || strings.HasPrefix(d.Name(), ".") {
					if d.IsDir() {
						return fs.SkipDir
					}
					return nil
				}
				if relPkg != "." && strings.HasPrefix(relPkg, rel+string(filepath.Separator)) {
					_ = os.MkdirAll(filepath.Join(stageRoot, rel), 0o755)
					return nil
				}
				if path == pkg.absDir {
					symlinkNonGoEntries(pkg.absDir, stagePkgDir)
					return fs.SkipDir
				}
				targetLink := filepath.Join(stageRoot, rel)
				if _, statErr := os.Lstat(targetLink); statErr != nil {
					_ = os.Symlink(path, targetLink)
				}
				if d.IsDir() {
					return fs.SkipDir
				}
				return nil
			})
		}
	}

	isMainPkg := pkg.pkgName == "main"
	for _, nf := range pkg.nonTestFiles {
		dst := filepath.Join(stagePkgDir, filepath.Base(nf))
		if isMainPkg {
			if err := rewritePackageOrMainFile(nf, dst, "", true); err != nil {
				return "", "", "", err
			}
		} else {
			if err := os.Symlink(nf, dst); err != nil {
				return "", "", "", err
			}
		}
	}

	for _, inf := range pkg.internalFiles {
		stem := strings.TrimSuffix(filepath.Base(inf), "_test.go")
		dst := filepath.Join(stagePkgDir, stem+"_sigotest_in.go")
		if err := rewritePackageOrMainFile(inf, dst, "", isMainPkg); err != nil {
			return "", "", "", err
		}
	}

	var extImportPath string
	if len(pkg.externalFiles) > 0 {
		extDir := filepath.Join(stageRoot, "__sigo_exttest")
		if err := os.MkdirAll(extDir, 0o755); err != nil {
			return "", "", "", err
		}
		for _, exf := range pkg.externalFiles {
			stem := strings.TrimSuffix(filepath.Base(exf), "_test.go")
			dst := filepath.Join(extDir, stem+"_sigotest_ext.go")
			if err := rewritePackageOrMainFile(exf, dst, "sigoexttest", false); err != nil {
				return "", "", "", err
			}
		}
		extImportPath = modName + "/__sigo_exttest"
	}

	// Build runner main package.
	var runnerDir string
	var runnerRel string
	if isMainPkg && len(pkg.nonTestFiles)+len(pkg.internalFiles) > 0 {
		// Put runner directly inside the main package so internal tests in package main are directly accessible!
		runnerDir = stagePkgDir
		if relPkg == "." {
			runnerRel = "."
		} else {
			runnerRel = "./" + filepath.ToSlash(relPkg)
		}
	} else {
		runnerDir = filepath.Join(stageRoot, "__sigo_testrunner")
		if err := os.MkdirAll(runnerDir, 0o755); err != nil {
			return "", "", "", err
		}
		runnerRel = "./__sigo_testrunner"
	}

	var intImportPath string
	if !isMainPkg && (len(pkg.internalTests) > 0 || pkg.internalMain || len(pkg.nonTestFiles) > 0 || len(pkg.internalFiles) > 0) {
		if len(pkg.internalTests) > 0 || pkg.internalMain {
			if relPkg == "." {
				intImportPath = modName
			} else {
				intImportPath = modName + "/" + filepath.ToSlash(relPkg)
			}
		}
	}

	var sb strings.Builder
	sb.WriteString("package main\n\nimport (\n")
	sb.WriteString("\t\"os\"\n")
	sb.WriteString("\t__sigo_rt \"runtime\"\n")
	sb.WriteString("\t\"testing\"\n")
	if platformPkg != "" {
		fmt.Fprintf(&sb, "\t_ %q\n", platformPkg)
	}
	if intImportPath != "" {
		fmt.Fprintf(&sb, "\t__intpkg %q\n", intImportPath)
	}
	if extImportPath != "" {
		fmt.Fprintf(&sb, "\t__extpkg %q\n", extImportPath)
	}
	sb.WriteString(")\n\n")
	sb.WriteString("func init() {\n\t__sigo_rt.MainStackSize = 65536\n}\n\n")
	sb.WriteString("func main() {\n")
	sb.WriteString("\ttests := []testing.InternalTest{\n")
	for _, name := range pkg.internalTests {
		if isMainPkg {
			fmt.Fprintf(&sb, "\t\t{Name: %q, F: %s},\n", name, name)
		} else {
			fmt.Fprintf(&sb, "\t\t{Name: %q, F: __intpkg.%s},\n", name, name)
		}
	}
	for _, name := range pkg.externalTests {
		fmt.Fprintf(&sb, "\t\t{Name: %q, F: __extpkg.%s},\n", name, name)
	}
	sb.WriteString("\t}\n")

	testMainExpr := "nil"
	if pkg.internalMain {
		if isMainPkg {
			testMainExpr = "TestMain"
		} else {
			testMainExpr = "__intpkg.TestMain"
		}
	} else if pkg.externalMain {
		testMainExpr = "__extpkg.TestMain"
	}

	fmt.Fprintf(&sb, "\tos.Exit(testing.RunMain(tests, %t, %t, %q, %s))\n",
		testOpts.verboseTest || testOpts.jsonEvents, testOpts.shortTest, testOpts.runPattern, testMainExpr)
	sb.WriteString("}\n")

	if err := os.WriteFile(filepath.Join(runnerDir, "zz_sigo_testrunner.go"), []byte(sb.String()), 0o644); err != nil {
		return "", "", "", err
	}

	return stageRoot, runnerRel, stagedWorkPath, nil
}

func runTestCommand(cmd *cobra.Command, args []string, ev *eventStream) error {
	env, err := builder.Environment()
	if err != nil {
		return fmt.Errorf("toolchain error: %w", err)
	}

	yamlPath, remainingArgs, err := extractYAMLArg(&testOpts.buildFlagValues, args)
	if err != nil {
		return err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, remainingArgs)
	if err != nil {
		return err
	}

	cpu := testOpts.cpu
	if !cmd.Flags().Changed("cpu") && cfg != nil && cfg.CPU != "" {
		cpu = cfg.CPU
	}
	if cpu == "" {
		cpu = defaultTestQEMUCPU
	}
	cpu = strings.ToLower(cpu)

	floatMode := testOpts.float
	if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
		floatMode = cfg.Float
	}

	var matchedTarget *builder.TargetSummary
	if summaries, dErr := builder.DiscoverTargets("", env, cpu); dErr == nil {
		for i := range summaries {
			if strings.EqualFold(summaries[i].CPU, cpu) {
				matchedTarget = &summaries[i]
				break
			}
		}
	}
	if !cmd.Flags().Changed("float") && (cfg == nil || cfg.Float == "") && matchedTarget != nil && matchedTarget.FPU == "none" {
		floatMode = "softfp"
	}

	platformPkg := ""
	if strings.EqualFold(cpu, defaultTestQEMUCPU) {
		platformPkg = defaultTestQEMUPkg
	}
	if matchedTarget != nil && matchedTarget.Package != "" && (strings.EqualFold(cpu, defaultTestQEMUCPU) || cmd.Flags().Changed("cpu")) {
		platformPkg = matchedTarget.Package
	}

	activeTags := map[string]bool{
		"baremetal":                       true,
		"cgo":                             true,
		cpu:                               true,
		strings.ReplaceAll(cpu, "-", "_"): true,
		"linux":                           true,
		"arm":                             true,
	}
	if matchedTarget != nil && matchedTarget.NumCores > 1 {
		activeTags["smp"] = true
	}
	var userTags []string
	if cmd.Flags().Changed("tags") {
		for _, t := range strings.Split(testOpts.tags, ",") {
			if tr := strings.ToLower(strings.TrimSpace(t)); tr != "" {
				activeTags[tr] = true
				userTags = append(userTags, tr)
			}
		}
	} else if cfg != nil {
		for _, t := range cfg.Tags {
			if tr := strings.ToLower(strings.TrimSpace(t)); tr != "" {
				activeTags[tr] = true
				userTags = append(userTags, tr)
			}
		}
	}

	gcMode := ""
	if cmd.Flags().Changed("gc") {
		gcMode = testOpts.gc
	} else if cfg != nil && cfg.GC != "" {
		gcMode = cfg.GC
	}

	switch strings.ToLower(strings.TrimSpace(gcMode)) {
	case "", "default":
	case "none":
		if !activeTags["nogc"] {
			activeTags["nogc"] = true
			userTags = append(userTags, "nogc")
		}
	default:
		return fmt.Errorf("invalid --gc mode %q (expected \"default\" or \"none\")", gcMode)
	}

	safetyMode := ""
	if cmd.Flags().Changed("safety") {
		safetyMode = testOpts.safety
	} else if cfg != nil && cfg.Safety != "" {
		safetyMode = cfg.Safety
	}
	safetyMode = strings.ToLower(strings.TrimSpace(safetyMode))
	switch safetyMode {
	case "", "off":
		safetyMode = "off"
	case "check", "strict":
	default:
		return fmt.Errorf("invalid --safety mode %q (expected \"off\", \"check\", or \"strict\")", safetyMode)
	}

	pkgDirs, err := expandTestPackageDirs(remainingArgs)
	if err != nil {
		return err
	}
	if len(pkgDirs) == 0 {
		fmt.Println("testing: warning: no packages with *_test.go files matched")
		return nil
	}

	anyFailed := false
	for _, pkgDir := range pkgDirs {
		modRoot, _ := findModuleRoot(pkgDir)
		label := pkgDir
		if modRoot != "" {
			modName := ""
			if b, rErr := os.ReadFile(filepath.Join(modRoot, "go.mod")); rErr == nil {
				for _, l := range strings.Split(string(b), "\n") {
					if strings.HasPrefix(strings.TrimSpace(l), "module ") {
						modName = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(l), "module "))
						break
					}
				}
			}
			if rel, rErr := filepath.Rel(modRoot, pkgDir); rErr == nil {
				if rel == "." {
					label = modName
				} else if modName != "" {
					label = modName + "/" + filepath.ToSlash(rel)
				}
			}
		}

		discovered, sErr := scanPackageTests(pkgDir, activeTags)
		if sErr != nil {
			return fmt.Errorf("%s: %w", label, sErr)
		}
		totalTests := len(discovered.internalTests) + len(discovered.externalTests)
		if totalTests == 0 && !discovered.internalMain && !discovered.externalMain {
			if ev != nil {
				ev.testPackage(label, pkgDir, "skip", 0, "no test files")
			} else {
				fmt.Printf("?\t%s\t[no test files]\n", label)
			}
			continue
		}

		workDir, wErr := os.MkdirTemp("", "sigo-test-*")
		if wErr != nil {
			return wErr
		}
		if !testOpts.keepWorkDir {
			defer os.RemoveAll(workDir)
		} else {
			fmt.Printf("Test work directory: %s\n", workDir)
		}

		stageModDir := filepath.Join(workDir, "mod")
		if err := os.MkdirAll(stageModDir, 0o755); err != nil {
			return err
		}

		_, runnerRel, stagedWork, stErr := stageTestModule(stageModDir, modRoot, discovered, platformPkg, env)
		if stErr != nil {
			return fmt.Errorf("staging test module for %s: %w", label, stErr)
		}

		elfOut := filepath.Join(workDir, filepath.Base(pkgDir)+".test.elf")
		if testOpts.compileOnly {
			if testOpts.output != "" {
				elfOut = testOpts.output
			} else {
				elfOut = filepath.Base(pkgDir) + ".test.elf"
			}
		}

		// Clone environment per package because builder.Build mutates GOROOT on Environment.
		envCopy := make(builder.Env, len(env)+1)
		for k, v := range env {
			envCopy[k] = v
		}
		if stagedWork != "" {
			envCopy["GOWORK"] = stagedWork
		}

		buildOpts := builder.BuildOptions{
			Output:            elfOut,
			DumpIR:            testOpts.dumpIR,
			Environment:       envCopy,
			GenerateDebugInfo: testOpts.debug,
			BuildTags:         userTags,
			Cpu:               cpu,
			Float:             floatMode,
			NumJobs:           testOpts.jobs,
			Optimization:      testOpts.optimize,
			SafetyMode:        safetyMode,
			StackSize:         testOpts.stackSize,
			CoroStackSize:     testOpts.coroStackSize,
			KeepWorkDir:       testOpts.keepWorkDir,
			DebugLowering:     testOpts.debugLowering,
			VerifyIR:          testOpts.verifyIR,
			Incremental:       testOpts.incremental,
			NoCache:           testOpts.noCache,
			PrintSize:         testOpts.printSize,
			CModules:          cModulesFromConfig(cfg),
			Packages: map[string]string{
				stageModDir: runnerRel,
			},
		}

		if ev != nil {
			ev.testPackage(label, pkgDir, "start", 0, "")
		}
		var bErr error
		if ev != nil {
			bErr = ev.build(context.Background(), "", buildOpts)
		} else if tuiEnabled() && !buildOpts.DebugLowering {
			bErr = tui.RunPipeline(context.Background(), tui.PipelineConfig{
				Action:   "TEST",
				Target:   label,
				CPU:      buildOpts.Cpu,
				Float:    buildOpts.Float,
				Opt:      buildOpts.Optimization,
				ShowSize: buildOpts.PrintSize,
			}, func(tCtx context.Context, sink tui.PipelineSink) error {
				lw := attachSinkToBuildOptions(&buildOpts, sink, nil)
				defer lw.Flush()
				return builder.BuildPackages(tCtx, buildOpts)
			})
		} else {
			bErr = builder.BuildPackages(context.Background(), buildOpts)
		}
		if bErr != nil {
			if ev != nil {
				ev.testPackage(label, pkgDir, "fail", 0, "build failed")
			}
			return fmt.Errorf("FAIL\t%s [build failed]: %w", label, bErr)
		}

		if testOpts.compileOnly {
			fmt.Printf("Compiled test binary: %s\n", elfOut)
			continue
		}

		meta, _ := elfimg.ReadTargetMetadata(elfOut)
		progName := testOpts.programmerName
		if !cmd.Flags().Changed("programmer") && cfg != nil && cfg.Flash.Programmer != "" {
			progName = cfg.Flash.Programmer
		}

		runCtx, cancel := context.WithTimeout(context.Background(), testOpts.timeout)
		startRun := time.Now()
		req := &programmer.Request{
			Programmer:     progName,
			Probe:          testOpts.probe,
			DeviceOverride: testOpts.device,
			Image: programmer.Image{
				Path:   elfOut,
				Format: elfimg.FormatELF,
			},
			Target:  meta,
			Verify:  true,
			Reset:   true,
			DryRun:  testOpts.dryRun,
			WorkDir: workDir,
			Env:     env,
			Stdout:  os.Stdout,
			Stderr:  os.Stderr,
		}
		var parser *testOutputParser
		if ev != nil {
			parser = newTestOutputParser(ev, label)
			req.Stdout, req.Stderr = parser, parser
		}
		_, runErr := programHeld(runCtx, req)
		elapsed := time.Since(startRun).Seconds()
		cancel()

		if parser != nil {
			if runErr != nil {
				var exitErr *exec.ExitError
				if !errors.As(runErr, &exitErr) {
					_, _ = parser.Write([]byte("\n" + runErr.Error() + "\n"))
				}
			}
			parser.Close()
			action := "pass"
			if runErr != nil {
				action = "fail"
				anyFailed = true
			}
			ev.testPackage(label, pkgDir, action, time.Since(startRun), "")
			continue
		}

		if runErr != nil {
			var exitErr *exec.ExitError
			if !errors.As(runErr, &exitErr) {
				fmt.Fprintf(os.Stderr, "%v\n", runErr)
			}
			fmt.Printf("FAIL\t%s\t%.3fs\n", label, elapsed)
			anyFailed = true
		} else if !testOpts.dryRun {
			fmt.Printf("ok  \t%s\t%.3fs\n", label, elapsed)
		}
	}

	if anyFailed {
		return errors.New("FAIL")
	}
	return nil
}
