package ssa

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

var enabledTests string

func TestSSA(t *testing.T) {
	var tests []string
	if len(enabledTests) > 0 {
		tests = strings.Split(enabledTests, ",")
		fmt.Printf("Enabled tests: [%+v]\n", enabledTests)
		println("Number of tests: ", len(tests))
	}

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("Failed to initialize staged SiGo stdlib: %v", err)
	}

	sourceFiles, _ := filepath.Glob("./_testdata/*.go")
	for _, sourceFile := range sourceFiles {
		disabled := false
		t.Run(sourceFile, func(t *testing.T) {
			if strings.Contains(sourceFile, "_disabled") {
				disabled = true
			}

			if len(tests) > 0 {
				filename := filepath.Base(sourceFile)
				disabled = !slices.Contains(tests, filename)
			}

			if disabled {
				t.Skip("disabled")
			}

			// Initialize MLIR.
			mlirCtx := mlir.NewContext()
			goir.DialectHandle().RegisterDialect(mlirCtx)
			mlirCtx.LoadAllAvailableDialects()
			defer mlirCtx.Destroy()

			parsedFile, module := buildTestdataModule(t, env, mlirCtx, sourceFile)

			// Dump the module to a string.
			inputText := module.Operation().String()

			// Verify the module.
			if !module.Operation().Verify() {
				t.Errorf("Module verification failed:\n\n%s\n\n----------------------\n\n", inputText)
			}

			// Get the command from the comment on the first line.
			if len(parsedFile.Comments) == 0 {
				t.Fatal("Missing command")
			}
			command := parsedFile.Comments[0].Text()

			if !strings.Contains(command, "RUN:") {
				t.Fatal("Missing command")
			}

			// Trim the command.
			command = strings.TrimSpace(strings.ReplaceAll(command, "RUN:", ""))

			// Substitute in the source file for %s.
			command = strings.ReplaceAll(command, "%s", sourceFile)

			// Run the command with the IR.
			err = runCommand(command, inputText)
			if err != nil {
				t.Errorf("Failed to run command from source file: %v\n\n%s\n\n----------------------\n\n", err, inputText)
			}
		})
	}
}

// buildTestdataModule compiles the _testdata program sourceFile, with the
// fixture packages it imports from _testdata/src, into a GoIR module in
// mlirCtx.
func buildTestdataModule(t *testing.T, env *stdlibEnv, mlirCtx mlir.Context, sourceFile string) (*ast.File, mlir.Module) {
	t.Helper()

	// Parse the source file into the shared FileSet.
	parsedFile, err := parser.ParseFile(env.fset, sourceFile, nil, parser.ParseComments)
	if err != nil {
		t.Fatalf("Failed to parse the source file: %v", err)
	}

	// Resolve any test-local fixture packages (e.g. somepkg) from
	// _testdata/src/<name>; all real SiGo stdlib packages (runtime,
	// volatile, fmt, ...) are resolved automatically from env without
	// stubbing.
	localPkgs := map[string]*Package{}
	for _, importSpec := range parsedFile.Imports {
		pkgPath := strings.Trim(importSpec.Path.Value, "\"")
		if env.HasPackage(pkgPath) {
			continue
		}
		pkgName := pkgPath
		if last := strings.LastIndex(pkgPath, "/"); last >= 0 {
			pkgName = pkgPath[last+1:]
		}
		pkgDir := filepath.Join("./_testdata/src", pkgName)
		localPkg, err := env.loadLocalDir(pkgPath, pkgDir, localPkgs)
		if err != nil {
			t.Fatalf("Failed to load local fixture package %s: %v", pkgPath, err)
		}
		localPkgs[pkgPath] = localPkg
	}

	srcPkg, err := env.checkPackageFiles("main", []*ast.File{parsedFile}, localPkgs, nil)
	if err != nil {
		t.Fatal(err)
	}

	program, err := env.buildProgram(srcPkg)
	if err != nil {
		t.Fatal(err)
	}

	forceEmit := map[string]bool{"main": true}
	for path := range localPkgs {
		forceEmit[path] = true
	}

	builder := NewBuilder(Config{
		NumWorkers:          1,
		Fset:                env.fset,
		Ctx:                 mlirCtx,
		Sizes:               env.sizes,
		Module:              env.NewMLIRModule(mlirCtx),
		Program:             program,
		ForceEmitPackages:   forceEmit,
		SkipRuntimeAutoEmit: true,
	})

	// Build SSA for parsed file.
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages failed: %v", err)
	}
	return parsedFile, builder.config.Module
}

// Function to run a single command with input
func runCommand(command string, input string) error {
	var cmd *exec.Cmd

	if runtime.GOOS == "windows" {
		cmd = exec.Command("cmd", "/C", command)
	} else {
		cmd = exec.Command("/bin/sh", "-c", command)
	}

	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	// Create a buffer and assign it to cmd.Stdin
	var buf bytes.Buffer
	buf.WriteString(input)
	cmd.Stdin = &buf

	return cmd.Run()
}

func TestMain(m *testing.M) {
	flag.StringVar(&enabledTests, "tests", "", "Run only the specified tests.")
	flag.Parse()
	code := m.Run()
	cleanupStdlibEnv()
	os.Exit(code)
}
