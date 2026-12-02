package main

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/mod/modfile"

	"pkg.si-go.dev/sigo/builder"
)

func TestStageTestModuleGoWork(t *testing.T) {
	root := t.TempDir()
	chipDir := filepath.Join(root, "chip")
	drvDir := filepath.Join(root, "drivers")
	pkgDir := filepath.Join(drvDir, "sub")

	if err := os.MkdirAll(chipDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(chipDir, "go.mod"), []byte("module pkg.si-go.dev/chip\n\ngo 1.22.0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(drvDir, "go.mod"), []byte("module pkg.si-go.dev/drivers\n\ngo 1.23.0\n\nrequire pkg.si-go.dev/chip v0.0.0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "sub.go"), []byte("package sub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "sub_test.go"), []byte("package sub\nimport \"testing\"\nfunc TestX(t *testing.T) {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Case 1: In-module go.work with relative paths and local replace.
	extraDir := filepath.Join(root, "extra")
	if err := os.MkdirAll(extraDir, 0o755); err != nil {
		t.Fatal(err)
	}
	inModWork := "go 1.24.0\n\nuse (\n\t.\n\t../chip\n)\n\nreplace example.com/extra => ../extra\n"
	if err := os.WriteFile(filepath.Join(drvDir, "go.work"), []byte(inModWork), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(drvDir, "go.work.sum"), []byte("dummy-sum\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	discovered, err := scanPackageTests(pkgDir, map[string]bool{"baremetal": true})
	if err != nil {
		t.Fatal(err)
	}

	work1 := t.TempDir()
	stageMod1 := filepath.Join(work1, "mod")
	if err := os.MkdirAll(stageMod1, 0o755); err != nil {
		t.Fatal(err)
	}

	_, _, stagedWork1, err := stageTestModule(stageMod1, drvDir, discovered, defaultTestQEMUCPU, builder.Env{})
	if err != nil {
		t.Fatalf("stageTestModule (in-module go.work): %v", err)
	}
	if stagedWork1 != filepath.Join(work1, "go.work") {
		t.Fatalf("stagedWork1 = %q, want %q", stagedWork1, filepath.Join(work1, "go.work"))
	}
	if _, err := os.Lstat(filepath.Join(stageMod1, "go.work")); !os.IsNotExist(err) {
		t.Fatal("expected stageMod1/go.work NOT to be symlinked from origModRoot")
	}
	if sumBytes, err := os.ReadFile(filepath.Join(work1, "go.work.sum")); err != nil || string(sumBytes) != "dummy-sum\n" {
		t.Fatalf("go.work.sum not staged: err=%v content=%q", err, string(sumBytes))
	}

	raw1, err := os.ReadFile(stagedWork1)
	if err != nil {
		t.Fatal(err)
	}
	wf1, err := modfile.ParseWork(stagedWork1, raw1, nil)
	if err != nil {
		t.Fatalf("ParseWork(stagedWork1): %v", err)
	}
	if len(wf1.Use) != 2 || wf1.Use[0].Path != stageMod1 || wf1.Use[1].Path != chipDir {
		t.Fatalf("unexpected staged uses: %+v %+v", wf1.Use[0], wf1.Use[1])
	}
	if len(wf1.Replace) != 1 || wf1.Replace[0].New.Path != extraDir {
		t.Fatalf("unexpected staged replace: %+v", wf1.Replace)
	}

	// Case 2: GOWORK=off suppresses workspace staging.
	workOff := t.TempDir()
	stageModOff := filepath.Join(workOff, "mod")
	if err := os.MkdirAll(stageModOff, 0o755); err != nil {
		t.Fatal(err)
	}
	_, _, stagedOff, err := stageTestModule(stageModOff, drvDir, discovered, defaultTestQEMUCPU, builder.Env{"GOWORK": "off"})
	if err != nil {
		t.Fatalf("stageTestModule (GOWORK=off): %v", err)
	}
	if stagedOff != "" {
		t.Fatalf("expected empty stagedWork with GOWORK=off, got %q", stagedOff)
	}

	// Case 3: Parent-directory go.work without go.work.sum synthesizes go.work.sum from module go.sum.
	_ = os.Remove(filepath.Join(drvDir, "go.work"))
	_ = os.Remove(filepath.Join(drvDir, "go.work.sum"))
	if err := os.WriteFile(filepath.Join(drvDir, "go.sum"), []byte("example.com/mod v1.0.0 h1:abc=\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	parentWork := "go 1.24.0\n\nuse (\n\t./drivers\n\t./chip\n)\n"
	if err := os.WriteFile(filepath.Join(root, "go.work"), []byte(parentWork), 0o644); err != nil {
		t.Fatal(err)
	}
	work2 := t.TempDir()
	stageMod2 := filepath.Join(work2, "mod")
	if err := os.MkdirAll(stageMod2, 0o755); err != nil {
		t.Fatal(err)
	}
	_, _, stagedWork2, err := stageTestModule(stageMod2, drvDir, discovered, defaultTestQEMUCPU, builder.Env{})
	if err != nil {
		t.Fatalf("stageTestModule (parent go.work): %v", err)
	}
	raw2, err := os.ReadFile(stagedWork2)
	if err != nil {
		t.Fatal(err)
	}
	wf2, err := modfile.ParseWork(stagedWork2, raw2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(wf2.Use) != 2 || wf2.Use[0].Path != stageMod2 || wf2.Use[1].Path != chipDir {
		t.Fatalf("unexpected parent staged uses: %+v %+v", wf2.Use[0], wf2.Use[1])
	}
	if sum2, err := os.ReadFile(filepath.Join(work2, "go.work.sum")); err != nil || string(sum2) != "example.com/mod v1.0.0 h1:abc=\n" {
		t.Fatalf("expected synthesized go.work.sum, got err=%v content=%q", err, string(sum2))
	}
}
