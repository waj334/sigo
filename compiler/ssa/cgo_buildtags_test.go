package ssa

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

func TestImportCBuildConstraintsAndPragmas(t *testing.T) {
	clangBin := filepath.Join("..", "..", "bin", "clang")
	if _, err := os.Stat(clangBin); err != nil {
		var lookErr error
		clangBin, lookErr = exec.LookPath("clang")
		if lookErr != nil {
			t.Skip("clang not found on PATH")
		}
	}

	dir := t.TempDir()
	writeFile := func(name, content string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	writeFile("go.mod", "module example.com/cgobuildtags\n\ngo 1.24\n")
	writeFile("cgo.go", `//go:build enable_tls

package cgobuildtags

/*
#cgo LDFLAGS: -lsigo_tls -lmbedtls
void sigo_tls_init(void);
*/
import "C"

func initTLS() {
	C.sigo_tls_init()
}
`)
	writeFile("fallback.go", `//go:build !enable_tls

package cgobuildtags

/*
#cgo LDFLAGS: -lfallback_only
void fallback_init(void);
*/
import "C"

func initFallback() {
	C.fallback_init()
}
`)
	writeFile("arch.go", `//go:build arm && linux && cgo

package cgobuildtags

/*
#cgo LDFLAGS: -larm_only
void arm_helper(void);
*/
import "C"

func callArm() {
	C.arm_helper()
}
`)

	loadWithTags := func(tags []string) *Package {
		env := append(os.Environ(), "GOOS=linux", "GOARCH=arm")
		listEnv, listTags := GoListConfig(env, tags)
		rawPkgs, err := packages.Load(&packages.Config{
			Mode:       packages.NeedName | packages.NeedFiles | packages.NeedImports | packages.NeedDeps | packages.NeedModule,
			Dir:        dir,
			Env:        listEnv,
			BuildFlags: []string{GoListTagsFlag(listTags)},
		}, ".")
		if err != nil {
			t.Fatalf("packages.Load(%v): %v", tags, err)
		}
		imp := cimport.NewImporter(cimport.Config{
			ClangPath:   clangBin,
			TargetFlags: []string{"--target=thumbv7em-none-eabihf", "-mthumb", "-mcpu=cortex-m7"},
			Tags:        tags,
			PointerSize: 4,
		})
		fset := token.NewFileSet()
		sizes := &types.StdSizes{WordSize: 4, MaxAlign: 4}
		pkgs, _ := LoadAndTypeCheckPackagesWithCImport(rawPkgs, fset, sizes, nil, imp)
		if len(pkgs) != 1 {
			t.Fatalf("got %d packages, want 1", len(pkgs))
		}
		if len(pkgs[0].Errors) > 0 {
			t.Fatalf("unexpected package errors for tags %v: %v", tags, pkgs[0].Errors)
		}
		return pkgs[0]
	}

	t.Run("disabled tag uses fallback and cgo arch file", func(t *testing.T) {
		pkg := loadWithTags([]string{"baremetal"})
		if !slices.Contains(pkg.CLDFlags, "-lfallback_only") {
			t.Errorf("expected -lfallback_only in CLDFlags, got %v", pkg.CLDFlags)
		}
		if !slices.Contains(pkg.CLDFlags, "-larm_only") {
			t.Errorf("expected -larm_only (from //go:build cgo file) in CLDFlags, got %v", pkg.CLDFlags)
		}
		if slices.Contains(pkg.CLDFlags, "-lsigo_tls") {
			t.Errorf("did not expect -lsigo_tls when enable_tls is disabled: %v", pkg.CLDFlags)
		}
	})

	t.Run("enabled tag selects enable_tls file", func(t *testing.T) {
		pkg := loadWithTags([]string{"baremetal", "enable_tls"})
		if !slices.Contains(pkg.CLDFlags, "-lsigo_tls") || !slices.Contains(pkg.CLDFlags, "-lmbedtls") {
			t.Errorf("expected -lsigo_tls -lmbedtls in CLDFlags, got %v", pkg.CLDFlags)
		}
		if slices.Contains(pkg.CLDFlags, "-lfallback_only") {
			t.Errorf("did not expect -lfallback_only when enable_tls is enabled: %v", pkg.CLDFlags)
		}
	})
}
