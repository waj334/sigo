package ssa

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestScanCGoDirBuildConstraints(t *testing.T) {
	dir := t.TempDir()

	tlsCgoSrc := `/*
 * License header
 */

//go:build enable_tls

package tls

/*
#cgo LDFLAGS: -lsigo_tls -lmbedtls
void sigo_tls_init(void);
*/
import "C"

func initTLS() {
	C.sigo_tls_init()
}
`
	fallbackSrc := `//go:build !enable_tls

package tls

/*
#cgo LDFLAGS: -lfallback_only
void fallback_init(void);
*/
import "C"

func initFallback() {
	C.fallback_init()
}
`
	archSrc := `//go:build arm && linux

package tls

/*
#cgo LDFLAGS: -larm_only
void arm_helper(void);
*/
import "C"

func callArm() {
	C.arm_helper()
}
`
	testCgoSrc := `package tls

/*
#cgo LDFLAGS: -lshould_never_link
void test_helper(void);
*/
import "C"

func callTest() {
	C.test_helper()
}
`

	writeFile := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return p
	}

	tlsPath := writeFile("cgo.go", tlsCgoSrc)
	fallbackPath := writeFile("fallback.go", fallbackSrc)
	archPath := writeFile("arch.go", archSrc)
	testPath := writeFile("helper_test.go", testCgoSrc)

	t.Run("disabled tag skips enable_tls file", func(t *testing.T) {
		p := &Program{
			Config: &ProgramConfig{
				Tags: []string{"baremetal"},
			},
		}
		overlay := map[string][]byte{}
		res, err := p.scanCGoDir(dir, overlay)
		if err != nil {
			t.Fatalf("scanCGoDir failed: %v", err)
		}
		if res == nil {
			t.Fatalf("expected scan result for !enable_tls file")
		}
		if _, ok := overlay[tlsPath]; ok {
			t.Errorf("enable_tls file should not be in overlay when tag is absent")
		}
		if _, ok := overlay[fallbackPath]; !ok {
			t.Errorf("!enable_tls file should be in overlay when tag is absent")
		}
		if _, ok := overlay[archPath]; ok {
			t.Errorf("arm&&linux file should not be in overlay without GOOS/GOARCH")
		}
		if _, ok := overlay[testPath]; ok {
			t.Errorf("_test.go file should never be scanned")
		}
		if res.nameSet["sigo_tls_init"] {
			t.Errorf("sigo_tls_init should not be collected when enable_tls is disabled")
		}
		if !res.nameSet["fallback_init"] {
			t.Errorf("fallback_init should be collected when enable_tls is disabled")
		}
	})

	t.Run("enabled tag scans enable_tls file and GOOS/GOARCH from env", func(t *testing.T) {
		p := &Program{
			Config: &ProgramConfig{
				Tags:        []string{"baremetal", "enable_tls"},
				Environment: []string{"GOOS=linux", "GOARCH=arm"},
			},
		}
		overlay := map[string][]byte{}
		res, err := p.scanCGoDir(dir, overlay)
		if err != nil {
			t.Fatalf("scanCGoDir failed: %v", err)
		}
		if res == nil {
			t.Fatalf("expected non-nil scan result")
		}
		if _, ok := overlay[tlsPath]; !ok {
			t.Errorf("enable_tls file should be in overlay when tag is set")
		}
		if _, ok := overlay[fallbackPath]; ok {
			t.Errorf("!enable_tls file should not be in overlay when tag is set")
		}
		if _, ok := overlay[archPath]; !ok {
			t.Errorf("arm&&linux file should be in overlay when GOOS=linux and GOARCH=arm")
		}
		if _, ok := overlay[testPath]; ok {
			t.Errorf("_test.go file should never be scanned")
		}
		if !res.nameSet["sigo_tls_init"] {
			t.Errorf("expected sigo_tls_init in cgoNames")
		}
		if !res.nameSet["arm_helper"] {
			t.Errorf("expected arm_helper in cgoNames")
		}
		if res.nameSet["fallback_init"] {
			t.Errorf("fallback_init should not be collected when enable_tls is enabled")
		}
	})

	t.Run("no matching cgo files returns nil", func(t *testing.T) {
		onlyTaggedDir := t.TempDir()
		pPath := filepath.Join(onlyTaggedDir, "cgo.go")
		if err := os.WriteFile(pPath, []byte(tlsCgoSrc), 0644); err != nil {
			t.Fatalf("write: %v", err)
		}

		p := &Program{
			Config: &ProgramConfig{
				Tags: []string{"baremetal"},
			},
		}
		overlay := map[string][]byte{}
		res, err := p.scanCGoDir(onlyTaggedDir, overlay)
		if err != nil {
			t.Fatalf("scanCGoDir failed: %v", err)
		}
		if res != nil {
			t.Errorf("expected nil result when all CGo files are excluded, got %+v", res)
		}
		if len(overlay) != 0 {
			t.Errorf("expected empty overlay, got %d entries", len(overlay))
		}
	})
}

func TestMatchBuildConstraintsLegacyPlusBuild(t *testing.T) {
	src := []byte("// +build enable_tls,arm\n\npackage tls\n")
	if matchBuildConstraints(src, map[string]bool{"enable_tls": true}) {
		t.Errorf("expected false when arm is missing")
	}
	if !matchBuildConstraints(src, map[string]bool{"enable_tls": true, "arm": true}) {
		t.Errorf("expected true when both enable_tls and arm are present")
	}
}

func TestFormatCLineDirectiveWindowsBackslashes(t *testing.T) {
	winPath := `C:\Users\15126\Downloads\sigo-dev-42c5b5938a1c-windows-amd64\src\fmt\format.go`
	got := FormatCLineDirective(4, winPath)
	want := "#line 4 \"C:\\\\Users\\\\15126\\\\Downloads\\\\sigo-dev-42c5b5938a1c-windows-amd64\\\\src\\\\fmt\\\\format.go\"\n"
	if got != want {
		t.Fatalf("FormatCLineDirective = %q, want %q", got, want)
	}

	preamble := got + "int sigo_win_line_test(int x);\n"
	clangBin := filepath.Join("..", "..", "bin", "clang")
	if _, err := os.Stat(clangBin); err != nil {
		var lookErr error
		clangBin, lookErr = exec.LookPath("clang")
		if lookErr != nil {
			t.Skip("clang not found on PATH")
		}
	}
	jsonData, err := clangJSONAST(clangBin, preamble, "thumbv7em-unknown-none-eabihf", nil, nil)
	if err != nil {
		t.Fatalf("clangJSONAST rejected escaped Windows #line directive: %v", err)
	}
	decls, err := parseClangAST(jsonData, nil)
	if err != nil || len(decls) != 1 || decls[0].Name != "sigo_win_line_test" {
		t.Fatalf("parseClangAST = %+v, %v; want sigo_win_line_test", decls, err)
	}
}
