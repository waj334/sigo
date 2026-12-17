package builder

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/tools/go/packages"
)

func writeFakeTool(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name+exeSuffix())
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestFindToolOrder(t *testing.T) {
	bundled := t.TempDir()
	onPath := t.TempDir()
	t.Setenv("PATH", onPath)

	pathLLD := writeFakeTool(t, onPath, "ld.lld")
	pathLD := writeFakeTool(t, onPath, "ld")

	// Nothing bundled: the preferred tool on PATH.
	if got, err := findTool(Env{}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != pathLLD {
		t.Fatalf("PATH lookup = %q, %v; want %q", got, err, pathLLD)
	}

	// Generic LD wins over PATH when no bundled toolchain is installed.
	if got, err := findTool(Env{"LD": "/opt/llvm/bin/ld.lld"}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != "/opt/llvm/bin/ld.lld" {
		t.Fatalf("unbundled env lookup = %q, %v", got, err)
	}

	// A release's bundled tool wins over both PATH and generic host CC/LD.
	bundledLLD := writeFakeTool(t, bundled, "ld.lld")
	if got, err := findTool(Env{"LD": "/usr/bin/ld"}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != bundledLLD {
		t.Fatalf("bundled lookup = %q, %v; want %q", got, err, bundledLLD)
	}

	// Explicit SIGO_LD overrides even the bundled tool.
	if got, err := findTool(Env{"LD": "/usr/bin/ld", "SIGO_LD": "/opt/sigo-llvm/bin/ld.lld"}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != "/opt/sigo-llvm/bin/ld.lld" {
		t.Fatalf("SIGO_LD override = %q, %v", got, err)
	}

	// No preferred tool anywhere: the fallback on PATH.
	if err := os.Remove(bundledLLD); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(pathLLD); err != nil {
		t.Fatal(err)
	}
	if got, err := findTool(Env{}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != pathLD {
		t.Fatalf("fallback lookup = %q, %v; want %q", got, err, pathLD)
	}
}

func TestBundledToolDirs(t *testing.T) {
	root := t.TempDir()
	dirs := bundledToolDirs(Env{"SIGOROOT": root})
	if len(dirs) == 0 {
		t.Fatal("no bundled tool directories")
	}
	if last := dirs[len(dirs)-1]; last != filepath.Join(root, "bin") {
		t.Errorf("last directory = %q, want $SIGOROOT/bin", last)
	}
}

func TestLinkerFlavorArgs(t *testing.T) {
	for ld, want := range map[string]bool{
		"/usr/bin/lld":    true,
		"lld-18":          true,
		"/usr/bin/ld.lld": false,
		"ld.lld-18":       false,
		"ld":              false,
		"lld-link":        false,
	} {
		if got := len(linkerFlavorArgs(ld)) > 0; got != want {
			t.Errorf("linkerFlavorArgs(%q) picks a flavor: %v, want %v", ld, got, want)
		}
	}
}

func TestExtractBoardUSBVidPid(t *testing.T) {
	dir := t.TempDir()
	usbGo := filepath.Join(dir, "usb.go")
	src := `package featherm0wifi

const (
	USBVendorID  uint16 = 0x239A
	USBProductID uint16 = 0x800B
)
`
	if err := os.WriteFile(usbGo, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	pkgs := []*packages.Package{
		{ID: "fmt", Name: "fmt", GoFiles: []string{usbGo}},
		{ID: "pkg.si-go.dev/board/adafruit/featherm0wifi", Name: "featherm0wifi", GoFiles: []string{usbGo}},
	}
	if got := extractBoardUSBVidPid(pkgs); got != "239a:800b" {
		t.Fatalf("extractBoardUSBVidPid(const) = %q, want 239a:800b", got)
	}

	mainGo := filepath.Join(dir, "main.go")
	mainSrc := `package main

type cfg struct { VendorID, ProductID uint16 }

func init() {
	_ = cfg{VendorID: 0x2886, ProductID: 0x802F}
}
`
	if err := os.WriteFile(mainGo, []byte(mainSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	mainPkgs := []*packages.Package{
		{ID: "example/blinky", Name: "main", GoFiles: []string{mainGo}},
	}
	if got := extractBoardUSBVidPid(mainPkgs); got != "2886:802f" {
		t.Fatalf("extractBoardUSBVidPid(composite lit) = %q, want 2886:802f", got)
	}
}
