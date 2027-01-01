package lsp

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func findTestClangAndSysroot(t *testing.T) (sigoRoot, clangBin, sysrootInc string) {
	t.Helper()
	var err error
	sigoRoot, err = filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	for _, cand := range []string{
		filepath.Join(sigoRoot, "bin", "clang"),
		filepath.Join(sigoRoot, "build", "llvm", "install", "bin", "clang"),
	} {
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			clangBin = cand
			break
		}
	}
	if clangBin == "" {
		t.Skip("bundled clang not found; skipping LSP C-interop integration test")
	}
	inc := filepath.Join(sigoRoot, "sysroots", "armv7em-fp", "include")
	if st, err := os.Stat(inc); err == nil && st.IsDir() {
		sysrootInc = inc
	} else {
		t.Skip("armv7em-fp sysroot include dir not found")
	}
	return sigoRoot, clangBin, sysrootInc
}

func TestLSPServerEndToEnd(t *testing.T) {
	sigoRoot, clangBin, sysrootInc := findTestClangAndSysroot(t)

	projDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(projDir, "go.mod"), []byte("module example.com/lspdemo\n\ngo 1.24\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	headerPath := filepath.Join(projDir, "sensor.h")
	headerSrc := `#ifndef SENSOR_H
#define SENSOR_H
#include <stdint.h>

#define SENSOR_RATE 1000

struct __attribute__((packed)) sensor_pkt {
    uint8_t type;
    uint8_t flags : 3;
    uint8_t prio  : 5;
    volatile uint32_t reg;
};

int32_t sensor_read(const struct sensor_pkt *pkt);
#endif
`
	if err := os.WriteFile(headerPath, []byte(headerSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	goFile := filepath.Join(projDir, "main.go")
	goSrc := `package main

import (
	"C/./sensor.h"
)

func demo() int32 {
	pkt := sensor.sensor_pkt{
		type:  1,
		flags: 2,
		prio:  3,
		reg:   sensor.SENSOR_RATE,
	}
	_ = pkt.type
	return sensor.sensor_read(&pkt)
}
`
	if err := os.WriteFile(goFile, []byte(goSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()

	srv := NewServer(Config{
		RootDir:      projDir,
		GoRoot:       sigoRoot,
		ClangPath:    clangBin,
		TargetFlags:  []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7"},
		IncludePaths: []string{sysrootInc},
		CacheDir:     t.TempDir(),
		PointerSize:  4,
		Version:      "test",
	}, inR, outW)

	done := make(chan error, 1)
	go func() {
		done <- srv.Serve()
		_ = outW.Close()
	}()

	reader := bufio.NewReader(outR)

	send := func(msg map[string]any) {
		t.Helper()
		msg["jsonrpc"] = "2.0"
		if err := writeRPCMessage(inW, msg); err != nil {
			t.Fatalf("writeRPCMessage: %v", err)
		}
	}
	recv := func() rpcMessage {
		t.Helper()
		raw, err := readRPCMessage(reader)
		if err != nil {
			t.Fatalf("readRPCMessage: %v", err)
		}
		var m rpcMessage
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatalf("unmarshal rpcMessage: %v", err)
		}
		return m
	}

	// 1. initialize
	send(map[string]any{
		"id":     1,
		"method": "initialize",
		"params": map[string]any{"rootUri": pathToURI(projDir)},
	})
	initResp := recv()
	if initResp.Error != nil {
		t.Fatalf("initialize error: %+v", initResp.Error)
	}

	// 2. didOpen -> expect clean diagnostics (0 errors on valid SiGo C interop!)
	goURI := pathToURI(goFile)
	send(map[string]any{
		"method": "textDocument/didOpen",
		"params": map[string]any{
			"textDocument": map[string]any{
				"uri":        goURI,
				"languageId": "go",
				"version":    1,
				"text":       goSrc,
			},
		},
	})
	diagNotif := recv()
	if diagNotif.Method != "textDocument/publishDiagnostics" {
		t.Fatalf("expected publishDiagnostics, got %q", diagNotif.Method)
	}
	var diagParams PublishDiagnosticsParams
	if err := json.Unmarshal(diagNotif.Params, &diagParams); err != nil {
		t.Fatal(err)
	}
	if len(diagParams.Diagnostics) != 0 {
		t.Fatalf("expected 0 diagnostics on valid SiGo C interop, got: %+v", diagParams.Diagnostics)
	}

	// 3. hover on `pkt.type` (line 13, col 10 -> `type`)
	send(map[string]any{
		"id":     2,
		"method": "textDocument/hover",
		"params": map[string]any{
			"textDocument": map[string]any{"uri": goURI},
			"position":     map[string]any{"line": 13, "character": 10},
		},
	})
	hoverResp := recv()
	hoverBytes, _ := json.Marshal(hoverResp.Result)
	if !strings.Contains(string(hoverBytes), "packed") || !strings.Contains(string(hoverBytes), "offset=0 B") {
		t.Fatalf("expected packed/offset hover info for pkt.type, got: %s", string(hoverBytes))
	}

	// 4. definition on `sensor_read` (line 14, col 17) -> jumps to sensor.h!
	send(map[string]any{
		"id":     3,
		"method": "textDocument/definition",
		"params": map[string]any{
			"textDocument": map[string]any{"uri": goURI},
			"position":     map[string]any{"line": 14, "character": 17},
		},
	})
	defResp := recv()
	defBytes, _ := json.Marshal(defResp.Result)
	if !strings.Contains(string(defBytes), "sensor.h") {
		t.Fatalf("expected definition to jump to sensor.h, got: %s", string(defBytes))
	}

	// 5. completion on `pkt.` (update doc with `pkt.` and request completion)
	compSrc := strings.Replace(goSrc, "_ = pkt.type", "_ = pkt.", 1)
	send(map[string]any{
		"method": "textDocument/didChange",
		"params": map[string]any{
			"textDocument":   map[string]any{"uri": goURI, "version": 2},
			"contentChanges": []map[string]any{{"text": compSrc}},
		},
	})
	_ = recv() // consume publishDiagnostics

	send(map[string]any{
		"id":     4,
		"method": "textDocument/completion",
		"params": map[string]any{
			"textDocument": map[string]any{"uri": goURI},
			"position":     map[string]any{"line": 13, "character": 9},
		},
	})
	compResp := recv()
	compBytes, _ := json.Marshal(compResp.Result)
	for _, wantField := range []string{`"type"`, `"flags"`, `"prio"`, `"reg"`} {
		if !bytes.Contains(compBytes, []byte(wantField)) {
			t.Fatalf("expected field %s in completion response: %s", wantField, string(compBytes))
		}
	}

	// 6. formatting on unformatted code with keyword accessor `pkt.type`
	unformatted := "package main\nimport \"C/./sensor.h\"\nfunc f(){var p sensor.sensor_pkt;_=p.type}\n"
	send(map[string]any{
		"method": "textDocument/didChange",
		"params": map[string]any{
			"textDocument":   map[string]any{"uri": goURI, "version": 3},
			"contentChanges": []map[string]any{{"text": unformatted}},
		},
	})
	_ = recv() // consume publishDiagnostics

	send(map[string]any{
		"id":     5,
		"method": "textDocument/formatting",
		"params": map[string]any{
			"textDocument": map[string]any{"uri": goURI},
		},
	})
	fmtResp := recv()
	if fmtResp.Error != nil {
		t.Fatalf("formatting error: %+v", fmtResp.Error)
	}
	fmtBytes, _ := json.Marshal(fmtResp.Result)
	if !strings.Contains(string(fmtBytes), "_ = p.type") {
		t.Fatalf("expected formatted output with `_ = p.type`, got: %s", string(fmtBytes))
	}

	// 7. shutdown + exit
	send(map[string]any{"id": 6, "method": "shutdown"})
	_ = recv()
	send(map[string]any{"method": "exit"})
	_ = inW.Close()

	if err := <-done; err != nil {
		t.Fatalf("Serve returned error: %v", err)
	}
}

func TestLSPAnalyzeRealLwipPackage(t *testing.T) {
	sigoRoot, clangBin, sysrootInc := findTestClangAndSysroot(t)
	lwipFile := filepath.Join(sigoRoot, "src", "net", "backend", "lwip", "lwip.go")
	netifFile := filepath.Join(sigoRoot, "src", "net", "backend", "lwip", "netif.go")
	if _, err := os.Stat(lwipFile); err != nil {
		t.Skipf("lwip.go not found: %v", err)
	}

	ws := NewWorkspace(Config{
		RootDir:      sigoRoot,
		GoRoot:       sigoRoot,
		StdlibRoots:  []string{filepath.Join(sigoRoot, "src"), filepath.Join(runtime.GOROOT(), "src")},
		GOOS:         "linux",
		GOARCH:       "arm",
		ClangPath:    clangBin,
		TargetFlags:  []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard"},
		IncludePaths: []string{sysrootInc},
		CacheDir:     t.TempDir(),
		PointerSize:  4,
		Tags:         []string{"baremetal", "arm", "cortexm", "cortexm7", "armv7em", "thumb", "thumb2", "fpu", "hardfp"},
		Version:      "test",
	})

	for _, f := range []string{lwipFile, netifFile} {
		analysis := ws.AnalyzeFile(f)
		if analysis == nil || analysis.Pkg == nil {
			t.Fatalf("AnalyzeFile(%s) returned nil package", f)
		}
		if analysis.Pkg.Path() != "net/backend/lwip" {
			t.Fatalf("expected stdlib pkgPath net/backend/lwip, got %q", analysis.Pkg.Path())
		}
		if diags := analysis.Diagnostics[f]; len(diags) != 0 {
			t.Fatalf("expected 0 LSP diagnostics on %s, got %d: %+v", f, len(diags), diags)
		}
	}
}

func TestLSPImportCParity(t *testing.T) {
	sigoRoot, clangBin, sysrootInc := findTestClangAndSysroot(t)
	tmpDir := t.TempDir()

	hdr := `#ifndef CGOLSP_H
#define CGOLSP_H
#include <stdint.h>
#define SENSOR_MAGIC 77
struct __attribute__((packed)) cgo_pkt {
	uint8_t type;
	uint8_t flags : 3;
	uint8_t prio  : 5;
	uint32_t value;
};
int cgo_read(struct cgo_pkt *p);
#endif
`
	if err := os.WriteFile(filepath.Join(tmpDir, "cgolsp.h"), []byte(hdr), 0o644); err != nil {
		t.Fatal(err)
	}
	goSrc := `package main

/*
#include "cgolsp.h"
static int local_add(int a, int b) { return a + b; }
*/
import "C"

func useCGo() int32 {
	var pkt C.struct_cgo_pkt
	pkt.type = 1
	pkt.flags = 3
	v, err := C.cgo_read(&pkt)
	_ = err
	return v + C.SENSOR_MAGIC + C.local_add(2, 3)
}
`
	goFile := filepath.Join(tmpDir, "main.go")
	if err := os.WriteFile(goFile, []byte(goSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, "go.mod"), []byte("module example.com/cgolsp\n\ngo 1.24\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := Config{
		RootDir:      tmpDir,
		GoRoot:       sigoRoot,
		StdlibRoots:  []string{filepath.Join(sigoRoot, "src"), filepath.Join(runtime.GOROOT(), "src")},
		GOOS:         "linux",
		GOARCH:       "arm",
		ClangPath:    clangBin,
		TargetFlags:  []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7"},
		IncludePaths: []string{sysrootInc},
		CacheDir:     t.TempDir(),
		PointerSize:  4,
		Tags:         []string{"baremetal", "arm"},
		Version:      "test",
	}
	srv := NewServer(cfg, nil, nil)

	analysis := srv.ws.AnalyzeFile(goFile)
	if analysis == nil || analysis.Pkg == nil {
		t.Fatal("AnalyzeFile returned nil package")
	}
	if diags := analysis.Diagnostics[goFile]; len(diags) != 0 {
		t.Fatalf("expected 0 diagnostics for import \"C\" file, got %d: %+v", len(diags), diags)
	}
	// Verify hover on `pkt.type` (line 10, col 6) returns packed layout metadata.
	hover := srv.hover(goFile, Position{Line: 10, Character: 6})
	if hover == nil || !strings.Contains(hover.Contents.Value, "offset=0 B") {
		t.Fatalf("expected layout hover on C.struct_cgo_pkt.type, got: %+v", hover)
	}
}
