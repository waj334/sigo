package sigofmt

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunStdinWithCKeywordAccessors(t *testing.T) {
	in := "package main\nimport \"C/demo\"\nfunc f(){var x demo.type=1;_=demo.select(x);p:=demo.pkt{type:1,default:2,func:nil};_=p.type+p.chan}\n"
	var out, errBuf bytes.Buffer
	if err := Run(nil, Options{}, strings.NewReader(in), &out, &errBuf); err != nil {
		t.Fatalf("Run stdin failed: %v\nstderr: %s", err, errBuf.String())
	}
	got := out.String()
	for _, want := range []string{"var x demo.type = 1", "demo.select(x)", "type: 1, default: 2, func: nil", "p.type + p.chan"} {
		if !strings.Contains(got, want) {
			t.Fatalf("formatted output missing %q:\n%s", want, got)
		}
	}
}

func TestRunWriteListDiffAndDirWalk(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "sample.go")
	unformatted := "package main\nfunc f(x demo.type){_=x.default}\n"
	if err := os.WriteFile(file, []byte(unformatted), 0o644); err != nil {
		t.Fatal(err)
	}

	// -l lists unformatted file without modifying it.
	var listOut, errBuf bytes.Buffer
	if err := Run([]string{dir}, Options{List: true}, nil, &listOut, &errBuf); err != nil {
		t.Fatalf("Run -l failed: %v\n%s", err, errBuf.String())
	}
	if strings.TrimSpace(listOut.String()) != file {
		t.Fatalf("expected %q in -l output, got %q", file, listOut.String())
	}

	// -d prints unified diff.
	var diffOut bytes.Buffer
	if err := Run([]string{file}, Options{Diff: true}, nil, &diffOut, &errBuf); err != nil {
		t.Fatalf("Run -d failed: %v\n%s", err, errBuf.String())
	}
	if !strings.Contains(diffOut.String(), "@@ ") || !strings.Contains(diffOut.String(), "+func f(x demo.type)") {
		t.Fatalf("unexpected diff output:\n%s", diffOut.String())
	}

	// -w rewrites in place; subsequent -l produces empty output.
	var writeOut bytes.Buffer
	if err := Run([]string{dir + "/..."}, Options{Write: true}, nil, &writeOut, &errBuf); err != nil {
		t.Fatalf("Run -w failed: %v\n%s", err, errBuf.String())
	}
	listOut.Reset()
	if err := Run([]string{dir}, Options{List: true}, nil, &listOut, &errBuf); err != nil {
		t.Fatalf("Run -l after -w failed: %v", err)
	}
	if listOut.Len() != 0 {
		t.Fatalf("expected clean formatting after -w, got: %q", listOut.String())
	}
}
