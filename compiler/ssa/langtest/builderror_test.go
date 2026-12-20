package langtest

import (
	"errors"
	"strings"
	"testing"
)

func TestBuildErrorCrash(t *testing.T) {
	dump := strings.Repeat("goroutine 7 [cleanup wait]:\nruntime.gopark(0x0)\n", 400)
	for _, tc := range []struct{ out, want string }{
		{"free(): invalid pointer\nSIGABRT: abort\nPC=0x1 m=3\n" + dump, "free(): invalid pointer"},
		{"sigoc: lib/IR.cpp:12: void f(): Assertion `x' failed.\nSIGABRT: abort\n" + dump, "sigoc: lib/IR.cpp:12: void f(): Assertion `x' failed."},
		{"Parsing packages...done\nSIGSEGV: segmentation violation\n" + dump, "SIGSEGV: segmentation violation"},
		{"fatal error: concurrent map writes\n" + dump, "fatal error: concurrent map writes"},
		{"main.go:3:2: undefined: x\n", "main.go:3:2: undefined: x"},
	} {
		got := buildError([]byte(tc.out), errors.New("exit status 2"))
		first, excerpt, _ := strings.Cut(got, "\n--- sigoc output ---\n")
		if first != tc.want {
			t.Errorf("signature = %q, want %q", first, tc.want)
		}
		if !strings.Contains(excerpt, tc.want) {
			t.Errorf("excerpt lost the crash line %q", tc.want)
		}
		if len(excerpt) > 8200 {
			t.Errorf("excerpt is %d bytes", len(excerpt))
		}
	}
}
