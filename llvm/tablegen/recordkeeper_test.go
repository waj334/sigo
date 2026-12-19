package tablegen

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func parseTestFile(t *testing.T) *RecordKeeper {
	t.Helper()
	dir := t.TempDir()
	td := filepath.Join(dir, "test.td")
	src := "class Series { string name; }\ndef A : Series { let name = \"a\"; }\ndef B : Series { let name = \"b\"; }\n"
	if err := os.WriteFile(td, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	rk := NewRecordKeeper()
	if !ParseTableGenFile(td, rk, []string{dir}) {
		t.Fatal("parse failed")
	}
	return rk
}

// TestRecordKeeperCollected checks that a RecordKeeper whose records were
// handed out becomes unreachable once they are: a finalizer on each side of
// the keeper-record cycle used to keep both alive forever.
func TestRecordKeeperCollected(t *testing.T) {
	collected := make(chan struct{})
	func() {
		rk := parseTestFile(t)
		recs := rk.GetDerivedRecords("Series")
		if len(recs) != 2 || recs[0].GetValueAsString("name") == "" {
			t.Fatalf("records = %d", len(recs))
		}
		runtime.AddCleanup(rk, func(c chan struct{}) { close(c) }, collected)
	}()
	deadline := time.After(5 * time.Second)
	for {
		runtime.GC()
		select {
		case <-collected:
			return
		case <-deadline:
			t.Fatal("the RecordKeeper was never collected")
		case <-time.After(10 * time.Millisecond):
		}
	}
}

func TestRecordKeeperDispose(t *testing.T) {
	rk := parseTestFile(t)
	recs := rk.GetDerivedRecords("Series")
	if len(recs) != 2 {
		t.Fatalf("records = %d", len(recs))
	}
	rk.Dispose()
	if rk.ptr != nil || recs[0].ptr != nil {
		t.Error("Dispose left the keeper or a record set")
	}
	rk.Dispose()
	runtime.GC()
}
