package dap

import (
	"testing"
	"time"
)

func TestEventQueueOrder(t *testing.T) {
	q := newEventQueue()
	var got []string
	done := make(chan struct{})
	release := make(chan struct{})
	go func() {
		q.run(func(m *Message) {
			if m.Event == "stopped" && len(got) == 0 {
				<-release // a handler that waits, as a load does
			}
			got = append(got, m.Event)
		})
		close(done)
	}()
	for _, e := range []string{"stopped", "output", "continued", "stopped", "output"} {
		q.push(&Message{Type: "event", Event: e})
	}
	close(release)
	q.close()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("run didn't end after close")
	}
	want := []string{"stopped", "output", "continued", "stopped", "output"}
	if len(got) != len(want) {
		t.Fatalf("handled %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("handled %v, want %v", got, want)
		}
	}
}
