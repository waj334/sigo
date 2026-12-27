package arena_test

import (
	"arena"
	"errors"
	"mem"
	"runtime"
	"strings"
	"testing"
)

var staticRequestBuf [8 * 1024]byte

var (
	errMalformed = errors.New("malformed request")
	errMissingID = errors.New("missing device id")
)

type telemetrySummary struct {
	DeviceID string
	AvgMilli int32
	Samples  int
}

func parseMilli(s string) int32 {
	var n int32
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= '0' && c <= '9' {
			n = n*10 + int32(c-'0')
		}
	}
	return n
}

func handleRequest(scratch *arena.Arena, raw []byte) (telemetrySummary, error) {
	defer scratch.Reset()

	return arena.Run2(scratch, func() (telemetrySummary, error) {
		body := string(raw)
		fields := make(map[string]string, 8)
		samples := make([]int32, 0, 16)

		for _, line := range strings.Split(body, "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			k, v, ok := strings.Cut(line, "=")
			if !ok {
				return telemetrySummary{}, errMalformed
			}
			fields[k] = v
			if strings.HasPrefix(k, "s") {
				samples = append(samples, parseMilli(v))
			}
		}

		devID, ok := fields["device"]
		if !ok || devID == "" {
			return telemetrySummary{}, errMissingID
		}

		var total int64
		for _, v := range samples {
			total += int64(v)
		}
		var avg int32
		if len(samples) > 0 {
			avg = int32(total / int64(len(samples)))
		}

		label := fields["zone"] + ":" + devID
		return telemetrySummary{
			DeviceID: arena.CloneString(label),
			AvgMilli: avg,
			Samples:  len(samples),
		}, nil
	})
}

func TestTelemetryRequestExample(t *testing.T) {
	scratch := arena.FromBuffer(staticRequestBuf[:], arena.Options{
		PointerFree: false,
		Growable:    false,
	})
	defer scratch.Free()

	req := []byte("zone=lab1\ndevice=node07\ns0=2150\ns1=2210\ns2=2180\n")
	for i := 0; i < 50; i++ {
		summary, err := handleRequest(scratch, req)
		if err != nil {
			t.Fatalf("iter %d: unexpected error: %v", i, err)
		}
		if summary.DeviceID != "lab1:node07" || summary.AvgMilli != 2180 || summary.Samples != 3 {
			t.Fatalf("iter %d: got %+v", i, summary)
		}
		if scratch.Used() != 0 {
			t.Fatalf("iter %d: expected Reset to rewind Used to 0, got %d", i, scratch.Used())
		}
	}

	// Verify sentinel error path.
	_, err := handleRequest(scratch, []byte("badline"))
	if err != errMalformed {
		t.Fatalf("expected errMalformed, got %v", err)
	}
}

func TestArenaDynamicGrowAndReset(t *testing.T) {
	a := arena.New(128)
	defer a.Free()

	sum := arena.Run1(a, func() int {
		s := make([]int, 0, 4)
		for i := 0; i < 200; i++ {
			s = append(s, i)
		}
		total := 0
		for _, v := range s {
			total += v
		}
		return total
	})
	if sum != 19900 {
		t.Fatalf("sum = %d, want 19900", sum)
	}
	if a.Used() <= 128 || a.Cap() <= 128 {
		t.Fatalf("expected arena to grow beyond initial 128 bytes: used=%d cap=%d", a.Used(), a.Cap())
	}

	a.Reset()
	if a.Used() != 0 || a.Cap() != 128 {
		t.Fatalf("expected Reset to release overflow slabs: used=%d cap=%d", a.Used(), a.Cap())
	}
}

func TestArenaRunArities(t *testing.T) {
	a := arena.New(2048)
	defer a.Free()

	called := false
	arena.Run(a, func() {
		buf := make([]byte, 32)
		buf[0] = 1
		called = buf[0] == 1
	})
	if !called {
		t.Fatal("Run did not execute")
	}

	r1 := arena.Run1(a, func() int { return 11 })
	if r1 != 11 {
		t.Fatalf("Run1 = %d", r1)
	}

	a1, a2, a3 := arena.Run3(a, func() (int, string, bool) {
		s := string([]byte("three"))
		return 3, arena.CloneString(s), true
	})
	if a1 != 3 || a2 != "three" || !a3 {
		t.Fatalf("Run3 = (%d, %q, %v)", a1, a2, a3)
	}

	v1, v2, v3, v4, v5, v6, v7, v8, v9, v10 := arena.Run10(a, func() (int, int, int, int, int, int, int, int, int, int) {
		tmp := make([]int, 10)
		for i := range tmp {
			tmp[i] = i + 1
		}
		return tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7], tmp[8], tmp[9]
	})
	if v1+v2+v3+v4+v5+v6+v7+v8+v9+v10 != 55 {
		t.Fatalf("Run10 sum != 55")
	}
}

func TestArenaNestedAndPanicRecovery(t *testing.T) {
	outer := arena.New(1024)
	defer outer.Free()
	inner := arena.New(1024)
	defer inner.Free()

	arena.Run(outer, func() {
		_ = make([]byte, 64)
		usedBefore := outer.Used()

		func() {
			defer func() {
				_ = recover()
			}()
			arena.Run(inner, func() {
				_ = make([]byte, 128)
				panic("boom inside inner")
			})
		}()

		// Outer arena must still be active after inner panicked and unwound.
		_ = make([]byte, 64)
		if outer.Used() <= usedBefore {
			t.Fatalf("outer arena was not restored after inner panic: before=%d after=%d", usedBefore, outer.Used())
		}
	})
}

func TestArenaChildGoroutineDoesNotInherit(t *testing.T) {
	var buf [1024]byte
	a := arena.FromBuffer(buf[:])
	defer a.Free()

	done := make(chan string, 1)
	arena.Run(a, func() {
		go func() {
			// Must allocate on GC heap, not inside parent's arena.
			s := string([]byte("child-goroutine-gc-string"))
			done <- s
		}()
	})
	got := <-done
	a.Reset()
	runtime.GC()
	if got != "child-goroutine-gc-string" {
		t.Fatalf("child string corrupted after parent Reset: %q", got)
	}
}

func TestArenaCloneAndDirectHelpers(t *testing.T) {
	a := arena.New(2048)

	type item struct {
		X int
		Y int
	}

	p := arena.NewValue[item](a)
	p.X = 10
	p.Y = 20

	sl := arena.MakeSlice[int](a, 3, 4)
	sl[0], sl[1], sl[2] = 7, 8, 9

	clonedPtr, clonedSlice, clonedStr := arena.Run3(a, func() (*item, []int, string) {
		s := string([]byte("cloned-str"))
		return arena.Clone(p), arena.CloneSlice(sl), arena.Clone(s)
	})

	a.Reset()
	a.Free()
	for i := 0; i < 4; i++ {
		runtime.GC()
	}

	if clonedPtr.X != 10 || clonedPtr.Y != 20 {
		t.Fatalf("clonedPtr = %+v", *clonedPtr)
	}
	if len(clonedSlice) != 3 || clonedSlice[0] != 7 || clonedSlice[2] != 9 {
		t.Fatalf("clonedSlice = %v", clonedSlice)
	}
	if clonedStr != "cloned-str" {
		t.Fatalf("clonedStr = %q", clonedStr)
	}
}

func TestArenaGCRootRetention(t *testing.T) {
	a := arena.New(2048)
	defer a.Free()

	// Allocate a GC string outside the arena, store a pointer to it inside the
	// arena, drop stack references, run GC several times, and read it back.
	holder := arena.NewValue[string](a)
	*holder = string([]byte("gc-object-rooted-by-arena"))

	for i := 0; i < 4; i++ {
		runtime.GC()
	}
	if *holder != "gc-object-rooted-by-arena" {
		t.Fatalf("arena root failed to retain GC string: got %q", *holder)
	}
}

func TestHybridMQTTGatewayExample(t *testing.T) {
	type gatewayConfig struct {
		Prefix string
	}
	type route struct {
		Topic string
		Scale int32
	}

	cfg := &gatewayConfig{Prefix: "siteA"}
	routes := mem.MakeMap[string, route](8)
	defer routes.Free()
	routes.Set("temp", route{Topic: "sensors/temp", Scale: 10})

	var buf [4096]byte
	scratch := arena.FromBuffer(buf[:])
	defer scratch.Free()

	decode := func(payload []byte) (string, int32, bool) {
		defer scratch.Reset()
		return arena.Run3(scratch, func() (string, int32, bool) {
			parts := strings.Split(string(payload), ":")
			if len(parts) != 2 {
				return "", 0, false
			}
			rt, ok := routes.Lookup(parts[0])
			if !ok {
				return "", 0, false
			}
			fullTopic := cfg.Prefix + "/" + rt.Topic
			val := parseMilli(parts[1]) * rt.Scale
			return arena.CloneString(fullTopic), val, true
		})
	}

	topic, val, ok := decode([]byte("temp:25"))
	if !ok || topic != "siteA/sensors/temp" || val != 250 {
		t.Fatalf("decode = (%q, %d, %v)", topic, val, ok)
	}
}
