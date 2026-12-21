package forward

import (
	"context"
	"fmt"
	"io"
	"net"
	"sync/atomic"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer"
)

type mockChild struct {
	addr   string
	doneCh chan error
	stopFn func()
}

func (m *mockChild) Addr() string        { return m.addr }
func (m *mockChild) CommandLine() string { return "mock-gdb-server" }
func (m *mockChild) Logs() string        { return "mock logs" }
func (m *mockChild) Done() <-chan error  { return m.doneCh }
func (m *mockChild) Stop() error {
	if m.stopFn != nil {
		m.stopFn()
	}
	return nil
}

type singleSessionMockSpawner struct {
	spawns atomic.Int32
}

func (s *singleSessionMockSpawner) Name() string { return "mock" }

func (s *singleSessionMockSpawner) PlanCommand(port int) (programmer.CommandStep, error) {
	return programmer.CommandStep{Binary: "mock-gdb", Args: []string{fmt.Sprintf("%d", port)}}, nil
}

func (s *singleSessionMockSpawner) Start(_ context.Context) (ChildProcess, error) {
	n := s.spawns.Add(1)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	done := make(chan error, 1)

	go func() {
		defer close(done)
		defer ln.Close()
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		rc := rsp.NewConn(conn)
		for {
			ev, err := rc.ReadEvent()
			if err != nil {
				return
			}
			switch ev.Kind {
			case rsp.EventInterrupt:
				_ = rc.SendPacketString("T02")
			case rsp.EventPacket:
				switch ev.String() {
				case "QStartNoAckMode":
					_ = rc.SendPacketString("OK")
					rc.SetNoAck(true)
				case "qSpawnNum":
					_ = rc.SendPacketString(fmt.Sprintf("%d", n))
				default:
					_ = rc.SendPacketString("OK")
				}
			}
		}
	}()

	return &mockChild{
		addr:   ln.Addr().String(),
		doneCh: done,
		stopFn: func() { _ = ln.Close() },
	}, nil
}

func TestForwardRemoteAndServerOnlyReconnect(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// 1. Test --remote mode against a persistent TCP mock RSP server.
	remoteLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer remoteLn.Close()

	go func() {
		for {
			conn, err := remoteLn.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer c.Close()
				rc := rsp.NewConn(c)
				for {
					ev, err := rc.ReadEvent()
					if err != nil {
						return
					}
					if ev.Kind == rsp.EventInterrupt {
						_ = rc.SendPacketString("T02")
						continue
					}
					if ev.String() == "QStartNoAckMode" {
						_ = rc.SendPacketString("OK")
						rc.SetNoAck(true)
						continue
					}
					_ = rc.SendPacketString("echo:" + ev.String())
				}
			}(conn)
		}
	}()

	srv, err := Start(ctx, Config{
		ListenAddr: "127.0.0.1:0",
		RemoteAddr: remoteLn.Addr().String(),
	})
	if err != nil {
		t.Fatalf("Start(--remote) failed: %v", err)
	}
	defer srv.Close()
	go func() { _ = srv.Serve(ctx) }()

	// Connect twice sequentially to verify client reconnects in --server-only mode.
	for session := 1; session <= 2; session++ {
		rawConn, err := net.Dial("tcp", srv.ClientConnectAddr())
		if err != nil {
			t.Fatalf("session %d dial: %v", session, err)
		}
		client := rsp.NewConn(rawConn)
		if err := client.SendPacketString("QStartNoAckMode"); err != nil {
			t.Fatal(err)
		}
		ev, err := client.ReadEvent()
		if err != nil || ev.String() != "OK" {
			t.Fatalf("session %d QStartNoAckMode = %q, err=%v", session, ev.String(), err)
		}
		client.SetNoAck(true)

		msg := fmt.Sprintf("ping-%d", session)
		if err := client.SendPacketString(msg); err != nil {
			t.Fatal(err)
		}
		ev, err = client.ReadEvent()
		if err != nil || ev.String() != "echo:"+msg {
			t.Fatalf("session %d echo = %q, err=%v", session, ev.String(), err)
		}

		if err := client.SendInterrupt(); err != nil {
			t.Fatal(err)
		}
		ev, err = client.ReadEvent()
		if err != nil || ev.String() != "T02" {
			t.Fatalf("session %d interrupt reply = %q, err=%v", session, ev.String(), err)
		}
		_ = rawConn.Close()
	}

	// 2. Test local Spawner with RespawnOnDisconnect when child exits on disconnect.
	spawner := &singleSessionMockSpawner{}
	managedSrv, err := Start(ctx, Config{
		ListenAddr:          "127.0.0.1:0",
		Spawner:             spawner,
		RespawnOnDisconnect: true,
	})
	if err != nil {
		t.Fatalf("Start(Spawner) failed: %v", err)
	}
	defer managedSrv.Close()
	go func() { _ = managedSrv.Serve(ctx) }()

	for wantSpawn := 1; wantSpawn <= 2; wantSpawn++ {
		rawConn, err := net.Dial("tcp", managedSrv.ClientConnectAddr())
		if err != nil {
			t.Fatalf("managed session %d dial: %v", wantSpawn, err)
		}
		client := rsp.NewConn(rawConn)
		if err := client.SendPacketString("qSpawnNum"); err != nil {
			t.Fatal(err)
		}
		ev, err := client.ReadEvent()
		if err != nil || ev.String() != fmt.Sprintf("%d", wantSpawn) {
			t.Fatalf("managed session %d qSpawnNum = %q, want %d (err=%v)", wantSpawn, ev.String(), wantSpawn, err)
		}
		_ = rawConn.Close()
	}
}

// TestCloseLetsChildSeeDisconnect checks Close waits after a session ends
// before stopping the child: J-Link, stopped as GDB goes away, leaves the
// target halted.
func TestCloseLetsChildSeeDisconnect(t *testing.T) {
	saved := childDisconnectGrace
	childDisconnectGrace = 200 * time.Millisecond
	t.Cleanup(func() { childDisconnectGrace = saved })

	for _, tc := range []struct {
		name     string
		ended    time.Duration // how long ago the last session ended; 0 for never
		minDelay time.Duration
		maxDelay time.Duration
	}{
		{"just ended", time.Millisecond, 150 * time.Millisecond, time.Second},
		{"long ended", time.Hour, 0, 100 * time.Millisecond},
		{"no session", 0, 0, 100 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			var stoppedAt time.Time
			child := &mockChild{doneCh: make(chan error), stopFn: func() { stoppedAt = time.Now() }}
			s := &Server{listener: ln, child: child, active: map[io.Closer]struct{}{}}
			if tc.ended > 0 {
				s.sessionEnded = time.Now().Add(-tc.ended)
			}
			start := time.Now()
			_ = s.Close()
			if d := stoppedAt.Sub(start); d < tc.minDelay || d > tc.maxDelay {
				t.Errorf("child stopped after %v, want %v to %v", d, tc.minDelay, tc.maxDelay)
			}
		})
	}
}

// A second Close, as the deferred one after Serve returned on a cancel,
// returns only once the first has stopped the child: the process would
// otherwise exit and leave the server running.
func TestCloseWaitsForChildStop(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stopped := make(chan struct{})
	child := &slowStopChild{done: make(chan error), stopped: stopped}
	s := &Server{listener: ln, child: child, active: map[io.Closer]struct{}{}}
	first := make(chan struct{})
	go func() { _ = s.Close(); close(first) }()
	for {
		s.mu.Lock()
		closed := s.closed
		s.mu.Unlock()
		if closed {
			break
		}
		time.Sleep(time.Millisecond)
	}
	_ = s.Close()
	select {
	case <-stopped:
	default:
		t.Fatal("the second Close returned before the child was stopped")
	}
	<-first
}

// slowStopChild takes a while to stop.
type slowStopChild struct {
	done    chan error
	stopped chan struct{}
}

func (c *slowStopChild) Addr() string        { return "" }
func (c *slowStopChild) CommandLine() string { return "" }
func (c *slowStopChild) Logs() string        { return "" }
func (c *slowStopChild) Done() <-chan error  { return c.done }
func (c *slowStopChild) Stop() error {
	time.Sleep(100 * time.Millisecond)
	close(c.stopped)
	return nil
}
