package sntp

import (
	"errors"
	"net"
	"sync"
	"time"
)

// DefaultServers is the default pool of public SNTP servers tried when
// Config.Servers is empty.
var DefaultServers = []string{
	"time.cloudflare.com:123",
	"pool.ntp.org:123",
	"time.google.com:123",
}

const (
	// DefaultTimeout is the per-attempt UDP timeout used when Config.Timeout
	// is zero or negative.
	DefaultTimeout = 3 * time.Second

	// DefaultRetries is the number of retry attempts per server when
	// Config.Retries is zero. Set Config.Retries < 0 to disable retries.
	DefaultRetries = 2

	// DefaultPollInterval is the default periodic re-synchronization period
	// used by Clock.Start when Config.PollInterval is zero.
	DefaultPollInterval = time.Hour

	// MinPollInterval is the RFC 4330 minimum polling interval (15 seconds)
	// enforced by Clock.Start to avoid overloading NTP servers.
	MinPollInterval = 15 * time.Second

	// DefaultRetryInterval is the initial backoff delay before retrying
	// after a failed background sync round.
	DefaultRetryInterval = 5 * time.Second

	// MaxRetryInterval caps the exponential backoff between failed
	// background sync rounds.
	MaxRetryInterval = 60 * time.Second
)

// DialFunc dials a network connection for SNTP queries. When nil, a
// net.Dialer configured with the attempt timeout is used over "udp".
type DialFunc func(network, address string) (net.Conn, error)

// Config configures SNTP queries and background clock synchronization.
// A zero Config is valid and uses DefaultServers, DefaultTimeout,
// DefaultRetries, DefaultPollInterval, and DefaultRetryInterval.
type Config struct {
	// Servers is the ordered list of NTP server hostnames or host:port
	// addresses to try. Bare hostnames default to port 123.
	Servers []string

	// Timeout is the maximum duration for each query attempt (including
	// DNS lookup and UDP reply wait). Defaults to DefaultTimeout.
	Timeout time.Duration

	// Retries is the number of additional attempts per server on timeout
	// or transient I/O errors. Zero uses DefaultRetries; negative values
	// disable retries (single attempt per server).
	Retries int

	// PollInterval is how often Clock.Start re-synchronizes after a
	// successful sync. Defaults to DefaultPollInterval and is clamped to
	// at least MinPollInterval.
	PollInterval time.Duration

	// RetryInterval is the initial wait before retrying when all servers
	// fail during Clock.Start. Subsequent failures back off exponentially
	// up to MaxRetryInterval. Defaults to DefaultRetryInterval.
	RetryInterval time.Duration

	// Dial optionally overrides the UDP dialer. Useful for testing or
	// custom transport wiring.
	Dial DialFunc

	// DisableSystemClock, if true, prevents this Clock from updating the
	// runtime's system wall clock (time.SetWallClockAt) on sync.
	DisableSystemClock bool

	// OnSync, if non-nil, is called after each successful synchronization.
	OnSync func(Response)

	// OnError, if non-nil, is called when a sync round fails across all
	// configured servers.
	OnError func(error)
}

// Query performs a single SNTP synchronization against server using default
// timeout and retry settings. If server omits a port, ":123" is appended.
func Query(server string) (Response, error) {
	return QueryWithConfig(server, Config{})
}

// QueryWithConfig queries a single SNTP server using timeout, retry, and
// dialer settings from cfg.
func QueryWithConfig(server string, cfg Config) (Response, error) {
	return queryServer(server, cfg, nil)
}

func queryServer(server string, cfg Config, stopCh <-chan struct{}) (Response, error) {
	addr := normalizeServerAddr(server)
	if addr == "" {
		return Response{}, ErrNoServers
	}

	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}

	attempts := 1 + DefaultRetries
	if cfg.Retries < 0 {
		attempts = 1
	} else if cfg.Retries > 0 {
		attempts = 1 + cfg.Retries
	}

	var lastErr error
	for attempt := 0; attempt < attempts; attempt++ {
		if stopCh != nil {
			select {
			case <-stopCh:
				return Response{}, lastErr
			default:
			}
		}

		resp, err := queryOnce(addr, timeout, cfg.Dial)
		if err == nil {
			resp.Server = addr
			return resp, nil
		}
		lastErr = err

		// RFC 4330 section 8: do not hammer a server that sent KoD.
		if errors.Is(err, ErrKissOfDeath) {
			return Response{}, err
		}
	}
	return Response{}, lastErr
}

func queryOnce(addr string, timeout time.Duration, dialFn DialFunc) (Response, error) {
	var (
		conn net.Conn
		err  error
	)
	if dialFn != nil {
		conn, err = dialFn("udp", addr)
	} else {
		d := net.Dialer{Timeout: timeout}
		conn, err = d.Dial("udp", addr)
	}
	if err != nil {
		return Response{}, err
	}

	resp, err := queryOnConn(conn, timeout)
	_ = conn.Close()
	return resp, err
}

func queryOnConn(conn net.Conn, timeout time.Duration) (Response, error) {
	nonce := nextNonce()
	req := encodeRequest(nonce)

	deadline := time.Now().Add(timeout)
	if err := conn.SetDeadline(deadline); err != nil {
		return Response{}, err
	}

	t1 := time.Now()
	if _, err := conn.Write(req[:]); err != nil {
		return Response{}, err
	}

	var buf [64]byte
	for {
		n, err := conn.Read(buf[:])
		t4 := time.Now()
		if err != nil {
			return Response{}, err
		}

		resp, perr := parseResponse(buf[:n], nonce, t1, t4)
		if perr == nil {
			return resp, nil
		}
		// Discard stale or mismatched packets while our deadline remains.
		if errors.Is(perr, ErrOriginateMismatch) && time.Until(deadline) > 0 {
			continue
		}
		return Response{}, perr
	}
}

// Status is a point-in-time snapshot of a Clock's synchronization state.
type Status struct {
	Synced    bool
	LastSync  time.Time
	UnixSec   int64
	RTT       time.Duration
	Stratum   uint8
	Server    string
	SyncCount uint32
	LastError error
}

// Clock maintains a synchronized wall-clock anchor driven by SNTP and
// optionally re-synchronized in the background.
//
// All methods on Clock are safe for concurrent use by multiple goroutines.
type Clock struct {
	cfg     Config
	minPoll time.Duration // defaults to MinPollInterval; overridable in tests

	mu           sync.Mutex
	synced       bool
	baseUnixNano int64
	baseMono     time.Time
	lastRTT      time.Duration
	lastStratum  uint8
	lastServer   string
	syncCount    uint32
	lastErr      error
	nextServer   int

	running bool
	stopCh  chan struct{}
	doneCh  chan struct{}
}

// NewClock constructs a Clock with the given configuration. Call Sync for
// an immediate one-shot sync or Start to run automatic background syncing.
func NewClock(cfg Config) *Clock {
	copied := cfg
	if len(cfg.Servers) > 0 {
		copied.Servers = make([]string, len(cfg.Servers))
		copy(copied.Servers, cfg.Servers)
	}
	return &Clock{
		cfg:     copied,
		minPoll: MinPollInterval,
	}
}

func (c *Clock) servers() []string {
	if len(c.cfg.Servers) > 0 {
		return c.cfg.Servers
	}
	return DefaultServers
}

func (c *Clock) effectivePollInterval() time.Duration {
	d := c.cfg.PollInterval
	if d <= 0 {
		d = DefaultPollInterval
	}
	minPoll := c.minPoll
	if minPoll <= 0 {
		minPoll = MinPollInterval
	}
	if d < minPoll {
		d = minPoll
	}
	return d
}

func (c *Clock) effectiveRetryInterval() time.Duration {
	d := c.cfg.RetryInterval
	if d <= 0 {
		d = DefaultRetryInterval
	}
	return d
}

// Sync queries the configured servers in order (starting from the last
// successful server) until one responds validly, then updates the clock
// anchor.
func (c *Clock) Sync() (Response, error) {
	return c.syncWithStop(nil)
}

func (c *Clock) syncWithStop(stopCh <-chan struct{}) (Response, error) {
	servers := c.servers()
	if len(servers) == 0 {
		return Response{}, ErrNoServers
	}

	c.mu.Lock()
	startIdx := c.nextServer % len(servers)
	c.mu.Unlock()

	var lastErr error
	for i := 0; i < len(servers); i++ {
		if stopCh != nil {
			select {
			case <-stopCh:
				return Response{}, nil
			default:
			}
		}

		idx := (startIdx + i) % len(servers)
		resp, err := queryServer(servers[idx], c.cfg, stopCh)
		if err == nil {
			c.mu.Lock()
			c.synced = true
			c.baseUnixNano = resp.UnixNano
			c.baseMono = resp.Monotonic
			c.lastRTT = resp.RTT
			c.lastStratum = resp.Stratum
			c.lastServer = resp.Server
			c.syncCount++
			c.lastErr = nil
			c.nextServer = idx
			c.mu.Unlock()

			if !c.cfg.DisableSystemClock {
				syncSystemClock(resp)
			}
			if c.cfg.OnSync != nil {
				c.cfg.OnSync(resp)
			}
			return resp, nil
		}
		lastErr = err
	}

	if stopCh != nil {
		select {
		case <-stopCh:
			return Response{}, nil
		default:
		}
	}

	c.mu.Lock()
	c.lastErr = lastErr
	c.nextServer = (startIdx + 1) % len(servers)
	c.mu.Unlock()

	if c.cfg.OnError != nil && lastErr != nil {
		c.cfg.OnError(lastErr)
	}
	return Response{}, lastErr
}

// Update manually updates the clock anchor from a Response obtained via Query.
func (c *Clock) Update(resp Response) {
	c.mu.Lock()
	c.synced = true
	c.baseUnixNano = resp.UnixNano
	c.baseMono = resp.Monotonic
	c.lastRTT = resp.RTT
	c.lastStratum = resp.Stratum
	c.lastServer = resp.Server
	c.syncCount++
	c.lastErr = nil
	c.mu.Unlock()

	if !c.cfg.DisableSystemClock {
		syncSystemClock(resp)
	}
}

// Synced reports whether the clock has completed at least one successful
// synchronization.
func (c *Clock) Synced() bool {
	c.mu.Lock()
	ok := c.synced
	c.mu.Unlock()
	return ok
}

// NowUnixNano returns the current wall-clock time as Unix nanoseconds, or 0
// if the clock has not been synchronized yet.
func (c *Clock) NowUnixNano() int64 {
	c.mu.Lock()
	if !c.synced {
		c.mu.Unlock()
		return 0
	}
	baseNano := c.baseUnixNano
	baseMono := c.baseMono
	c.mu.Unlock()

	elapsed := time.Since(baseMono)
	if elapsed < 0 {
		elapsed = 0
	}
	return baseNano + int64(elapsed)
}

// NowUnix returns the current wall-clock time as Unix seconds, or 0 if the
// clock has not been synchronized yet. Its signature matches
// crypto/tls.SetTimeSource.
func (c *Clock) NowUnix() int64 {
	ns := c.NowUnixNano()
	if ns == 0 {
		return 0
	}
	return unixSecFloor(ns)
}

// Status returns a snapshot of the clock's synchronization state.
func (c *Clock) Status() Status {
	c.mu.Lock()
	st := Status{
		Synced:    c.synced,
		LastSync:  c.baseMono,
		RTT:       c.lastRTT,
		Stratum:   c.lastStratum,
		Server:    c.lastServer,
		SyncCount: c.syncCount,
		LastError: c.lastErr,
	}
	baseNano := c.baseUnixNano
	baseMono := c.baseMono
	c.mu.Unlock()

	if st.Synced {
		elapsed := time.Since(baseMono)
		if elapsed < 0 {
			elapsed = 0
		}
		st.UnixSec = unixSecFloor(baseNano + int64(elapsed))
	}
	return st
}

// Start launches a background goroutine that immediately synchronizes the
// clock and keeps it refreshed at Config.PollInterval, retrying with
// exponential backoff on failure. Calling Start on an already-running Clock
// is a no-op.
func (c *Clock) Start() {
	c.mu.Lock()
	if c.running {
		c.mu.Unlock()
		return
	}
	stopCh := make(chan struct{})
	doneCh := make(chan struct{})
	c.stopCh = stopCh
	c.doneCh = doneCh
	c.running = true
	c.mu.Unlock()

	go runSyncLoop(c, stopCh, doneCh)
}

// Stop stops the background synchronization goroutine started by Start and
// waits for it to exit. Calling Stop on a non-running Clock is a no-op.
func (c *Clock) Stop() {
	c.mu.Lock()
	if !c.running {
		c.mu.Unlock()
		return
	}
	stopCh := c.stopCh
	doneCh := c.doneCh
	c.running = false
	c.stopCh = nil
	c.doneCh = nil
	c.mu.Unlock()

	close(stopCh)
	<-doneCh
}

//sigo:stacksize 4096
func runSyncLoop(c *Clock, stopCh <-chan struct{}, doneCh chan struct{}) {
	pollInterval := c.effectivePollInterval()
	retryInterval := c.effectiveRetryInterval()
	maxRetry := MaxRetryInterval
	if retryInterval > maxRetry {
		maxRetry = retryInterval
	}
	backoff := retryInterval

	// If the caller already ran Sync() before Start(), wait the remaining
	// poll interval before refreshing rather than immediately polling again.
	c.mu.Lock()
	alreadySynced := c.synced
	lastMono := c.baseMono
	c.mu.Unlock()
	if alreadySynced {
		if rem := pollInterval - time.Since(lastMono); rem > 0 {
			ticker := time.NewTicker(rem)
			select {
			case <-stopCh:
				ticker.Stop()
				close(doneCh)
				return
			case <-ticker.C:
				ticker.Stop()
			}
		}
	}

	for {
		_, err := c.syncWithStop(stopCh)

		select {
		case <-stopCh:
			close(doneCh)
			return
		default:
		}

		var wait time.Duration
		if err == nil {
			wait = pollInterval
			backoff = retryInterval
		} else {
			wait = backoff
			backoff *= 2
			if backoff > maxRetry {
				backoff = maxRetry
			}
		}

		// Use NewTicker (backed by SiGo's shared timer queue) rather than
		// NewTimer so Stop() releases resources immediately without leaving
		// a sleeping goroutine behind.
		ticker := time.NewTicker(wait)
		select {
		case <-stopCh:
			ticker.Stop()
			close(doneCh)
			return
		case <-ticker.C:
			ticker.Stop()
		}
	}
}

// DefaultClock is the package-level Clock used by Sync, NowUnix, NowUnixNano,
// Synced, and Status.
var DefaultClock = NewClock(Config{})

// Sync synchronizes DefaultClock. If servers are provided, they are queried
// in order and the first successful response updates DefaultClock; otherwise
// DefaultClock.Sync() is called using DefaultServers.
func Sync(servers ...string) (Response, error) {
	if len(servers) == 0 {
		return DefaultClock.Sync()
	}
	var lastErr error
	for _, srv := range servers {
		resp, err := Query(srv)
		if err == nil {
			DefaultClock.Update(resp)
			return resp, nil
		}
		lastErr = err
	}
	return Response{}, lastErr
}

// NowUnix returns DefaultClock's current Unix wall-clock time in seconds, or
// 0 if DefaultClock has not synced yet. Directly compatible with
// crypto/tls.SetTimeSource(sntp.NowUnix).
func NowUnix() int64 {
	return DefaultClock.NowUnix()
}

// NowUnixNano returns DefaultClock's current Unix wall-clock time in
// nanoseconds, or 0 if DefaultClock has not synced yet.
func NowUnixNano() int64 {
	return DefaultClock.NowUnixNano()
}

// Synced reports whether DefaultClock has completed at least one sync.
func Synced() bool {
	return DefaultClock.Synced()
}

// Start creates a new Clock with cfg, starts its background synchronization
// loop, and returns it.
func Start(cfg Config) *Clock {
	c := NewClock(cfg)
	c.Start()
	return c
}
