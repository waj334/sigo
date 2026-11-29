package sync

// A RWMutex is a reader/writer mutual exclusion lock. The lock can be held
// by an arbitrary number of readers or a single writer. The zero value for a
// RWMutex is an unlocked mutex.
//
// Writers are preferred: once a writer is waiting, new readers block until
// it has acquired and released the lock, so writers cannot starve.
//
// A RWMutex must not be copied after first use.
type RWMutex struct {
	_       noCopy
	mu      Mutex
	cond    Cond
	readers int  // number of readers holding the lock
	writer  bool // a writer holds the lock
	waiting int  // number of writers waiting for the lock
}

// RLock locks rw for reading.
func (rw *RWMutex) RLock() {
	rw.mu.Lock()
	rw.cond.L = &rw.mu
	for rw.writer || rw.waiting > 0 {
		rw.cond.Wait()
	}
	rw.readers++
	rw.mu.Unlock()
}

// TryRLock tries to lock rw for reading and reports whether it succeeded.
func (rw *RWMutex) TryRLock() bool {
	rw.mu.Lock()
	ok := !rw.writer && rw.waiting == 0
	if ok {
		rw.readers++
	}
	rw.mu.Unlock()
	return ok
}

// RUnlock undoes a single RLock call.
func (rw *RWMutex) RUnlock() {
	rw.mu.Lock()
	if rw.readers <= 0 {
		rw.mu.Unlock()
		fatal("sync: RUnlock of unlocked RWMutex")
	}
	rw.readers--
	last := rw.readers == 0
	rw.mu.Unlock()
	if last {
		rw.cond.Broadcast()
	}
}

// Lock locks rw for writing.
func (rw *RWMutex) Lock() {
	rw.mu.Lock()
	rw.cond.L = &rw.mu
	rw.waiting++
	for rw.writer || rw.readers > 0 {
		rw.cond.Wait()
	}
	rw.waiting--
	rw.writer = true
	rw.mu.Unlock()
}

// TryLock tries to lock rw for writing and reports whether it succeeded.
func (rw *RWMutex) TryLock() bool {
	rw.mu.Lock()
	ok := !rw.writer && rw.readers == 0
	if ok {
		rw.writer = true
	}
	rw.mu.Unlock()
	return ok
}

// Unlock unlocks rw for writing.
func (rw *RWMutex) Unlock() {
	rw.mu.Lock()
	if !rw.writer {
		rw.mu.Unlock()
		fatal("sync: Unlock of unlocked RWMutex")
	}
	rw.writer = false
	rw.mu.Unlock()
	rw.cond.Broadcast()
}

// RLocker returns a Locker interface that implements the Lock and Unlock
// methods by calling rw.RLock and rw.RUnlock.
func (rw *RWMutex) RLocker() Locker {
	return (*rlocker)(rw)
}

type rlocker RWMutex

func (r *rlocker) Lock()   { (*RWMutex)(r).RLock() }
func (r *rlocker) Unlock() { (*RWMutex)(r).RUnlock() }

func fatal(msg string) {
	panic(msg)
}
