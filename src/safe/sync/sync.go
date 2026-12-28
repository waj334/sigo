//sigo:safe
package sync

import (
	isync "internal/sync"
	"mem"
	"safe/errors"
	"sync/atomic"
)

// --------------------------------------------------------------------------
// Mutex[T] & affine MutexGuard[T]
// --------------------------------------------------------------------------

// Mutex protects an owned value of type T with mutual exclusion. The inner
// value can only be accessed while holding the affine MutexGuard[T] returned
// by Lock or TryLock; the borrow checker ensures no borrow of the protected
// value outlives the guard, and AutoDropPass unlocks the guard deterministically
// if not unlocked explicitly.
type Mutex[T any] struct {
	raw isync.Mutex
	val T
}

// NewMutex constructs a Mutex[T] initialized with v.
func NewMutex[T any](v T) Mutex[T] {
	return Mutex[T]{val: v}
}

// MutexGuard represents an active lock on a Mutex[T]. It is affine (move-only)
// and unlocks automatically via //sigo:drop on Unlock.
//
//sigo:affine
type MutexGuard[T any] struct {
	owner *Mutex[T]
}

// Lock acquires m and returns an exclusive MutexGuard[T] bound to m's lifetime.
//
//sigo:inline
//sigo:trusted
//sigo:lifetime m
func (m *Mutex[T]) Lock() MutexGuard[T] {
	mem.NoEscape(&m.raw).Lock()
	return MutexGuard[T]{owner: m}
}

// TryLock attempts to acquire m without blocking, returning (guard, true) on
// success or (zero, false) if already locked.
//
//sigo:inline
//sigo:trusted
//sigo:lifetime m
func (m *Mutex[T]) TryLock() (MutexGuard[T], bool) {
	if !mem.NoEscape(&m.raw).TryLock() {
		return MutexGuard[T]{}, false
	}
	return MutexGuard[T]{owner: m}, true
}

// With acquires m, invokes fn with a mutable borrow of the protected value,
// and releases m before returning.
//
//sigo:trusted
func (m *Mutex[T]) With(fn func(mem.Mut[T])) {
	mem.NoEscape(&m.raw).Lock()
	defer mem.NoEscape(&m.raw).Unlock()
	fn(mem.BorrowMut(&m.val))
}

// IsHeld reports whether g currently holds a lock.
//
//sigo:ro
func (g *MutexGuard[T]) IsHeld() bool {
	return g != nil && g.owner != nil
}

// Ref returns a shared read-only borrow of the protected value bounded by g.
//
//sigo:trusted
//sigo:ro
//sigo:lifetime g
func (g *MutexGuard[T]) Ref() mem.Ref[T] {
	if g == nil || g.owner == nil {
		panic("safe/sync: MutexGuard.Ref on unlocked guard")
	}
	return mem.Borrow(&g.owner.val)
}

// Mut returns an exclusive mutable borrow of the protected value bounded by g.
//
//sigo:trusted
//sigo:mut
//sigo:lifetime g
func (g *MutexGuard[T]) Mut() mem.Mut[T] {
	if g == nil || g.owner == nil {
		panic("safe/sync: MutexGuard.Mut on unlocked guard")
	}
	return mem.BorrowMut(&g.owner.val)
}

// Unlock releases the mutex held by g. Calling Unlock on an already-unlocked
// guard is a no-op.
//
//sigo:trusted
//sigo:drop
func (g *MutexGuard[T]) Unlock() {
	if g == nil || g.owner == nil {
		return
	}
	owner := g.owner
	g.owner = nil
	mem.NoEscape(&owner.raw).Unlock()
}

// --------------------------------------------------------------------------
// Chan[T] — move-only owned typed channel backed by mem.Chan[T]
// --------------------------------------------------------------------------

// Chan is an owned, manually managed channel for transferring Copy or affine
// values across goroutines without implicit GC allocation.
//
//sigo:affine
type Chan[T any] struct {
	ch mem.Chan[T]
}

// MakeChan creates a new owned channel with the given buffer capacity.
func MakeChan[T any](capacity int) Chan[T] {
	return Chan[T]{ch: mem.MakeChan[T](capacity)}
}

// Send transfers v into the channel. For affine T, ownership moves to the
// receiving goroutine.
func (c *Chan[T]) Send(v T) errors.Err {
	if c == nil || c.ch.IsNil() {
		return errors.ErrClosed
	}
	c.ch.Send(v)
	return errors.OK
}

// Recv receives a value from the channel, returning (v, true) or (zero, false)
// if closed and drained.
func (c *Chan[T]) Recv() (T, bool) {
	if c == nil || c.ch.IsNil() {
		var zero T
		return zero, false
	}
	return c.ch.Recv()
}

// Close closes the channel.
func (c *Chan[T]) Close() {
	if c == nil || c.ch.IsNil() {
		return
	}
	c.ch.Close()
}

// Free releases the channel's backing memory.
//
//sigo:drop
func (c *Chan[T]) Free() {
	if c == nil {
		return
	}
	c.ch.Free()
}

// Len returns the number of buffered elements currently queued in c.
//
//sigo:ro
func (c *Chan[T]) Len() int {
	if c == nil || c.ch.IsNil() {
		return 0
	}
	return c.ch.Len()
}

// Cap returns c's buffer capacity.
//
//sigo:ro
func (c *Chan[T]) Cap() int {
	if c == nil || c.ch.IsNil() {
		return 0
	}
	return c.ch.Cap()
}

// IsNil reports whether c has no underlying channel.
//
//sigo:ro
func (c *Chan[T]) IsNil() bool {
	return c == nil || c.ch.IsNil()
}

// --------------------------------------------------------------------------
// Atomic scalars — safe interior mutability usable through mem.Ref
// --------------------------------------------------------------------------

// AtomicUint32 provides lock-free atomic uint32 operations. Because atomics
// are thread-safe under shared access, all operations are marked //sigo:ro so
// they may be called through shared mem.Ref[AtomicUint32] borrows.
type AtomicUint32 struct {
	v uint32
}

//sigo:trusted
//sigo:ro
func (a *AtomicUint32) Load() uint32 {
	return atomic.LoadUint32(&a.v)
}

//sigo:trusted
//sigo:ro
func (a *AtomicUint32) Store(val uint32) {
	atomic.StoreUint32(&a.v, val)
}

//sigo:trusted
//sigo:ro
func (a *AtomicUint32) Add(delta uint32) uint32 {
	return atomic.AddUint32(&a.v, delta)
}

//sigo:trusted
//sigo:ro
func (a *AtomicUint32) Swap(newVal uint32) uint32 {
	return atomic.SwapUint32(&a.v, newVal)
}

//sigo:trusted
//sigo:ro
func (a *AtomicUint32) CompareAndSwap(oldVal, newVal uint32) bool {
	return atomic.CompareAndSwapUint32(&a.v, oldVal, newVal)
}

// AtomicInt32 provides lock-free atomic int32 operations.
type AtomicInt32 struct {
	v int32
}

//sigo:trusted
//sigo:ro
func (a *AtomicInt32) Load() int32 {
	return atomic.LoadInt32(&a.v)
}

//sigo:trusted
//sigo:ro
func (a *AtomicInt32) Store(val int32) {
	atomic.StoreInt32(&a.v, val)
}

//sigo:trusted
//sigo:ro
func (a *AtomicInt32) Add(delta int32) int32 {
	return atomic.AddInt32(&a.v, delta)
}

//sigo:trusted
//sigo:ro
func (a *AtomicInt32) Swap(newVal int32) int32 {
	return atomic.SwapInt32(&a.v, newVal)
}

//sigo:trusted
//sigo:ro
func (a *AtomicInt32) CompareAndSwap(oldVal, newVal int32) bool {
	return atomic.CompareAndSwapInt32(&a.v, oldVal, newVal)
}

// AtomicBool provides lock-free atomic boolean operations.
type AtomicBool struct {
	v uint32
}

//sigo:trusted
//sigo:ro
func (a *AtomicBool) Load() bool {
	return atomic.LoadUint32(&a.v) != 0
}

//sigo:trusted
//sigo:ro
func (a *AtomicBool) Store(val bool) {
	if val {
		atomic.StoreUint32(&a.v, 1)
	} else {
		atomic.StoreUint32(&a.v, 0)
	}
}

//sigo:trusted
//sigo:ro
func (a *AtomicBool) Swap(newVal bool) bool {
	var n uint32
	if newVal {
		n = 1
	}
	return atomic.SwapUint32(&a.v, n) != 0
}

//sigo:trusted
//sigo:ro
func (a *AtomicBool) CompareAndSwap(oldVal, newVal bool) bool {
	var o, n uint32
	if oldVal {
		o = 1
	}
	if newVal {
		n = 1
	}
	return atomic.CompareAndSwapUint32(&a.v, o, n)
}

// Once ensures an action executes at most once across concurrent callers.
type Once struct {
	done uint32
	mu   isync.Mutex
}

//sigo:trusted
func (o *Once) markDone() {
	atomic.StoreUint32(&o.done, 1)
}

// Do invokes f if and only if Do has not previously completed on o.
//
//sigo:trusted
func (o *Once) Do(f func()) {
	if atomic.LoadUint32(&o.done) != 0 {
		return
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.done == 0 {
		defer o.markDone()
		f()
	}
}
