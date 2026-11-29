package sync

// poolSize is the number of free objects a Pool retains.
const poolSize = 4

// A Pool is a set of temporary objects that may be individually saved and
// retrieved. Any item stored in the Pool may be removed automatically at any
// time without notification.
//
// SiGo's Pool keeps a small fixed number of free objects and never
// allocates on its own; Get calls New when the pool is empty.
//
// A Pool must not be copied after first use.
type Pool struct {
	_  noCopy
	mu Mutex
	n  int
	s  [poolSize]any

	// New optionally specifies a function to generate a value when Get
	// would otherwise return nil.
	New func() any
}

// Get selects an arbitrary item from the Pool, removes it from the Pool, and
// returns it to the caller. If the pool is empty, Get returns the result of
// calling p.New, or nil if p.New is nil.
func (p *Pool) Get() any {
	p.mu.Lock()
	if p.n > 0 {
		p.n--
		x := p.s[p.n]
		p.s[p.n] = nil
		p.mu.Unlock()
		return x
	}
	p.mu.Unlock()
	if p.New != nil {
		return p.New()
	}
	return nil
}

// Put adds x to the pool. If the pool is full, x is dropped.
func (p *Pool) Put(x any) {
	if x == nil {
		return
	}
	p.mu.Lock()
	if p.n < poolSize {
		p.s[p.n] = x
		p.n++
	}
	p.mu.Unlock()
}
