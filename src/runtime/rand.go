package runtime

import (
	"internal/chacha8rand"
	"sync/atomic"
	"unsafe"
)

var (
	initChaCha8       chacha8rand.State
	initChaCha8Seeded bool
	cheapRandSeed     uint32 = 0x9e3779b9
	fallbackCheapRand uint32 = 0x85ebca6b
)

// cheaprandn returns a fast pseudorandom uint32 in [0, n) with zero heap
// allocations and no lock acquisition, safe to call while interrupts and
// channel spinlocks are held in channelSelect.
//
//go:inline
//go:nosplit
//go:nowritebarrier
func cheaprandn(n uint32) uint32 {
	var s uint32
	if g := getg(); g != nil {
		s = g.cheaprand
		if s == 0 {
			s = uint32(uintptr(unsafe.Pointer(g))) ^ atomic.AddUint32(&cheapRandSeed, 0x9e3779b9)
			if s == 0 {
				s = 0x9e3779b9
			}
		}
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		g.cheaprand = s
	} else {
		s = fallbackCheapRand
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		fallbackCheapRand = s
	}
	if n == 2 {
		return s >> 31
	}
	return uint32((uint64(s) * uint64(n)) >> 32)
}

//sigo:linkage rand32 weak
//sigo:export rand32 runtime.rand32
func rand32() uint32 {
	return uint32(rand())
}

//sigo:linkage rand weak
//sigo:export rand runtime.rand
func rand() uint64 {
	if g := getg(); g != nil && gcEnabled && !InInterrupt() && InterruptState() == 0 {
		c := g.chacha8
		if c == nil {
			c = (*chacha8rand.State)(allocNoscan(unsafe.Sizeof(chacha8rand.State{})))
			gint := uintptr(unsafe.Pointer(g))
			c.Init64([4]uint64{
				uint64(gint>>8) ^ 0x9e3779b97f4a7c15,
				uint64(gint>>16) ^ 0xbf58476d1ce4e5b9,
				uint64(gint>>24) ^ 0x94d049bb133111eb,
				uint64(gint>>32) ^ 0x6a09e667f3bcc908,
			})
			g.chacha8 = c
		}
		for {
			x, ok := c.Next()
			if ok {
				return x
			}
			c.Refill()
		}
	}

	state := schedLockAcquire()
	if !initChaCha8Seeded {
		initChaCha8Seeded = true
		seed := uint64(uintptr(unsafe.Pointer(&initChaCha8)))
		initChaCha8.Init64([4]uint64{
			seed ^ 0x9e3779b97f4a7c15,
			0xbf58476d1ce4e5b9,
			0x94d049bb133111eb,
			0x6a09e667f3bcc908,
		})
	}
	var x uint64
	for {
		var ok bool
		x, ok = initChaCha8.Next()
		if ok {
			break
		}
		initChaCha8.Refill()
	}
	schedLockRelease(state)
	return x
}

//sigo:linkage randn weak
//sigo:export randn runtime.randn
func randn(n uint32) uint32 {
	return uint32((uint64(uint32(rand())) * uint64(n)) >> 32)
}
