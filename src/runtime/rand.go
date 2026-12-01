package runtime

import (
	"internal/chacha8rand"
	"unsafe"
)

var (
	initChaCha8       chacha8rand.State
	initChaCha8Seeded bool
)

//sigo:linkage rand32 weak
//sigo:export rand32 runtime.rand32
func rand32() uint32 {
	return uint32(rand())
}

//sigo:linkage rand weak
//sigo:export rand runtime.rand
func rand() uint64 {
	var c *chacha8rand.State
	if g := getg(); g != nil {
		c = &g.chacha8
	} else {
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
		c = &initChaCha8
	}
	for {
		x, ok := c.Next()
		if ok {
			return x
		}
		c.Refill()
	}
}

//sigo:linkage randn weak
//sigo:export randn runtime.randn
func randn(n uint32) uint32 {
	return uint32((uint64(uint32(rand())) * uint64(n)) >> 32)
}
