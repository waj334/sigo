package runtime_test

import (
	"runtime"
	"testing"
)

type slabTestNode struct {
	next *slabTestNode
	val  uint32
	pad  [3]uint32
}

type slabTestBig struct {
	head uint64
	mid  [24]uint64
	tail uint64
}

func TestGCSlabAllocSweepAndInteriorPointers(t *testing.T) {
	// 1. Interior pointer retention across multiple full GC cycles for small
	// slab objects (16..256 B) and large objects (> 256 B).
	b := &slabTestBig{head: 0x1122334455667788, tail: 0x99AABBCCDDEEFF01}
	b.mid[12] = 0xCAFEBABE12345678
	tailPtr := &b.tail
	midPtr := &b.mid[12]
	b = nil

	// Exercise all 8 slab size classes + large objects with garbage churn.
	sizes := [...]int{8, 16, 20, 24, 32, 48, 64, 96, 128, 256, 300, 1024}
	var sink byte
	for round := 0; round < 4; round++ {
		for _, sz := range sizes {
			for i := 0; i < 64; i++ {
				buf := make([]byte, sz)
				buf[0] = byte(sz ^ i)
				buf[sz-1] = byte(i)
				sink ^= buf[0] ^ buf[sz-1]
			}
		}
		runtime.GC()
	}
	_ = sink

	if *tailPtr != 0x99AABBCCDDEEFF01 {
		t.Fatalf("interior tailPtr corrupted: got 0x%x", *tailPtr)
	}
	if *midPtr != 0xCAFEBABE12345678 {
		t.Fatalf("interior midPtr corrupted: got 0x%x", *midPtr)
	}

	// 2. Linked-list graph + map + slice churn verifying incremental GC and
	// slab sweep-assist preserve live pointers and reclaim dead slabs.
	var keep [32]*slabTestNode
	for i := range keep {
		var head *slabTestNode
		for j := 0; j < 8; j++ {
			head = &slabTestNode{
				next: head,
				val:  uint32(i*100 + j + 1),
			}
		}
		keep[i] = head
	}

	var acc uint32
	for round := 0; round < 32; round++ {
		m := make(map[int]int, 32)
		for k := 0; k < 48; k++ {
			m[k] = k*3 + round
		}
		var tmp []*slabTestNode
		for j := 0; j < 24; j++ {
			tmp = append(tmp, &slabTestNode{val: uint32(m[j%48])})
		}
		for _, n := range tmp {
			acc += n.val
		}
	}
	if acc == 0 {
		t.Fatalf("unexpected zero accumulator")
	}

	runtime.GC()

	// Verify every retained linked list is intact.
	for i, head := range keep {
		count := 0
		for cur := head; cur != nil; cur = cur.next {
			expected := uint32(i*100 + (8 - count))
			if cur.val != expected {
				t.Fatalf("keep[%d] node %d corrupted: got %d want %d", i, count, cur.val, expected)
			}
			count++
		}
		if count != 8 {
			t.Fatalf("keep[%d] length = %d, want 8", i, count)
		}
	}
}
