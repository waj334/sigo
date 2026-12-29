package runtime

// Bucketed Hash Map Runtime Implementation
//
// Each bucket stores 8 entries inline:
//   [8]uint8 tophash | overflow unsafe.Pointer | [8]Key | [8]Value
//
// This reduces map allocations from 3 per inserted entry (50+ objects for a
// 16-entry map) down to 2 allocations total (mapState + contiguous bucket
// array), eliminates 64-bit modulo in favor of power-of-2 bitmasks, and adds
// scalar fast-paths for integer, pointer, and string keys.
//
// Compiler ABI:
//   m[k] = v      -> *mapAddr(m, &k) = v
//   v := m[k]     -> v := *mapAddr(m, &k)
//   v, ok := m[k] -> vPtr, ok := mapLookup(m, &k); v := *vPtr (if ok)

import "unsafe"

const (
	mapBucketSlots = 8
	mapTopEmpty    = 0
	mapTopMin      = 2
	mapLoadFactor  = 6 // grow when size+1 > numBuckets * 6 (75% occupancy)
	minMapBuckets  = 2 // power of 2
)

type mapKeyFastKind uint8

const (
	mapKeyGeneric mapKeyFastKind = iota
	mapKeyFast1                  // 1-byte integer / bool
	mapKeyFast2                  // 2-byte integer
	mapKeyFast4                  // 4-byte integer / pointer / uintptr
	mapKeyFast8                  // 8-byte integer
	mapKeyFastStr                // string
)

type _map struct {
	state     *mapState
	keyType   *_type
	valueType *_type
}

// mapBucketHdr is the fixed header at the start of every 8-slot inline bucket.
type mapBucketHdr struct {
	tophash  [mapBucketSlots]uint8
	overflow unsafe.Pointer // *mapBucketHdr
}

type mapManualChunk struct {
	ptr  unsafe.Pointer
	root unsafe.Pointer
	next *mapManualChunk
}

type mapState struct {
	buckets      unsafe.Pointer // contiguous array of numBuckets buckets
	numBuckets   uint32
	bucketMask   uint32
	size         int
	capacity     int
	clearGen     uint32
	bucketSize   uintptr
	keyOff       uintptr
	valOff       uintptr
	keyStride    uintptr
	valStride    uintptr
	keySize      uintptr
	valSize      uintptr
	keyFast      mapKeyFastKind
	keyHasPtrs   bool
	valHasPtrs   bool
	manual       bool
	manualHasPtr bool
	manualChunks *mapManualChunk
}

//go:inline
func mapAlignUp(n, align uintptr) uintptr {
	if align <= 1 {
		return n
	}
	return (n + align - 1) &^ (align - 1)
}

func mapClassifyKey(T *_type) mapKeyFastKind {
	if T == nil {
		return mapKeyGeneric
	}
	switch T.kind {
	case Bool, Int8, Uint8:
		return mapKeyFast1
	case Int16, Uint16:
		return mapKeyFast2
	case Int, Uint, Int32, Uint32, Uintptr, Pointer, UnsafePointer:
		if T.size == 4 {
			return mapKeyFast4
		}
		if T.size == 8 {
			return mapKeyFast8
		}
	case Int64, Uint64:
		return mapKeyFast8
	case String:
		return mapKeyFastStr
	}
	return mapKeyGeneric
}

func mapTypeAlign(T *_type) uintptr {
	if T == nil || T.size == 0 {
		return 1
	}
	switch T.kind {
	case Bool, Int8, Uint8:
		return 1
	case Int16, Uint16:
		return 2
	case Int64, Uint64, Float64, Complex128:
		return 8
	case Array:
		if T.data != nil {
			return mapTypeAlign(arrayTypeData(T).elementType)
		}
		return 8
	case Struct:
		if T.data != nil {
			sd := structTypeData(T)
			maxA := uintptr(1)
			for _, f := range sd.fields() {
				if a := mapTypeAlign(f.dataType); a > maxA {
					maxA = a
				}
			}
			return maxA
		}
		return 8
	default:
		return unsafe.Alignof(uintptr(0))
	}
}

func mapInitLayout(st *mapState, keyType, valueType *_type, numBuckets uint32) {
	keySize := uintptr(0)
	keyAlign := uintptr(1)
	if keyType != nil {
		keySize = keyType.size
		keyAlign = mapTypeAlign(keyType)
	}
	valSize := uintptr(0)
	valAlign := uintptr(1)
	if valueType != nil {
		valSize = valueType.size
		valAlign = mapTypeAlign(valueType)
	}

	keyStride := mapAlignUp(keySize, keyAlign)
	valStride := mapAlignUp(valSize, valAlign)
	keyOff := mapAlignUp(unsafe.Sizeof(mapBucketHdr{}), keyAlign)
	valOff := mapAlignUp(keyOff+mapBucketSlots*keyStride, valAlign)
	bucketSize := mapAlignUp(valOff+mapBucketSlots*valStride, 8)

	st.numBuckets = numBuckets
	st.bucketMask = numBuckets - 1
	st.capacity = int(numBuckets) * mapLoadFactor
	st.bucketSize = bucketSize
	st.keyOff = keyOff
	st.valOff = valOff
	st.keyStride = keyStride
	st.valStride = valStride
	st.keySize = keySize
	st.valSize = valSize
	st.keyFast = mapClassifyKey(keyType)
	st.keyHasPtrs = typeHasPointers(keyType)
	st.valHasPtrs = typeHasPointers(valueType)
}

func mapBucketCountForHint(capacity int) uint32 {
	if capacity <= 0 {
		return minMapBuckets
	}
	need := (capacity + mapLoadFactor - 1) / mapLoadFactor
	n := uint32(nextPow2(need))
	if n < minMapBuckets {
		n = minMapBuckets
	}
	return n
}

func (st *mapState) allocChunk(bytes uintptr) unsafe.Pointer {
	if !st.manual {
		if !st.keyHasPtrs && !st.valHasPtrs {
			return allocNoscan(bytes)
		}
		return alloc(bytes)
	}
	raw := cCalloc(1, bytes)
	if raw == nil {
		abort()
	}
	nodeRaw := cCalloc(1, unsafe.Sizeof(mapManualChunk{}))
	if nodeRaw == nil {
		abort()
	}
	node := (*mapManualChunk)(nodeRaw)
	node.ptr = raw
	if st.manualHasPtr {
		node.root = gcAddRootRange(uintptr(raw), bytes)
	}
	node.next = st.manualChunks
	st.manualChunks = node
	return raw
}

func (st *mapState) freeAllManualChunks() {
	for cur := st.manualChunks; cur != nil; {
		next := cur.next
		if cur.root != nil {
			gcRemoveRootRange(cur.root)
		}
		if cur.ptr != nil {
			cFree(cur.ptr)
		}
		cFree(unsafe.Pointer(cur))
		cur = next
	}
	st.manualChunks = nil
}

//go:inline
func (st *mapState) bucketAt(idx uint32) *mapBucketHdr {
	return (*mapBucketHdr)(unsafe.Add(st.buckets, uintptr(idx)*st.bucketSize))
}

//go:inline
func (st *mapState) keySlot(b *mapBucketHdr, slot uintptr) unsafe.Pointer {
	return unsafe.Add(unsafe.Pointer(b), st.keyOff+slot*st.keyStride)
}

//go:inline
func (st *mapState) valSlot(b *mapBucketHdr, slot uintptr) unsafe.Pointer {
	if st.valSize == 0 {
		return unsafe.Pointer(&zerobase)
	}
	return unsafe.Add(unsafe.Pointer(b), st.valOff+slot*st.valStride)
}

//go:inline
func mapHash32(v uint32) uint32 {
	h := v ^ 0x9e3779b9
	h ^= h >> 16
	h *= 0x85ebca6b
	h ^= h >> 13
	h *= 0xc2b2ae35
	h ^= h >> 16
	return h
}

//go:inline
func mapTopHash32(h uint32) uint8 {
	top := uint8(h >> 24)
	if top < mapTopMin {
		top += mapTopMin
	}
	return top
}

//go:inline
func mapTopHash(h uint64) uint8 {
	top := uint8(h >> 56)
	if top < mapTopMin {
		top += mapTopMin
	}
	return top
}

//go:inline
func mapHashFast(st *mapState, key unsafe.Pointer, keyType *_type) uint64 {
	switch st.keyFast {
	case mapKeyFast4:
		h32 := mapHash32(*(*uint32)(key))
		return (uint64(h32) << 32) | uint64(h32)
	case mapKeyFast8:
		v := *(*uint64)(key)
		h := (v ^ 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9
		h ^= h >> 31
		return h
	case mapKeyFast1:
		h32 := mapHash32(uint32(*(*uint8)(key)))
		return (uint64(h32) << 32) | uint64(h32)
	case mapKeyFast2:
		h32 := mapHash32(uint32(*(*uint16)(key)))
		return (uint64(h32) << 32) | uint64(h32)
	case mapKeyFastStr:
		s := (*_string)(key)
		return fnvAdd(fnvBasis, s.array, uintptr(s.len))
	default:
		return mapKeyHash(key, keyType)
	}
}

//go:inline
func mapKeyEqualFast(st *mapState, a, b unsafe.Pointer, keyType *_type) bool {
	switch st.keyFast {
	case mapKeyFast4:
		return *(*uint32)(a) == *(*uint32)(b)
	case mapKeyFast8:
		return *(*uint64)(a) == *(*uint64)(b)
	case mapKeyFast1:
		return *(*uint8)(a) == *(*uint8)(b)
	case mapKeyFast2:
		return *(*uint16)(a) == *(*uint16)(b)
	case mapKeyFastStr:
		sa := (*_string)(a)
		sb := (*_string)(b)
		if sa.len != sb.len {
			return false
		}
		if sa.len == 0 || sa.array == sb.array {
			return true
		}
		return memcmp(sa.array, sb.array, uintptr(sa.len)) == 0
	default:
		return fieldEqual(keyType, a, b)
	}
}

func mapMakeManual(keyType, valueType *_type, capacity int, hasPtrs bool) _map {
	numBuckets := mapBucketCountForHint(capacity)
	rawState := cCalloc(1, unsafe.Sizeof(mapState{}))
	if rawState == nil {
		abort()
	}
	st := (*mapState)(rawState)
	st.manual = true
	st.manualHasPtr = hasPtrs
	mapInitLayout(st, keyType, valueType, numBuckets)
	st.buckets = st.allocChunk(uintptr(numBuckets) * st.bucketSize)

	return _map{
		state:     st,
		keyType:   keyType,
		valueType: valueType,
	}
}

func mapFreeManual(m _map) {
	if m.state == nil {
		return
	}
	if !m.state.manual {
		panic(plainError("mem.FreeMap: map was not allocated by mem.MakeMap"))
	}
	m.state.freeAllManualChunks()
	m.state.buckets = nil
	m.state.manual = false
	cFree(unsafe.Pointer(m.state))
}

func mapMake(keyType, valueType *_type, capacity int) _map {
	numBuckets := mapBucketCountForHint(capacity)
	st := &mapState{}
	mapInitLayout(st, keyType, valueType, numBuckets)
	st.buckets = st.allocChunk(uintptr(numBuckets) * st.bucketSize)

	return _map{
		state:     st,
		keyType:   keyType,
		valueType: valueType,
	}
}

func mapClear(m _map) {
	st := m.state
	if st == nil || st.buckets == nil {
		return
	}

	if st.manual {
		st.freeAllManualChunks()
		st.buckets = st.allocChunk(uintptr(st.numBuckets) * st.bucketSize)
		st.size = 0
		st.clearGen++
		return
	}

	// Zero all primary buckets in place and drop any overflow chains.
	memset(st.buckets, 0, uintptr(st.numBuckets)*st.bucketSize)
	st.size = 0
	st.clearGen++
}

func mapLen(m _map) int {
	if m.state == nil {
		return 0
	}
	return m.state.size
}

// mapAddr returns a pointer to the value slot for the given key.
// If the key doesn't exist, it allocates a new entry with a zero value.
// The compiler uses this for both reads (m[k]) and writes (m[k] = v).
//
//go:export mapAddr runtime.mapAddr
func mapAddr(m _map, key unsafe.Pointer) unsafe.Pointer {
	st := m.state
	if st == nil {
		panic(plainError("assignment to entry in nil map"))
	}

	h := mapHashFast(st, key, m.keyType)
	top := mapTopHash(h)
	b := st.bucketAt(uint32(h) & st.bucketMask)

	var emptyB *mapBucketHdr
	var emptySlot uintptr
	var lastB *mapBucketHdr

	for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
		lastB = b
		for i := uintptr(0); i < mapBucketSlots; i++ {
			th := b.tophash[i]
			if th == mapTopEmpty {
				if emptyB == nil {
					emptyB = b
					emptySlot = i
				}
				continue
			}
			if th == top && mapKeyEqualFast(st, st.keySlot(b, i), key, m.keyType) {
				return st.valSlot(b, i)
			}
		}
	}

	// Key not present: grow if adding it would exceed the load factor.
	if st.size+1 > st.capacity {
		mapResize(m)
		// Re-probe in the resized table for the first empty slot.
		b = st.bucketAt(uint32(h) & st.bucketMask)
		emptyB = nil
		lastB = nil
		for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
			lastB = b
			for i := uintptr(0); i < mapBucketSlots; i++ {
				if b.tophash[i] == mapTopEmpty {
					emptyB = b
					emptySlot = i
					break
				}
			}
			if emptyB != nil {
				break
			}
		}
	}

	if emptyB == nil {
		ov := (*mapBucketHdr)(st.allocChunk(st.bucketSize))
		if !st.manual {
			gcWriteBarrierPtr(&lastB.overflow, unsafe.Pointer(ov))
		} else {
			lastB.overflow = unsafe.Pointer(ov)
		}
		emptyB = ov
		emptySlot = 0
	}

	emptyB.tophash[emptySlot] = top
	if st.keySize > 0 {
		chanCopyElem(st.keySlot(emptyB, emptySlot), key, st.keySize, st.keyHasPtrs && !st.manual)
	}
	valPtr := st.valSlot(emptyB, emptySlot)
	if st.valSize > 0 {
		chanZeroFast(valPtr, st.valSize)
	}
	st.size++
	return valPtr
}

func mapResize(m _map) {
	st := m.state
	oldBuckets := st.buckets
	oldNum := st.numBuckets
	oldChunks := st.manualChunks

	newNum := oldNum * 2
	if newNum < minMapBuckets {
		newNum = minMapBuckets
	}
	newMask := newNum - 1

	// Detach old manual chunks before allocating new ones so we can free the
	// old table after rehashing.
	if st.manual {
		st.manualChunks = nil
	}
	newBuckets := st.allocChunk(uintptr(newNum) * st.bucketSize)

	st.buckets = newBuckets
	st.numBuckets = newNum
	st.bucketMask = newMask
	st.capacity = int(newNum) * mapLoadFactor

	for bi := uint32(0); bi < oldNum; bi++ {
		ob := (*mapBucketHdr)(unsafe.Add(oldBuckets, uintptr(bi)*st.bucketSize))
		for ; ob != nil; ob = (*mapBucketHdr)(ob.overflow) {
			for i := uintptr(0); i < mapBucketSlots; i++ {
				th := ob.tophash[i]
				if th == mapTopEmpty {
					continue
				}
				kPtr := st.keySlot(ob, i)
				vPtr := st.valSlot(ob, i)
				h := mapHashFast(st, kPtr, m.keyType)
				dst := st.bucketAt(uint32(h) & newMask)

				var placed bool
				var lastDst *mapBucketHdr
				for ; dst != nil; dst = (*mapBucketHdr)(dst.overflow) {
					lastDst = dst
					for j := uintptr(0); j < mapBucketSlots; j++ {
						if dst.tophash[j] == mapTopEmpty {
							dst.tophash[j] = th
							if st.keySize > 0 {
								chanCopyElem(st.keySlot(dst, j), kPtr, st.keySize, st.keyHasPtrs && !st.manual)
							}
							if st.valSize > 0 {
								chanCopyElem(st.valSlot(dst, j), vPtr, st.valSize, st.valHasPtrs && !st.manual)
							}
							placed = true
							break
						}
					}
					if placed {
						break
					}
				}
				if !placed {
					ov := (*mapBucketHdr)(st.allocChunk(st.bucketSize))
					if !st.manual {
						gcWriteBarrierPtr(&lastDst.overflow, unsafe.Pointer(ov))
					} else {
						lastDst.overflow = unsafe.Pointer(ov)
					}
					ov.tophash[0] = th
					if st.keySize > 0 {
						chanCopyElem(st.keySlot(ov, 0), kPtr, st.keySize, st.keyHasPtrs && !st.manual)
					}
					if st.valSize > 0 {
						chanCopyElem(st.valSlot(ov, 0), vPtr, st.valSize, st.valHasPtrs && !st.manual)
					}
				}
			}
		}
	}

	if st.manual {
		for cur := oldChunks; cur != nil; {
			next := cur.next
			if cur.root != nil {
				gcRemoveRootRange(cur.root)
			}
			if cur.ptr != nil {
				cFree(cur.ptr)
			}
			cFree(unsafe.Pointer(cur))
			cur = next
		}
	}
}

func mapDelete(m _map, key unsafe.Pointer) {
	st := m.state
	if st == nil || st.buckets == nil || st.size == 0 {
		if m.keyType != nil && (st == nil || st.keyFast == mapKeyGeneric) {
			_ = mapKeyHash(key, m.keyType)
		}
		return
	}

	h := mapHashFast(st, key, m.keyType)
	top := mapTopHash(h)
	b := st.bucketAt(uint32(h) & st.bucketMask)

	for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
		for i := uintptr(0); i < mapBucketSlots; i++ {
			if b.tophash[i] == top && mapKeyEqualFast(st, st.keySlot(b, i), key, m.keyType) {
				b.tophash[i] = mapTopEmpty
				if st.keySize > 0 {
					chanZeroFast(st.keySlot(b, i), st.keySize)
				}
				if st.valSize > 0 {
					chanZeroFast(st.valSlot(b, i), st.valSize)
				}
				st.size--
				return
			}
		}
	}
}

// mapLookup performs a lookup with the comma-ok idiom: v, ok := m[k]
// Returns a pointer to the value and true if the key exists, or nil and false if not.
// Unlike mapAddr, this does NOT allocate a new entry if the key is missing.
//
//go:export mapLookup runtime.mapLookup
func mapLookup(m _map, key unsafe.Pointer) (unsafe.Pointer, bool) {
	st := m.state
	if st == nil || st.buckets == nil || st.size == 0 {
		if m.keyType != nil && (st == nil || st.keyFast == mapKeyGeneric) {
			_ = mapKeyHash(key, m.keyType)
		}
		return nil, false
	}

	h := mapHashFast(st, key, m.keyType)
	top := mapTopHash(h)
	b := st.bucketAt(uint32(h) & st.bucketMask)

	for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
		for i := uintptr(0); i < mapBucketSlots; i++ {
			if b.tophash[i] == top && mapKeyEqualFast(st, st.keySlot(b, i), key, m.keyType) {
				return st.valSlot(b, i), true
			}
		}
	}
	return nil, false
}

// mapLookupFast32 is a specialized comma-ok lookup for 4-byte integer/pointer
// keys passed by value in a register (no stack spill or type-kind dispatch).
//
//go:export mapLookupFast32 runtime.mapLookupFast32
func mapLookupFast32(m _map, key uint32) (unsafe.Pointer, bool) {
	st := m.state
	if st == nil || st.buckets == nil || st.size == 0 {
		return nil, false
	}

	h := mapHash32(key)
	top := mapTopHash32(h)
	b := st.bucketAt(h & st.bucketMask)
	keyOff := st.keyOff

	for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
		keys := (*[mapBucketSlots]uint32)(unsafe.Add(unsafe.Pointer(b), keyOff))
		for i := uintptr(0); i < mapBucketSlots; i++ {
			if b.tophash[i] == top && keys[i] == key {
				return st.valSlot(b, i), true
			}
		}
	}
	return nil, false
}

// mapAddrFast32 is a specialized insert/lookup for 4-byte integer/pointer keys
// passed by value in a register.
//
//go:export mapAddrFast32 runtime.mapAddrFast32
func mapAddrFast32(m _map, key uint32) unsafe.Pointer {
	st := m.state
	if st == nil {
		panic(plainError("assignment to entry in nil map"))
	}

	h := mapHash32(key)
	top := mapTopHash32(h)
	b := st.bucketAt(h & st.bucketMask)
	keyOff := st.keyOff

	var emptyB *mapBucketHdr
	var emptySlot uintptr
	var lastB *mapBucketHdr

	for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
		lastB = b
		keys := (*[mapBucketSlots]uint32)(unsafe.Add(unsafe.Pointer(b), keyOff))
		for i := uintptr(0); i < mapBucketSlots; i++ {
			th := b.tophash[i]
			if th == mapTopEmpty {
				if emptyB == nil {
					emptyB = b
					emptySlot = i
				}
				continue
			}
			if th == top && keys[i] == key {
				return st.valSlot(b, i)
			}
		}
	}

	if st.size+1 > st.capacity {
		mapResize(m)
		b = st.bucketAt(h & st.bucketMask)
		emptyB = nil
		lastB = nil
		for ; b != nil; b = (*mapBucketHdr)(b.overflow) {
			lastB = b
			for i := uintptr(0); i < mapBucketSlots; i++ {
				if b.tophash[i] == mapTopEmpty {
					emptyB = b
					emptySlot = i
					break
				}
			}
			if emptyB != nil {
				break
			}
		}
	}

	if emptyB == nil {
		ov := (*mapBucketHdr)(st.allocChunk(st.bucketSize))
		if !st.manual {
			gcWriteBarrierPtr(&lastB.overflow, unsafe.Pointer(ov))
		} else {
			lastB.overflow = unsafe.Pointer(ov)
		}
		emptyB = ov
		emptySlot = 0
	}

	emptyB.tophash[emptySlot] = top
	kSlot := (*uint32)(unsafe.Add(unsafe.Pointer(emptyB), keyOff+emptySlot*4))
	if st.keyHasPtrs && !st.manual {
		gcWriteBarrier((*uintptr)(unsafe.Pointer(kSlot)), uintptr(key))
	} else {
		*kSlot = key
	}
	valPtr := st.valSlot(emptyB, emptySlot)
	if st.valSize > 0 {
		chanZeroFast(valPtr, st.valSize)
	}
	st.size++
	return valPtr
}

// mapKeyHash hashes the map key stored at K, of type T, such that equal keys
// (as compared by fieldEqual) have equal hashes.
func mapKeyHash(K unsafe.Pointer, T *_type) uint64 {
	return keyHash(fnvBasis, K, T, T)
}

// keyHash folds the value of type T stored at p into hash h.
func keyHash(h uint64, p unsafe.Pointer, T *_type, rootT *_type) uint64 {
	switch T.kind {
	case String:
		s := (*_string)(p)
		return fnvAdd(h, s.array, uintptr(s.len))
	case Float32:
		if *(*float32)(p) == 0 {
			// +0 and -0 are equal keys.
			return fnvByte(h, 0)
		}
	case Float64:
		if *(*float64)(p) == 0 {
			return fnvByte(h, 0)
		}
	case Complex64:
		c := (*[2]float32)(p)
		h = keyHash(h, unsafe.Pointer(&c[0]), floatType32(), rootT)
		return keyHash(h, unsafe.Pointer(&c[1]), floatType32(), rootT)
	case Complex128:
		c := (*[2]float64)(p)
		h = keyHash(h, unsafe.Pointer(&c[0]), floatType64(), rootT)
		return keyHash(h, unsafe.Pointer(&c[1]), floatType64(), rootT)
	case Chan:
		// Channels are equal if they share state.
		state := (*_channel)(p).state
		return fnvAdd(h, unsafe.Pointer(&state), unsafe.Sizeof(state))
	case Interface:
		// Hash the dynamic value. Non-empty interfaces hold *_itab in slot 1,
		// so normalize to the concrete *_type first so values of different
		// interface types holding the same concrete value hash identically.
		i := ifaceSlotToEface(T, p)
		if i.valueT == nil {
			return fnvByte(h, 0)
		}
		if i.valueT.isDirect() {
			v := i.value
			return keyHash(h, unsafe.Pointer(&v), i.valueT, i.valueT)
		}
		return keyHash(h, i.value, i.valueT, i.valueT)
	case Array:
		ad := arrayTypeData(T)
		for i := uintptr(0); i < uintptr(ad.length); i++ {
			h = keyHash(h, unsafe.Add(p, i*ad.elementType.size), ad.elementType, rootT)
		}
		return h
	case Struct:
		// Hash field by field, skipping padding and blank fields.
		sd := structTypeData(T)
		for i := range sd.fields() {
			f := &sd.fields()[i]
			if f.fieldName() == "_" {
				continue
			}
			h = keyHash(h, unsafe.Add(p, f.offset), f.dataType, rootT)
		}
		return h
	case Map, Slice, kindFunc:
		panic(errorString("hash of unhashable type " + runtimeTypeName(rootT)))
	}
	return fnvAdd(h, p, T.size)
}

var float32Type = _type{size: 4, kind: Float32}
var float64Type = _type{size: 8, kind: Float64}

func floatType32() *_type { return &float32Type }
func floatType64() *_type { return &float64Type }

type _mapIterator struct {
	m          _map
	buckets    unsafe.Pointer
	numBuckets uint32
	clearGen   uint32
	bucketIdx  uint32
	curBucket  *mapBucketHdr
	slotIdx    uint8
}

func mapRangeInit(m _map) _mapIterator {
	var it _mapIterator
	it.m = m
	st := m.state
	if st != nil && st.buckets != nil && st.size > 0 {
		it.buckets = st.buckets
		it.numBuckets = st.numBuckets
		it.clearGen = st.clearGen
		it.bucketIdx = 0
		it.curBucket = (*mapBucketHdr)(st.buckets)
		it.slotIdx = 0
	}
	return it
}

func mapRange(it *_mapIterator) (unsafe.Pointer, unsafe.Pointer, bool) {
	st := it.m.state
	if st == nil || it.buckets == nil || it.clearGen != st.clearGen {
		it.curBucket = nil
		return nil, nil, false
	}

	grew := it.buckets != st.buckets
	for it.curBucket != nil {
		b := it.curBucket
		for it.slotIdx < mapBucketSlots {
			i := uintptr(it.slotIdx)
			it.slotIdx++
			if b.tophash[i] == mapTopEmpty {
				continue
			}
			kPtr := st.keySlot(b, i)
			if grew {
				// Map grew during iteration: check whether this key is still
				// live and return its current value pointer.
				if liveVal, ok := mapLookup(it.m, kPtr); ok {
					return kPtr, liveVal, true
				}
				// NaN keys never match mapLookup, so yield them once if the
				// snapshot bucket still had them.
				if !mapKeyEqualFast(st, kPtr, kPtr, it.m.keyType) {
					return kPtr, st.valSlot(b, i), true
				}
				continue
			}
			return kPtr, st.valSlot(b, i), true
		}

		// Advance to overflow bucket or next primary bucket.
		if b.overflow != nil {
			it.curBucket = (*mapBucketHdr)(b.overflow)
			it.slotIdx = 0
			continue
		}
		it.bucketIdx++
		if it.bucketIdx >= it.numBuckets {
			it.curBucket = nil
			break
		}
		it.curBucket = (*mapBucketHdr)(unsafe.Add(it.buckets, uintptr(it.bucketIdx)*st.bucketSize))
		it.slotIdx = 0
	}
	return nil, nil, false
}

//go:inline
func mapIsNil(m _map) bool {
	return m.state == nil
}

func nextPow2(n int) int {
	if n <= 1 {
		return 1
	}
	n--
	n |= n >> 1
	n |= n >> 2
	n |= n >> 4
	n |= n >> 8
	n |= n >> 16
	return n + 1
}
