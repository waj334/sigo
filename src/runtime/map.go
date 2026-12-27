package runtime

// Map Runtime Implementation
//
// This implementation provides pointer-based map access semantics:
//
// - mapAddr(m, key) -> *value
//   Returns a pointer to the value slot for the given key.
//   If the key doesn't exist, allocates a new entry with zero value.
//   Used by compiler for both reads (v := m[k]) and writes (m[k] = v).
//
// - mapLookup(m, key) -> (*value, bool)
//   Returns pointer to value and true if key exists, nil and false otherwise.
//   Does NOT allocate if key is missing.
//   Used by compiler for comma-ok idiom (v, ok := m[k]).
//
// The compiler generates:
//   m[k] = v    →  *mapAddr(m, &k) = v
//   v := m[k]   →  v := *mapAddr(m, &k)
//   v, ok := m[k] → vPtr, ok := mapLookup(m, &k); v := *vPtr (if ok)

import "unsafe"

const (
	loadFactor = 4
	minBuckets = 8 // Must be of n^2
)

type _map struct {
	state     *mapState
	keyType   *_type
	valueType *_type
}

type mapState struct {
	size     int
	capacity int
	clearGen uint32
	data     []*mapEntry
	manual   bool
	hasPtrs  bool
}

type mapEntry struct {
	hash    uint64
	key     unsafe.Pointer
	value   unsafe.Pointer
	next    *mapEntry
	root    unsafe.Pointer
	deleted bool
}

func mapManualAllocBuckets(numBuckets int) []*mapEntry {
	raw := cCalloc(uintptr(numBuckets), unsafe.Sizeof((*mapEntry)(nil)))
	if raw == nil {
		abort()
	}
	return unsafe.Slice((**mapEntry)(raw), numBuckets)
}

func mapManualFreeEntry(m _map, e *mapEntry) {
	if e == nil {
		return
	}
	if e.root != nil {
		gcRemoveRootRange(e.root)
		e.root = nil
	}
	keySize := uintptr(m.keyType.size)
	valSize := uintptr(m.valueType.size)
	if keySize > 0 || valSize > 0 {
		cFree(e.key)
	}
	cFree(unsafe.Pointer(e))
}

func mapMakeManual(keyType, valueType *_type, capacity int, hasPtrs bool) _map {
	numBuckets := nextPow2(capacity)
	if numBuckets < minBuckets {
		numBuckets = minBuckets
	}

	rawState := cCalloc(1, unsafe.Sizeof(mapState{}))
	if rawState == nil {
		abort()
	}
	st := (*mapState)(rawState)
	st.data = mapManualAllocBuckets(numBuckets)
	st.capacity = numBuckets * loadFactor
	st.manual = true
	st.hasPtrs = hasPtrs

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
	for _, b := range m.state.data {
		for e := b; e != nil; {
			next := e.next
			mapManualFreeEntry(m, e)
			e = next
		}
	}
	if len(m.state.data) > 0 {
		cFree(unsafe.Pointer(unsafe.SliceData(m.state.data)))
	}
	m.state.data = nil
	m.state.manual = false
	cFree(unsafe.Pointer(m.state))
}

func mapMake(keyType, valueType *_type, capacity int) _map {
	numBuckets := nextPow2(capacity)
	if numBuckets < minBuckets {
		numBuckets = minBuckets
	}

	initialBuckets := make([]*mapEntry, numBuckets)
	initialCapacity := numBuckets * loadFactor

	m := _map{
		state: &mapState{
			data:     initialBuckets,
			size:     0,
			capacity: initialCapacity,
		},
		keyType:   keyType,
		valueType: valueType,
	}
	return m
}

func mapClear(m _map) {
	if m.state == nil || m.state.data == nil {
		return
	}

	if m.state.manual {
		for _, b := range m.state.data {
			for e := b; e != nil; {
				next := e.next
				mapManualFreeEntry(m, e)
				e = next
			}
		}
		if len(m.state.data) > 0 {
			cFree(unsafe.Pointer(unsafe.SliceData(m.state.data)))
		}
		numBuckets := nextPow2(m.state.capacity / loadFactor)
		if numBuckets < minBuckets {
			numBuckets = minBuckets
		}
		m.state.data = mapManualAllocBuckets(numBuckets)
		m.state.size = 0
		m.state.clearGen++
		return
	}

	for _, b := range m.state.data {
		for e := b; e != nil; e = e.next {
			e.deleted = true
		}
	}

	numBuckets := nextPow2(m.state.capacity / loadFactor)
	if numBuckets < minBuckets {
		numBuckets = minBuckets
	}

	m.state.data = make([]*mapEntry, numBuckets)
	m.state.size = 0
	m.state.clearGen++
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
	if m.state == nil {
		panic(plainError("assignment to entry in nil map"))
	}

	// Perform key lookup
	if entry := _mapLookup(m, key); entry != nil {
		// Key exists, return pointer to value slot
		return entry.value
	}

	// Key doesn't exist - allocate a new entry
	// Resize if necessary
	if m.state.size+1 > m.state.capacity {
		mapResize(m)
	}

	// Calculate hash of the key
	keyHash := mapKeyHash(key, m.keyType)

	// Locate bucket to place value into
	bucketIdx := keyHash % uint64(len(m.state.data))
	bucket := m.state.data[bucketIdx]

	// Insert a new entry into the hash map
	var entry *mapEntry
	if m.state.manual {
		rawEntry := cCalloc(1, unsafe.Sizeof(mapEntry{}))
		if rawEntry == nil {
			abort()
		}
		entry = (*mapEntry)(rawEntry)
		entry.hash = keyHash
		entry.next = bucket

		keySize := uintptr(m.keyType.size)
		valSize := uintptr(m.valueType.size)
		valOff := (keySize + 7) &^ 7
		kvTotal := valOff + valSize
		if kvTotal > 0 {
			kvRaw := cCalloc(1, kvTotal)
			if kvRaw == nil {
				abort()
			}
			entry.key = kvRaw
			entry.value = unsafe.Add(kvRaw, valOff)
			if m.state.hasPtrs {
				entry.root = gcAddRootRange(uintptr(kvRaw), kvTotal)
			}
		} else {
			entry.key = unsafe.Pointer(&zerobase)
			entry.value = unsafe.Pointer(&zerobase)
		}
	} else {
		entry = &mapEntry{
			hash:  keyHash,
			key:   alloc(uintptr(m.keyType.size)),
			value: alloc(uintptr(m.valueType.size)),
			next:  bucket,
		}
	}

	// Copy the key (value starts as zero from alloc)
	memcpy(entry.key, key, uintptr(m.keyType.size))

	// Update the head of the bucket
	m.state.data[bucketIdx] = entry

	// Increase the size of the map
	m.state.size++

	// Return pointer to the value slot
	return entry.value
}

func mapResize(m _map) {
	// double the number of buckets
	oldBuckets := m.state.data
	if m.state.manual {
		newBuckets := mapManualAllocBuckets(2 * len(oldBuckets))
		for _, entry := range oldBuckets {
			for entry != nil {
				next := entry.next
				if !entry.deleted {
					bucketIdx := entry.hash % uint64(len(newBuckets))
					entry.next = newBuckets[bucketIdx]
					newBuckets[bucketIdx] = entry
				} else {
					mapManualFreeEntry(m, entry)
				}
				entry = next
			}
		}
		if len(oldBuckets) > 0 {
			cFree(unsafe.Pointer(unsafe.SliceData(oldBuckets)))
		}
		m.state.data = newBuckets
		m.state.capacity = len(newBuckets) * loadFactor
		return
	}

	newBuckets := make([]*mapEntry, 2*len(oldBuckets))

	// rehash the entries, preserving entry.hash!
	for _, entry := range oldBuckets {
		for entry != nil {
			next := entry.next
			if !entry.deleted {
				bucketIdx := entry.hash % uint64(len(newBuckets))
				newBuckets[bucketIdx] = &mapEntry{
					hash:  entry.hash,
					key:   entry.key,
					value: entry.value,
					next:  newBuckets[bucketIdx],
				}
			}
			entry = next
		}
	}

	// replace the old bucket slice with the new one
	m.state.data = newBuckets
	m.state.capacity = len(newBuckets) * loadFactor
}

func mapDelete(m _map, key unsafe.Pointer) {
	if m.state == nil || len(m.state.data) == 0 {
		// Deleting from a nil map is a no-op.
		return
	}

	// Calculate hash of the key
	keyHash := mapKeyHash(key, m.keyType)

	// Locate bucket to place value into
	bucketIdx := keyHash % uint64(len(m.state.data))
	bucket := &m.state.data[bucketIdx]

	// Perform key lookup
	var last *mapEntry
	for entry := *bucket; entry != nil; entry = entry.next {
		if entry.hash == keyHash && fieldEqual(m.keyType, entry.key, key) {
			entry.deleted = true
			if entry == *bucket {
				*bucket = entry.next
			} else {
				last.next = entry.next
			}
			m.state.size--
			if m.state.manual {
				mapManualFreeEntry(m, entry)
			}
			return
		}
		last = entry
	}
}

// mapLookup performs a lookup with the comma-ok idiom: v, ok := m[k]
// Returns a pointer to the value and true if the key exists, or nil and false if not.
// Unlike mapAddr, this does NOT allocate a new entry if the key is missing.
//
//go:export mapLookup runtime.mapLookup
func mapLookup(m _map, key unsafe.Pointer) (unsafe.Pointer, bool) {
	if entry := _mapLookup(m, key); entry != nil {
		// Return the pointer to the value slot (not a copy of the value)
		return entry.value, true
	}
	return nil, false
}

func _mapLookup(m _map, K unsafe.Pointer) *mapEntry {
	if m.state == nil || len(m.state.data) == 0 {
		// Lookups in a nil map find nothing.
		return nil
	}
	keyHash := mapKeyHash(K, m.keyType)
	bucketIdx := keyHash % uint64(len(m.state.data))
	bucket := m.state.data[bucketIdx]

	for entry := bucket; entry != nil; entry = entry.next {
		// Compare the keys too, in case of a hash collision.
		if !entry.deleted && entry.hash == keyHash && fieldEqual(m.keyType, entry.key, K) {
			return entry
		}
	}
	return nil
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
	m        _map
	buckets  []*mapEntry
	clearGen uint32
	bucket   int
	entry    *mapEntry
}

func mapRangeInit(m _map) _mapIterator {
	var it _mapIterator
	it.m = m
	if m.state != nil {
		it.buckets = m.state.data
		it.clearGen = m.state.clearGen
		mapRangeNext(&it)
	}
	return it
}

func mapRangeNext(it *_mapIterator) {
	if it.m.state == nil || it.clearGen != it.m.state.clearGen {
		it.entry = nil
		return
	}

	for ; it.bucket < len(it.buckets); it.bucket++ {
		for e := it.buckets[it.bucket]; e != nil; e = e.next {
			if !e.deleted {
				it.entry = e
				return
			}
		}
	}
	it.entry = nil
}

func mapRange(it *_mapIterator) (unsafe.Pointer, unsafe.Pointer, bool) {
	if it.m.state == nil || it.clearGen != it.m.state.clearGen {
		it.entry = nil
		return nil, nil, false
	}
	for it.entry != nil && it.entry.deleted {
		it.entry = it.entry.next
		if it.entry == nil {
			it.bucket++
			mapRangeNext(it)
		}
	}
	if it.entry == nil {
		return nil, nil, false
	}
	k := it.entry.key
	v := it.entry.value
	it.entry = it.entry.next
	if it.entry == nil {
		it.bucket++
		mapRangeNext(it)
	}
	return k, v, true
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
