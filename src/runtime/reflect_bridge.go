package runtime

import "unsafe"

//sigo:export reflect_alloc runtime.reflect_alloc
func reflect_alloc(size uintptr) unsafe.Pointer {
	return alloc(size)
}

//sigo:export reflect_memmove runtime.reflect_memmove
func reflect_memmove(dst, src unsafe.Pointer, n uintptr) {
	if n > 0 {
		memmove(dst, src, n)
	}
}

//sigo:export reflect_memzero runtime.reflect_memzero
func reflect_memzero(dst unsafe.Pointer, n uintptr) {
	if n > 0 {
		memset(dst, 0, n)
	}
}

//sigo:export reflect_mapMake runtime.reflect_mapMake
func reflect_mapMake(keyType, valType unsafe.Pointer, capacity int) unsafe.Pointer {
	m := mapMake((*_type)(keyType), (*_type)(valType), capacity)
	p := (*_map)(alloc(unsafe.Sizeof(_map{})))
	*p = m
	return unsafe.Pointer(p)
}

//sigo:export reflect_mapLen runtime.reflect_mapLen
func reflect_mapLen(m unsafe.Pointer) int {
	if m == nil {
		return 0
	}
	return mapLen(*(*_map)(m))
}

//sigo:export reflect_mapLookup runtime.reflect_mapLookup
func reflect_mapLookup(m, key unsafe.Pointer) (unsafe.Pointer, bool) {
	if m == nil {
		return nil, false
	}
	return mapLookup(*(*_map)(m), key)
}

//sigo:export reflect_mapAssign runtime.reflect_mapAssign
func reflect_mapAssign(m, key, val unsafe.Pointer) {
	if m == nil {
		panic(plainError("assignment to entry in nil map"))
	}
	mp := *(*_map)(m)
	dst := mapAddr(mp, key)
	if mp.valueType != nil && mp.valueType.size > 0 {
		memcpy(dst, val, mp.valueType.size)
	}
}

//sigo:export reflect_mapDelete runtime.reflect_mapDelete
func reflect_mapDelete(m, key unsafe.Pointer) {
	if m == nil {
		return
	}
	mapDelete(*(*_map)(m), key)
}

//sigo:export reflect_mapClear runtime.reflect_mapClear
func reflect_mapClear(m unsafe.Pointer) {
	if m == nil {
		return
	}
	mapClear(*(*_map)(m))
}

//sigo:export reflect_mapIterInit runtime.reflect_mapIterInit
func reflect_mapIterInit(m unsafe.Pointer) unsafe.Pointer {
	var mp _map
	if m != nil {
		mp = *(*_map)(m)
	}
	it := mapRangeInit(mp)
	p := (*_mapIterator)(alloc(unsafe.Sizeof(_mapIterator{})))
	*p = it
	return unsafe.Pointer(p)
}

//sigo:export reflect_mapIterNext runtime.reflect_mapIterNext
func reflect_mapIterNext(it unsafe.Pointer) (unsafe.Pointer, unsafe.Pointer, bool) {
	if it == nil {
		return nil, nil, false
	}
	return mapRange((*_mapIterator)(it))
}

//sigo:export reflect_chanMake runtime.reflect_chanMake
func reflect_chanMake(chanType unsafe.Pointer, capacity int) unsafe.Pointer {
	ch := channelMake((*_type)(chanType), capacity)
	p := (*_channel)(alloc(unsafe.Sizeof(_channel{})))
	*p = ch
	return unsafe.Pointer(p)
}

//sigo:export reflect_chanLen runtime.reflect_chanLen
func reflect_chanLen(ch unsafe.Pointer) int {
	if ch == nil {
		return 0
	}
	return channelLen(*(*_channel)(ch))
}

//sigo:export reflect_chanCap runtime.reflect_chanCap
func reflect_chanCap(ch unsafe.Pointer) int {
	if ch == nil {
		return 0
	}
	return channelCap(*(*_channel)(ch))
}

//sigo:export reflect_chanSend runtime.reflect_chanSend
func reflect_chanSend(ch, val unsafe.Pointer) {
	if ch == nil {
		for {
			gosched()
		}
	}
	channelSend(*(*_channel)(ch), val)
}

//sigo:export reflect_chanRecv runtime.reflect_chanRecv
func reflect_chanRecv(ch unsafe.Pointer, block bool) (unsafe.Pointer, bool) {
	if ch == nil {
		if !block {
			return nil, false
		}
		for {
			gosched()
		}
	}
	return channelReceiveReflect(*(*_channel)(ch), block)
}

//sigo:export reflect_chanClose runtime.reflect_chanClose
func reflect_chanClose(ch unsafe.Pointer) {
	if ch == nil {
		panic(plainError("close of nil channel"))
	}
	channelClose(*(*_channel)(ch))
}

//sigo:export reflect_implements runtime.reflect_implements
func reflect_implements(valT, ifaceT unsafe.Pointer) bool {
	if valT == nil || ifaceT == nil {
		return false
	}
	return interfaceIsAssignable((*_type)(valT), (*_type)(ifaceT)) == nil
}

//sigo:export reflect_itabLookup runtime.reflect_itabLookup
func reflect_itabLookup(concreteT, interT unsafe.Pointer) unsafe.Pointer {
	if concreteT == nil || interT == nil {
		return nil
	}
	return unsafe.Pointer(itabLookup((*_type)(concreteT), (*_type)(interT)))
}
