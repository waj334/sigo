package atomic

import "unsafe"

//sigo:export __atomic_compare_exchange_1 __atomic_compare_exchange_1
//sigo:export __atomic_compare_exchange_4 __atomic_compare_exchange_4
//sigo:export __atomic_exchange_4 __atomic_exchange_4
//sigo:export __atomic_load_4 __atomic_load_4
//sigo:export __atomic_store_4 __atomic_store_4
//sigo:export __atomic_fetch_add_4 __atomic_fetch_add_4
//sigo:export __atomic_fetch_sub_4 __atomic_fetch_sub_4
//sigo:export __atomic_compare_exchange_8 __atomic_compare_exchange_8
//sigo:export __atomic_exchange_8 __atomic_exchange_8
//sigo:export __atomic_load_8 __atomic_load_8
//sigo:export __atomic_store_8 __atomic_store_8
//sigo:export __atomic_fetch_add_8 __atomic_fetch_add_8

//sigo:linkage __atomic_compare_exchange_1 weak
//sigo:linkage __atomic_compare_exchange_4 weak
//sigo:linkage __atomic_exchange_4 weak
//sigo:linkage __atomic_load_4 weak
//sigo:linkage __atomic_store_4 weak
//sigo:linkage __atomic_fetch_add_4 weak
//sigo:linkage __atomic_fetch_sub_4 weak
//sigo:linkage __atomic_compare_exchange_8 weak
//sigo:linkage __atomic_exchange_8 weak
//sigo:linkage __atomic_load_8 weak
//sigo:linkage __atomic_store_8 weak
//sigo:linkage __atomic_fetch_add_8 weak

//sigo:extern enableInterrupts runtime.EnableInterrupts
//sigo:extern disableInterrupts runtime.DisableInterrupts

func enableInterrupts(state uint32)
func disableInterrupts() uint32

func __atomic_compare_exchange_1(ptr *uint8, expected *uint8, desired uint8, weak bool, successOrder int, failureOrder int) bool {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	current := *ptr
	if current == *expected {
		*ptr = desired
		atomicUnlock(addr, state)
		return true
	}
	*expected = current
	atomicUnlock(addr, state)
	return false
}

func __atomic_compare_exchange_4(ptr *uint32, expected *uint32, desired uint32, successOrder int, failureOrder int) bool {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	current := *ptr
	if current == *expected {
		*ptr = desired
		atomicUnlock(addr, state)
		return true
	}
	*expected = current
	atomicUnlock(addr, state)
	return false
}

func __atomic_compare_exchange_8(ptr *uint64, expected *uint64, desired uint64, successOrder int, failureOrder int) bool {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	current := *ptr
	if current == *expected {
		*ptr = desired
		atomicUnlock(addr, state)
		return true
	}
	*expected = current
	atomicUnlock(addr, state)
	return false
}

func __atomic_load_4(ptr *uint32, ordering int) uint32 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	value := *ptr
	atomicUnlock(addr, state)
	return value
}

func __atomic_load_8(ptr *uint64, ordering int) uint64 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	value := *ptr
	atomicUnlock(addr, state)
	return value
}

func __atomic_store_4(ptr *uint32, val uint32, ordering int) {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	*ptr = val
	atomicUnlock(addr, state)
}

func __atomic_store_8(ptr *uint64, val uint64, ordering int) {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	*ptr = val
	atomicUnlock(addr, state)
}

func __atomic_fetch_add_4(ptr *uint32, val uint32, ordering int) uint32 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	value := *ptr
	*ptr = value + val
	atomicUnlock(addr, state)
	return value
}

func __atomic_fetch_sub_4(ptr *uint32, val uint32, ordering int) uint32 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	value := *ptr
	*ptr = value - val
	atomicUnlock(addr, state)
	return value
}

func __atomic_exchange_4(ptr *uint32, val uint32, ordering int) uint32 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	old := *ptr
	*ptr = val
	atomicUnlock(addr, state)
	return old
}

func __atomic_exchange_8(ptr *uint64, val uint64, ordering int) uint64 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	old := *ptr
	*ptr = val
	atomicUnlock(addr, state)
	return old
}

func __atomic_fetch_add_8(ptr *uint64, val uint64, ordering int) uint64 {
	addr := uintptr(unsafe.Pointer(ptr))
	state := atomicLock(addr)
	value := *ptr
	*ptr = value + val
	atomicUnlock(addr, state)
	return value
}
