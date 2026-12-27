package reflect

import (
	"internal/abi"
	"unsafe"
)

// Runtime layout mirrors for reflect.
type rtEface struct {
	value unsafe.Pointer
	typ   *abi.Type
}

type rtString struct {
	array unsafe.Pointer
	len   int
}

type rtFunc struct {
	f         unsafe.Pointer
	args      unsafe.Pointer
	stackSize uintptr
}

type rtMap struct {
	state     unsafe.Pointer
	keyType   *abi.Type
	valueType *abi.Type
}

type rtChan struct {
	capacity int
	chanType *abi.Type
	state    unsafe.Pointer
}

//sigo:extern reflect_alloc runtime.reflect_alloc
func reflect_alloc(size uintptr) unsafe.Pointer

//sigo:extern reflect_memmove runtime.reflect_memmove
func reflect_memmove(dst, src unsafe.Pointer, n uintptr)

//sigo:extern reflect_memzero runtime.reflect_memzero
func reflect_memzero(dst unsafe.Pointer, n uintptr)

//sigo:extern reflect_mapMake runtime.reflect_mapMake
func reflect_mapMake(keyType, valType unsafe.Pointer, capacity int) unsafe.Pointer

//sigo:extern reflect_mapLen runtime.reflect_mapLen
func reflect_mapLen(m unsafe.Pointer) int

//sigo:extern reflect_mapLookup runtime.reflect_mapLookup
func reflect_mapLookup(m, key unsafe.Pointer) (unsafe.Pointer, bool)

//sigo:extern reflect_mapAssign runtime.reflect_mapAssign
func reflect_mapAssign(m, key, val unsafe.Pointer)

//sigo:extern reflect_mapDelete runtime.reflect_mapDelete
func reflect_mapDelete(m, key unsafe.Pointer)

//sigo:extern reflect_mapClear runtime.reflect_mapClear
func reflect_mapClear(m unsafe.Pointer)

//sigo:extern reflect_mapIterInit runtime.reflect_mapIterInit
func reflect_mapIterInit(m unsafe.Pointer) unsafe.Pointer

//sigo:extern reflect_mapIterNext runtime.reflect_mapIterNext
func reflect_mapIterNext(it unsafe.Pointer) (unsafe.Pointer, unsafe.Pointer, bool)

//sigo:extern reflect_chanMake runtime.reflect_chanMake
func reflect_chanMake(chanType unsafe.Pointer, capacity int) unsafe.Pointer

//sigo:extern reflect_chanLen runtime.reflect_chanLen
func reflect_chanLen(ch unsafe.Pointer) int

//sigo:extern reflect_chanCap runtime.reflect_chanCap
func reflect_chanCap(ch unsafe.Pointer) int

//sigo:extern reflect_chanSend runtime.reflect_chanSend
func reflect_chanSend(ch, val unsafe.Pointer)

//sigo:extern reflect_chanRecv runtime.reflect_chanRecv
func reflect_chanRecv(ch unsafe.Pointer, block bool) (unsafe.Pointer, bool)

//sigo:extern reflect_chanClose runtime.reflect_chanClose
func reflect_chanClose(ch unsafe.Pointer)

//sigo:extern reflect_implements runtime.reflect_implements
func reflect_implements(valT, ifaceT unsafe.Pointer) bool

//sigo:extern reflect_itabLookup runtime.reflect_itabLookup
func reflect_itabLookup(concreteT, interT unsafe.Pointer) unsafe.Pointer
