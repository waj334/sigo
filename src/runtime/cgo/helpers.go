package cgo

import "unsafe"

//sigo:extern malloc
func cMalloc(size uintptr) unsafe.Pointer

//sigo:extern free
func cFree(ptr unsafe.Pointer)

//sigo:extern strlen
func cStrlen(s unsafe.Pointer) uintptr

// Free releases a C heap pointer previously allocated by CString, CBytes, or
// C malloc.
func Free(p unsafe.Pointer) {
	if p != nil {
		cFree(p)
	}
}

// CString converts the Go string s to a NUL-terminated C string allocated in
// the C heap via malloc. The caller is responsible for freeing it with Free.
func CString(s string) *int8 {
	n := len(s)
	p := cMalloc(uintptr(n) + 1)
	if p == nil {
		return nil
	}
	if n > 0 {
		copy(unsafe.Slice((*byte)(p), n), s)
	}
	*(*byte)(unsafe.Add(p, n)) = 0
	return (*int8)(p)
}

// CBytes makes a copy of b in the C heap via malloc and returns a pointer to
// it. The caller is responsible for freeing it with Free.
func CBytes(b []byte) unsafe.Pointer {
	n := len(b)
	allocSize := uintptr(n)
	if allocSize == 0 {
		allocSize = 1
	}
	p := cMalloc(allocSize)
	if p == nil {
		return nil
	}
	if n > 0 {
		copy(unsafe.Slice((*byte)(p), n), b)
	}
	return p
}

// GoString converts a NUL-terminated C string to a Go string.
func GoString(p *int8) string {
	if p == nil {
		return ""
	}
	n := int(cStrlen(unsafe.Pointer(p)))
	if n <= 0 {
		return ""
	}
	dst := make([]byte, n)
	copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(p)), n))
	return string(dst)
}

// GoStringN converts a C string with explicit length n to a Go string.
func GoStringN(p *int8, n int32) string {
	if p == nil || n <= 0 {
		return ""
	}
	dst := make([]byte, int(n))
	copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(p)), int(n)))
	return string(dst)
}

// GoBytes copies n bytes starting at C pointer p into a newly allocated Go
// byte slice.
func GoBytes(p unsafe.Pointer, n int32) []byte {
	if p == nil || n <= 0 {
		return nil
	}
	dst := make([]byte, int(n))
	copy(dst, unsafe.Slice((*byte)(p), int(n)))
	return dst
}
