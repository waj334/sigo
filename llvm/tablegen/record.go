package tablegen

// #include "tablegen.h"
import "C"

import (
	"fmt"
	"unsafe"
)

// MissingFieldError is the panic value of a Record getter whose field does
// not exist. LLVM aborts the process on a missing field, so the getters check
// first; callers that read records from an external description (such as a
// chip module) can recover it and report the mismatch.
type MissingFieldError struct {
	Record string
	Field  string
}

func (e *MissingFieldError) Error() string {
	return fmt.Sprintf("record %q has no field %q", e.Record, e.Field)
}

// requireValue panics with a *MissingFieldError if r has no field name.
func (r *Record) requireValue(name string) {
	if !r.HasValue(name) {
		record := "<nil>"
		if r != nil && r.ptr != nil {
			record = r.GetName()
		}
		panic(&MissingFieldError{Record: record, Field: name})
	}
}

type Record struct {
	ptr    *C.LLVMRecord
	parent *RecordKeeper
}

func (r *Record) GetName() string {
	cstr := C.LLVMRecordGetName(r.ptr)
	defer C.LLVMDisposeCString(cstr)
	return C.GoString(cstr)
}

func (r *Record) HasValue(name string) bool {
	if r == nil || r.ptr == nil {
		return false
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return bool(C.LLVMRecordHasValue(r.ptr, cname))
}

func (r *Record) GetValueAsString(name string) string {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))

	cstr := C.LLVMRecordGetValueAsString(r.ptr, cname)
	defer C.LLVMDisposeCString(cstr)
	return C.GoString(cstr)
}

func (r *Record) GetValueAsDef(name string) *Record {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	record := C.LLVMRecordGetValueAsDef(r.ptr, cname)
	return r.parent.adoptRecord(record)
}

func (r *Record) GetValueAsOptionalDef(name string) *Record {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	result := C.LLVMRecordGetValueAsOptionalDef(r.ptr, cname)
	if bool(C.LLVMRecordIsNull(result)) {
		return nil
	}
	return r.parent.adoptRecord(result)
}

func (r *Record) GetValueAsBit(name string) bool {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return bool(C.LLVMRecordGetValueAsBit(r.ptr, cname))
}

func (r *Record) GetValueAsBitOrUnset(name string) (bool, bool) {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))

	unset := false
	result := bool(C.LLVMRecordGetValueAsBitOrUnset(r.ptr, cname, (*C.bool)(unsafe.Pointer(&unset))))
	return result, unset
}

func (r *Record) GetValueAsInt(name string) int64 {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return int64(C.LLVMRecordGetValueAsInt(r.ptr, cname))
}

func (r *Record) GetValueAsListOfDefs(name string) []*Record {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))

	list := C.LLVMRecordGetValueAsListOfDefs(r.ptr, cname)
	defer C.LLVMDisposeRecordList(list)

	sz := int(C.LLVMRecordListSize(list))
	records := make([]*Record, sz)
	for i := range sz {
		record := C.LLVMRecordListValue(list, C.int(i))
		records[i] = r.parent.adoptRecord(record)
	}
	return records
}

func (r *Record) GetValueAsListOfStrings(name string) []string {
	r.requireValue(name)
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))

	list := C.LLVMRecordGetValueAsListOfStrings(r.ptr, cname)
	defer C.LLVMDisposeCStringList(list)

	sz := int(C.LLVMCStringListSize(list))
	values := make([]string, sz)
	for i := range sz {
		values[i] = C.GoString(C.LLVMCStringListValue(list, C.int(i)))
	}
	return values
}
