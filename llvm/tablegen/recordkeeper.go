package tablegen

// #include "tablegen.h"
// #include <stdlib.h>
import "C"

import (
	"runtime"
	"unsafe"
)

// RecordKeeper owns a parsed TableGen file and the records it hands out.
// Dispose frees it; a RecordKeeper that becomes unreachable (it and every
// Record it returned) is freed by the garbage collector too, but only after
// a collection, which a build may not run again for a long time.
type RecordKeeper struct {
	ptr         *C.LLVMRecordKeeper
	liveRecords map[*C.LLVMRecord]*Record
	// owned is what the cleanup frees. It holds C pointers alone: the
	// cleanup's argument mustn't reach the RecordKeeper (each Record points
	// back at it), or the RecordKeeper would never become unreachable.
	owned   *ownedRecords
	cleanup runtime.Cleanup
}

type ownedRecords struct {
	keeper  *C.LLVMRecordKeeper
	records []*C.LLVMRecord
}

func (o *ownedRecords) free() {
	for _, r := range o.records {
		C.LLVMDisposeRecord(r)
	}
	o.records = nil
	if o.keeper != nil {
		C.LLVMDisposeRecordKeeper(o.keeper)
		o.keeper = nil
	}
}

func NewRecordKeeper() *RecordKeeper {
	ptr := C.LLVMCreateRecordKeeper()
	rk := &RecordKeeper{
		ptr:         ptr,
		liveRecords: make(map[*C.LLVMRecord]*Record),
		owned:       &ownedRecords{keeper: ptr},
	}
	rk.cleanup = runtime.AddCleanup(rk, (*ownedRecords).free, rk.owned)
	return rk
}

func (rk *RecordKeeper) adoptRecord(cptr *C.LLVMRecord) *Record {
	if cptr == nil {
		return nil
	}
	if r, ok := rk.liveRecords[cptr]; ok {
		return r
	}
	rec := &Record{ptr: cptr, parent: rk}
	rk.liveRecords[cptr] = rec
	rk.owned.records = append(rk.owned.records, cptr)
	return rec
}

// ReleaseAllRecords frees the records handed out so far. Using one of them
// afterwards is an error.
func (rk *RecordKeeper) ReleaseAllRecords() {
	for _, r := range rk.liveRecords {
		r.ptr = nil
	}
	for _, r := range rk.owned.records {
		C.LLVMDisposeRecord(r)
	}
	rk.owned.records = nil
	rk.liveRecords = map[*C.LLVMRecord]*Record{}
}

// Dispose frees the parsed file and every record now. Using the
// RecordKeeper or one of its records afterwards is an error.
func (rk *RecordKeeper) Dispose() {
	if rk.ptr == nil {
		return
	}
	rk.cleanup.Stop()
	rk.ReleaseAllRecords()
	rk.owned.free()
	rk.ptr = nil
}

func (r *RecordKeeper) Ptr() *C.LLVMRecordKeeper {
	return r.ptr
}

func (r *RecordKeeper) GetInputFilename() string {
	cstr := C.LLVMRecordKeeperGetInputFilename(r.ptr)
	defer C.LLVMDisposeCString(cstr)
	return C.GoString(cstr)
}

func (r *RecordKeeper) GetClasses() map[string]*Record {
	rm := newRecordMap(C.LLVMRecordKeeperGetClasses(r.ptr), r)
	m := make(map[string]*Record)
	it := rm.Begin()
	for it.Next() {
		m[it.Key()] = it.Value()
	}
	return m
}

func (r *RecordKeeper) GetDefs() map[string]*Record {
	rm := newRecordMap(C.LLVMRecordKeeperGetDefs(r.ptr), r)
	m := make(map[string]*Record)
	it := rm.Begin()
	for it.Next() {
		m[it.Key()] = it.Value()
	}
	return m
}

func (r *RecordKeeper) GetGlobals() map[string]Init {
	rm := newGlobalMap(C.LLVMRecordKeeperGetGlobals(r.ptr))
	m := make(map[string]Init)
	it := rm.Begin()
	for it.Next() {
		m[it.Key()] = it.Value()
	}
	return m
}

func (r *RecordKeeper) GetDerivedRecords(className string) []*Record {
	cname := C.CString(className)
	defer C.free(unsafe.Pointer(cname))

	list := C.LLVMRecordKeeperGetAllDerivedDefinitions(r.ptr, cname)
	defer C.LLVMDisposeRecordList(list)

	sz := int(C.LLVMRecordListSize(list))
	records := make([]*Record, sz)
	for i := range sz {
		records[i] = r.adoptRecord(C.LLVMRecordListValue(list, C.int(i)))
	}
	return records
}
