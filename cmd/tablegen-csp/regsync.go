package main

import (
	"fmt"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// readBack is what reading a register returns relative to the last write,
// after the ReadBack value in base.td.
type readBack int

const (
	// readsWritten: reads return the last value written (the default).
	readsWritten readBack = iota
	// readsActive: writes go to a shadow copy until a reload, and reads
	// return the active value.
	readsActive
	// readsQueueHead: writes are queued, and reads return the entry in use.
	readsQueueHead
)

// noReadModifyWrite reports whether a read of the register cannot be used to
// rebuild the value to write, so per-field read-modify-write setters would
// drop earlier writes.
func (r readBack) noReadModifyWrite() bool {
	return r != readsWritten
}

// loadNote explains what a read of such a register returns.
func (r readBack) loadNote() string {
	switch r {
	case readsActive:
		return "The register is shadowed: a read returns the active value, not a value written since the last reload."
	case readsQueueHead:
		return "Writes to the register are queued: a read returns the entry in use, not the last value written."
	}
	return ""
}

func parseReadBack(register *tablegen.Record) (readBack, error) {
	if !register.HasValue(constRegisterFieldReadBack) {
		return readsWritten, nil
	}
	switch v := register.GetValueAsDef(constRegisterFieldReadBack).GetValueAsString(constStringValue); v {
	case "":
		return readsWritten, nil
	case "active":
		return readsActive, nil
	case "queue":
		return readsQueueHead, nil
	default:
		return readsWritten, fmt.Errorf("unknown ReadBack %q", v)
	}
}

// writeSync is a resolved WriteSync: where the status flag that reports a
// completed write is, relative to the register, and how to clear it.
type writeSync struct {
	// statusDelta is the byte offset of the status register from this one.
	statusDelta int64
	statusWidth int64
	statusMask  uint64
	doneValue   bool
	// statusName is "SR.RVU", or "SYNCBUSY.{SWRST, ENABLE}" for several
	// flags, for comments.
	statusName string
	// multiple reports that statusMask covers several flags.
	multiple bool

	hasClear   bool
	clearDelta int64
	clearWidth int64
	clearMask  uint64
	clearName  string
}

// load returns the expression reading the status register from a method on
// the register's type.
func (s *writeSync) load() string {
	return fmt.Sprintf("volatile.LoadUint%d((*uint%d)(unsafe.Add(unsafe.Pointer(r), %d)))", s.statusWidth, s.statusWidth, s.statusDelta)
}

// doneExpr returns the condition that the write has completed.
func (s *writeSync) doneExpr() string {
	if s.doneValue {
		return fmt.Sprintf("%s&%#x != 0", s.load(), s.statusMask)
	}
	return fmt.Sprintf("%s&%#x == 0", s.load(), s.statusMask)
}

// doneWords describes the completed state, for comments.
func (s *writeSync) doneWords() string {
	switch {
	case s.doneValue:
		return s.statusName + " is set"
	case s.multiple:
		return s.statusName + " are clear"
	}
	return s.statusName + " is clear"
}

// clearStmt returns the statement that clears the status flag.
func (s *writeSync) clearStmt() string {
	return fmt.Sprintf("volatile.StoreUint%d((*uint%d)(unsafe.Add(unsafe.Pointer(r), %d)), %#x)", s.clearWidth, s.clearWidth, s.clearDelta, s.clearMask)
}

// findRegisterField finds the register named regName among siblings and the
// field named fieldName in it.
func findRegisterField(siblings []*tablegen.Record, regName, fieldName string) (*tablegen.Record, *tablegen.Record, error) {
	for _, r := range siblings {
		if r.GetValueAsString(constObjectFieldName) != regName {
			continue
		}
		if r.GetValueAsInt(constRegisterFieldCount) != 1 {
			return nil, nil, fmt.Errorf("register %s is repeated", regName)
		}
		for _, f := range r.GetValueAsListOfDefs(constRegisterFieldFields) {
			if f.GetValueAsString(constObjectFieldName) == fieldName {
				return r, f, nil
			}
		}
		return nil, nil, fmt.Errorf("register %s has no field %s", regName, fieldName)
	}
	return nil, nil, fmt.Errorf("no register %s in the same peripheral type", regName)
}

func fieldMask(field *tablegen.Record) uint64 {
	return uint64((1<<field.GetValueAsInt(constRangeFieldWidth))-1) << field.GetValueAsInt(constRangeFieldOffset)
}

// parseWriteSync resolves the WriteSync of register against the registers of
// the same peripheral type. It returns nil for NoWriteSync.
func parseWriteSync(register *tablegen.Record, siblings []*tablegen.Record) (*writeSync, error) {
	if !register.HasValue(constRegisterFieldWriteSync) {
		return nil, nil
	}
	def := register.GetValueAsDef(constRegisterFieldWriteSync)
	statusReg := def.GetValueAsString(constWriteSyncFieldRegister)
	if statusReg == "" {
		return nil, nil
	}
	if register.GetValueAsInt(constRegisterFieldCount) != 1 {
		return nil, fmt.Errorf("WriteSync on a repeated register is not supported")
	}
	offset := register.GetValueAsInt(constRangeFieldOffset)

	// The status field may name several busy flags of the status register,
	// joined by "|" ("SWRST|ENABLE"): the write has completed once all of them
	// are clear.
	statusField := def.GetValueAsString(constWriteSyncFieldField)
	doneValue := def.GetValueAsBit(constWriteSyncFieldDoneValue)
	statusFields := strings.Split(statusField, "|")
	if len(statusFields) > 1 && doneValue {
		return nil, fmt.Errorf("WriteSync status %s.%s: several status fields need a done value of false", statusReg, statusField)
	}
	var sr *tablegen.Record
	var statusMask uint64
	for _, name := range statusFields {
		r, f, err := findRegisterField(siblings, statusReg, name)
		if err != nil {
			return nil, fmt.Errorf("WriteSync status: %w", err)
		}
		sr = r
		statusMask |= fieldMask(f)
	}
	statusName := statusReg + "." + statusField
	if len(statusFields) > 1 {
		statusName = statusReg + ".{" + strings.Join(statusFields, ", ") + "}"
	}
	s := &writeSync{
		statusDelta: sr.GetValueAsInt(constRangeFieldOffset) - offset,
		statusWidth: sr.GetValueAsInt(constRangeFieldWidth),
		statusMask:  statusMask,
		doneValue:   doneValue,
		statusName:  statusName,
		multiple:    len(statusFields) > 1,
	}

	clearReg := def.GetValueAsString(constWriteSyncFieldClearRegister)
	if clearReg == "" {
		return s, nil
	}
	clearName := def.GetValueAsString(constWriteSyncFieldClearField)
	cr, cf, err := findRegisterField(siblings, clearReg, clearName)
	if err != nil {
		return nil, fmt.Errorf("WriteSync clear: %w", err)
	}
	// The clear stores the field's mask and 0 everywhere else, which must do
	// nothing to the other fields: they have to be read-only or act only on
	// writing 1.
	for _, f := range cr.GetValueAsListOfDefs(constRegisterFieldFields) {
		mode, err := parseAccessMode(f.GetValueAsDef(constFieldFieldAccess).GetValueAsString(constAccessModeValue))
		if err != nil {
			return nil, err
		}
		switch mode.write {
		case writeNone, writeOneToClear, writeOneToSet, writeOneToToggle:
		default:
			return nil, fmt.Errorf("WriteSync clear register %s: field %s is not write-one-to-act, so writing 0 to it is not a no-op",
				clearReg, f.GetValueAsString(constObjectFieldName))
		}
	}
	s.hasClear = true
	s.clearDelta = cr.GetValueAsInt(constRangeFieldOffset) - offset
	s.clearWidth = cr.GetValueAsInt(constRangeFieldWidth)
	s.clearMask = fieldMask(cf)
	s.clearName = clearReg + "." + clearName
	return s, nil
}

// emitWriteSyncMethods emits WriteComplete, WaitWrite and StoreAndWait for a
// register with a WriteSync.
func emitWriteSyncMethods(b *strings.Builder, recv, underlying string, s *writeSync) {
	fmt.Fprintf(b, "// WriteComplete reports whether the last write to the register has\n")
	fmt.Fprintf(b, "// completed: %s. Until then the register must not be written\n", s.doneWords())
	fmt.Fprintf(b, "// again, and a read may return a stale value.\n")
	if s.hasClear {
		fmt.Fprintf(b, "//\n// WaitWrite clears the flag, so WriteComplete reports false again after\n")
		fmt.Fprintf(b, "// it until the next write completes.\n")
	}
	fmt.Fprintf(b, "func (r *%s) WriteComplete() bool {\n", recv)
	fmt.Fprintf(b, "return %s\n", s.doneExpr())
	fmt.Fprintf(b, "}\n\n")

	fmt.Fprintf(b, "// WaitWrite waits, yielding, until the last write to the register has\n")
	fmt.Fprintf(b, "// completed (%s)", s.doneWords())
	if s.hasClear {
		fmt.Fprintf(b, ",\n// then clears the flag through %s so that the next write can be\n// waited for", s.clearName)
	}
	fmt.Fprintf(b, ". It does not time out: the peripheral's\n")
	fmt.Fprintf(b, "// clock must be running.\n")
	fmt.Fprintf(b, "func (r *%s) WaitWrite() {\n", recv)
	fmt.Fprintf(b, "for !(%s) {\n", s.doneExpr())
	fmt.Fprintf(b, "runtime.Gosched()\n")
	fmt.Fprintf(b, "}\n")
	if s.hasClear {
		fmt.Fprintf(b, "%s\n", s.clearStmt())
	}
	fmt.Fprintf(b, "}\n\n")

	fmt.Fprintf(b, "// StoreAndWait stores value, then waits for the write to complete (see\n")
	fmt.Fprintf(b, "// WaitWrite).\n")
	fmt.Fprintf(b, "func (r *%s) StoreAndWait(value %s) {\n", recv, underlying)
	fmt.Fprintf(b, "r.Store(value)\n")
	fmt.Fprintf(b, "r.WaitWrite()\n")
	fmt.Fprintf(b, "}\n\n")
}

// emitValueBuilder emits the value type of a register that must be written
// whole (readsActive or readsQueueHead) or that has a WriteSync, with a getter and a With method per
// field, plus LoadValue and StoreValue on the register.
//
// A register with a WriteSync (ws not nil) keeps its per-field setters, which
// wait for every write; the value type lets a value be built away from the
// register, where those setters cannot be used because they read the status
// flag next to it, and StoreValue waits for the write to complete.
func emitValueBuilder(b *strings.Builder, recv, valueType, underlying string, width int64, rb readBack, ws *writeSync,
	regName string, fields []*tablegen.Record, modes []accessMode) error {
	fmt.Fprintf(b, "// %s is a whole value of the %s register, built with the With\n", valueType, regName)
	if ws != nil {
		fmt.Fprintf(b, "// methods and written with StoreValue. Build values in it rather than\n")
		fmt.Fprintf(b, "// in a variable of the register type: the register's setters wait on its\n")
		fmt.Fprintf(b, "// write-synchronization flag, which only the register itself has.\n")
	} else {
		fmt.Fprintf(b, "// methods and written with StoreValue. The register has no per-field\n")
		fmt.Fprintf(b, "// setters, because they would rebuild the value from a read:\n")
		fmt.Fprintf(b, "// %s\n", lowerFirst(rb.loadNote()))
	}
	fmt.Fprintf(b, "type %s %s\n\n", valueType, underlying)

	if ws != nil {
		fmt.Fprintf(b, "// LoadValue reads the register. A read may be stale while a write is in\n")
		fmt.Fprintf(b, "// progress (see WriteComplete).\n")
	} else {
		fmt.Fprintf(b, "// LoadValue reads the register. %s\n", rb.loadNote())
	}
	fmt.Fprintf(b, "func (r *%s) LoadValue() %s {\n", recv, valueType)
	fmt.Fprintf(b, "return %s(volatile.LoadUint%d((*%s)(r)))\n", valueType, width, underlying)
	fmt.Fprintf(b, "}\n\n")

	if ws != nil {
		fmt.Fprintf(b, "// StoreValue writes v to the register in one store and waits for the\n")
		fmt.Fprintf(b, "// write to complete (see WaitWrite).\n")
	} else {
		fmt.Fprintf(b, "// StoreValue writes v to the register in one store.\n")
	}
	fmt.Fprintf(b, "func (r *%s) StoreValue(v %s) {\n", recv, valueType)
	fmt.Fprintf(b, "volatile.StoreUint%d((*%s)(r), %s(v))\n", width, underlying, underlying)
	if ws != nil {
		fmt.Fprintf(b, "r.WaitWrite()\n")
	}
	fmt.Fprintf(b, "}\n\n")

	used := map[string]bool{}
	name := func(n string) string {
		for used[n] {
			n += "Field"
		}
		used[n] = true
		return n
	}
	for i, field := range fields {
		mode := modes[i]
		fieldName := formatRegisterFieldName(field)
		fieldWidth := field.GetValueAsInt(constRangeFieldWidth)
		constPrefix := formatRegisterConstPrefixByString(regName, field)
		constShift, constMask := constPrefix+"Shift", constPrefix+"Mask"
		paramType, err := typeForWidth(fieldWidth)
		if err != nil {
			return err
		}
		if len(field.GetValueAsListOfDefs(constFieldFieldEnums)) > 0 {
			paramType = formatRegisterFieldEnumTypeNameByString(regName, field)
		} else if fieldWidth == 1 {
			paramType = "bool"
		}

		getName := name("Get" + fieldName)
		fmt.Fprintf(b, "// %s returns the %s field of v.\n", getName, field.GetValueAsString(constObjectFieldName))
		fmt.Fprintf(b, "func (v %s) %s() %s {\n", valueType, getName, paramType)
		if fieldWidth == 1 {
			if paramType == "bool" {
				fmt.Fprintf(b, "return v&%s != 0\n", constMask)
			} else {
				fmt.Fprintf(b, "return %s(v&%s != 0)\n", paramType, constMask)
			}
		} else {
			fmt.Fprintf(b, "return %s((v&%s)>>%s)\n", paramType, constMask, constShift)
		}
		fmt.Fprintf(b, "}\n\n")

		if mode.write == writeNone {
			continue
		}
		withName := name("With" + fieldName)
		fmt.Fprintf(b, "// %s returns v with the %s field set to value.\n", withName, field.GetValueAsString(constObjectFieldName))
		fmt.Fprintf(b, "func (v %s) %s(value %s) %s {\n", valueType, withName, paramType, valueType)
		if fieldWidth == 1 {
			fmt.Fprintf(b, "if value {\n")
			fmt.Fprintf(b, "return v|%s\n", constMask)
			fmt.Fprintf(b, "}\n")
			fmt.Fprintf(b, "return v&^%s\n", constMask)
		} else {
			fmt.Fprintf(b, "return (v&^%s)|((%s(value)<<%s)&%s)\n", constMask, valueType, constShift, constMask)
		}
		fmt.Fprintf(b, "}\n\n")
	}
	return nil
}

func lowerFirst(s string) string {
	if s == "" {
		return s
	}
	return strings.ToLower(s[:1]) + s[1:]
}
