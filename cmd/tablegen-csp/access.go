package main

import (
	"fmt"
	"strings"
)

// writeKind is what writing a field does, after SVD's modifiedWriteValues.
type writeKind int

const (
	// writeNone marks a read-only field.
	writeNone writeKind = iota
	// writePlain stores the written value.
	writePlain
	// writeOneToClear clears the bits written as 1 and ignores 0 (oneToClear).
	writeOneToClear
	// writeOneToSet sets the bits written as 1 and ignores 0 (oneToSet).
	writeOneToSet
	// writeOneToToggle toggles the bits written as 1 and ignores 0 (oneToToggle).
	writeOneToToggle
	// writeZeroToClear clears the bits written as 0 and ignores 1 (zeroToClear).
	writeZeroToClear
)

// accessMode is a field's access, parsed from its AccessMode value in base.td.
type accessMode struct {
	read bool
	// readClears marks a field that reading clears (SVD readAction "clear").
	readClears bool
	write      writeKind
}

// isAction reports whether writing the field acts on the hardware rather than
// storing a value: writing back a value read from it can clear, set or toggle
// bits, so a read-modify-write of its register is not safe.
func (m accessMode) isAction() bool {
	return m.write >= writeOneToClear
}

func parseAccessMode(value string) (accessMode, error) {
	switch value {
	case "R":
		return accessMode{read: true}, nil
	case "RC":
		return accessMode{read: true, readClears: true}, nil
	case "W":
		return accessMode{write: writePlain}, nil
	case "RW":
		return accessMode{read: true, write: writePlain}, nil
	case "W1C":
		return accessMode{write: writeOneToClear}, nil
	case "RW1C":
		return accessMode{read: true, write: writeOneToClear}, nil
	case "W1S":
		return accessMode{write: writeOneToSet}, nil
	case "RW1S":
		return accessMode{read: true, write: writeOneToSet}, nil
	case "W1T":
		return accessMode{write: writeOneToToggle}, nil
	case "RW1T":
		return accessMode{read: true, write: writeOneToToggle}, nil
	case "RW0C":
		return accessMode{read: true, write: writeZeroToClear}, nil
	}
	return accessMode{}, fmt.Errorf("unknown access mode %q", value)
}

// registerWriteMasks summarizes how a store to a register must treat each bit
// so that it changes only what it means to.
type registerWriteMasks struct {
	// hasAction reports a field that writing acts on. Registers without one
	// keep the plain read-modify-write setters.
	hasAction bool
	// keep holds the readable plain fields, whose current value a store must
	// write back.
	keep uint64
	// zeroToClear holds the fields that clear on writing 0, which a store
	// writes as 1 so that it leaves them alone.
	zeroToClear uint64
	// readClears names the fields that reading the register clears.
	readClears []string
}

// emitPlainSetter emits the read-modify-write setter of a field in a register
// that writing has no side effects on. after, if set, is a statement emitted
// after the store.
func emitPlainSetter(b *strings.Builder, recv, name, description, readClearsNote string,
	fieldWidth int64, paramType string, registerWidth int64, regType, addr, load, constMask, constShift, after string) {
	emitDoc(b, name, description, readClearsNote)
	fmt.Fprintf(b, "func (r *%s) %s(value %s) {\n", recv, name, paramType)
	if fieldWidth == 1 {
		fmt.Fprintf(b, "if value {\n")
		fmt.Fprintf(b, "volatile.StoreUint%d(%s, %s|%s)\n", registerWidth, addr, load, constMask)
		fmt.Fprintf(b, "} else {\n")
		fmt.Fprintf(b, "volatile.StoreUint%d(%s, %s&^%s)\n", registerWidth, addr, load, constMask)
		fmt.Fprintf(b, "}\n")
	} else {
		fmt.Fprintf(b, "volatile.StoreUint%d(%s, (%s&^%s)|(%s(value)<<%s))\n", registerWidth, addr, load, constMask, regType, constShift)
	}
	if after != "" {
		fmt.Fprintf(b, "%s\n", after)
	}
	fmt.Fprintf(b, "}\n\n")
}

// emitActionRegisterSetter emits the write API of a field in a register that
// has action fields. Every store starts from base, which writes back only the
// readable plain fields and writes each action field so that it does nothing,
// so a store changes only the field it is for.
//
// A plain field gets Set<F>(value). An action field gets a method named for
// its action that takes no argument when the field is one bit wide, and the
// bits to act on otherwise: Clear<F> (one-to-clear, zero-to-clear), Set<F>
// (one-to-set) or Toggle<F> (one-to-toggle). after, if set, is a statement
// emitted after every store.
func emitActionRegisterSetter(b *strings.Builder, recv string, mode accessMode, fieldName, description, readClearsNote string,
	methodName func(string) string, fieldWidth int64, mask uint64, paramType string, registerWidth int64,
	regType, addr, constMask, constShift string, base func(exclude uint64) (string, bool), after string) {
	store := func(value string) {
		fmt.Fprintf(b, "volatile.StoreUint%d(%s, %s)\n", registerWidth, addr, value)
		if after != "" {
			fmt.Fprintf(b, "%s\n", after)
		}
	}
	expr, loads := base(mask)
	zero := expr == fmt.Sprintf("%s(0x0)", regType)
	// or and andNot combine expr with x, leaving out a zero expr.
	or := func(x string) string {
		if zero {
			return x
		}
		return expr + "|" + x
	}
	andNot := func(x string) string {
		if zero {
			return "0"
		}
		return expr + "&^" + x
	}
	if loads && readClearsNote != "" {
		// The store reads the register, so it has the read side effect too.
		if description != "" {
			description += "\n\n"
		}
		description += readClearsNote
		readClearsNote = ""
	}

	if mode.write == writePlain {
		name := methodName("Set" + fieldName)
		emitDoc(b, name, description, readClearsNote)
		fmt.Fprintf(b, "func (r *%s) %s(value %s) {\n", recv, name, paramType)
		if fieldWidth == 1 {
			fmt.Fprintf(b, "if value {\n")
			store(or(constMask))
			fmt.Fprintf(b, "} else {\n")
			store(andNot(constMask))
			fmt.Fprintf(b, "}\n")
		} else {
			store(or(fmt.Sprintf("(%s(value)<<%s)", regType, constShift)))
		}
		fmt.Fprintf(b, "}\n\n")
		return
	}

	var verb, effect string
	switch mode.write {
	case writeOneToClear:
		verb, effect = "Clear", "clears"
	case writeZeroToClear:
		verb, effect = "Clear", "clears"
	case writeOneToSet:
		verb, effect = "Set", "sets"
	case writeOneToToggle:
		verb, effect = "Toggle", "toggles"
	}
	name := methodName(verb + fieldName)
	if fieldWidth == 1 {
		note := fmt.Sprintf("%s %s the field, leaving the other action fields of the register as they are.", name, effect)
		emitDoc(b, name, joinDoc(description, note), readClearsNote)
		fmt.Fprintf(b, "func (r *%s) %s() {\n", recv, name)
		if mode.write == writeZeroToClear {
			store(andNot(constMask))
		} else {
			store(or(constMask))
		}
	} else {
		note := fmt.Sprintf("%s %s the bits of the field that are set in bits, leaving the other bits and the other action fields of the register as they are.", name, effect)
		emitDoc(b, name, joinDoc(description, note), readClearsNote)
		fmt.Fprintf(b, "func (r *%s) %s(bits %s) {\n", recv, name, paramType)
		if mode.write == writeZeroToClear {
			store(andNot(fmt.Sprintf("((%s(bits)<<%s)&%s)", regType, constShift, constMask)))
		} else {
			store(or(fmt.Sprintf("((%s(bits)<<%s)&%s)", regType, constShift, constMask)))
		}
	}
	fmt.Fprintf(b, "}\n\n")
}

func joinDoc(description, note string) string {
	if description == "" {
		return note
	}
	return description + "\n\n" + note
}

// emitDoc emits the doc comment of the method name: description, then
// readClearsNote, as paragraphs. The first paragraph starts with name unless
// it already does.
func emitDoc(b *strings.Builder, name, description, readClearsNote string) {
	text := description
	if readClearsNote != "" {
		text = joinDoc(description, readClearsNote)
	}
	if text == "" {
		return
	}
	for i, para := range strings.Split(text, "\n\n") {
		switch {
		case i > 0:
			fmt.Fprintf(b, "//\n// %s\n", para)
		case strings.HasPrefix(para, name+" "):
			fmt.Fprintf(b, "// %s\n", para)
		default:
			fmt.Fprintf(b, "// %s %s\n", name, para)
		}
	}
}
