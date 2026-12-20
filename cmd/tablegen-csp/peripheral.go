package main

import (
	"cmp"
	"fmt"
	"go/format"
	"io"
	"os"
	"slices"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

type structMemberItem struct {
	offset     int64
	isSubgroup bool
	rec        *tablegen.Record
}

type overlapAccessor struct {
	recvType  string
	fieldName string
	typeName  string
	offset    int64
}

type taggedRegister struct {
	effectiveName string
	rec           *tablegen.Record
	// siblings are the registers of the peripheral type (or subgroup type)
	// that declares rec, which a WriteSync names its status flag among.
	siblings []*tablegen.Record
}

func registerFieldSignature(r *tablegen.Record) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%d:", r.GetValueAsInt(constRangeFieldWidth))
	for _, f := range r.GetValueAsListOfDefs(constRegisterFieldFields) {
		fmt.Fprintf(&sb, "%s@%d+%d/%s;",
			f.GetValueAsString(constObjectFieldName),
			f.GetValueAsInt(constRangeFieldOffset),
			f.GetValueAsInt(constRangeFieldWidth),
			f.GetValueAsDef(constFieldFieldAccess).GetValueAsString(constAccessModeValue))
		for _, e := range f.GetValueAsListOfDefs(constFieldFieldEnums) {
			fmt.Fprintf(&sb, "%s=%d,", e.GetValueAsString(constObjectFieldName), e.GetValueAsInt(constEnumFieldValue))
		}
	}
	if r.HasValue(constRegisterFieldReadBack) {
		fmt.Fprintf(&sb, "rb=%s;", r.GetValueAsDef(constRegisterFieldReadBack).GetName())
	}
	if r.HasValue(constRegisterFieldWriteSync) {
		fmt.Fprintf(&sb, "ws=%s;", r.GetValueAsDef(constRegisterFieldWriteSync).GetName())
	}
	return sb.String()
}

func collectCollidingRegisterTypeNames(peripheralType *tablegen.Record) map[string]bool {
	sigsByType := map[string]map[string]bool{}
	var walk func(pt *tablegen.Record)
	walk = func(pt *tablegen.Record) {
		for _, r := range pt.GetValueAsListOfDefs(constPeripheralTypeFieldRegisters) {
			tn := formatRegisterTypeName(r)
			if sigsByType[tn] == nil {
				sigsByType[tn] = map[string]bool{}
			}
			sigsByType[tn][registerFieldSignature(r)] = true
		}
		if pt.HasValue(constPeripheralTypeFieldSubgroups) {
			for _, sg := range pt.GetValueAsListOfDefs(constPeripheralTypeFieldSubgroups) {
				walk(sg.GetValueAsDef(constPeripheralSubgroupFieldType))
			}
		}
	}
	walk(peripheralType)
	collisions := map[string]bool{}
	for tn, sigs := range sigsByType {
		if len(sigs) > 1 {
			collisions[tn] = true
		}
	}
	return collisions
}

func effectiveRegName(register *tablegen.Record, prefix string, collisions map[string]bool) string {
	baseName := register.GetValueAsString(constObjectFieldName)
	if prefix != "" && collisions[formatRegisterTypeName(register)] {
		return prefix + "_" + baseName
	}
	return baseName
}

func emitPeripheralBody(builder *strings.Builder, peripheralType *tablegen.Record, structTypeName string, regPrefix string, collisions map[string]bool) ([]taggedRegister, bool, error) {
	registers := peripheralType.GetValueAsListOfDefs(constPeripheralTypeFieldRegisters)
	var subgroups []*tablegen.Record
	if peripheralType.HasValue(constPeripheralTypeFieldSubgroups) {
		subgroups = peripheralType.GetValueAsListOfDefs(constPeripheralTypeFieldSubgroups)
	}

	items := make([]structMemberItem, 0, len(registers)+len(subgroups))
	for _, r := range registers {
		items = append(items, structMemberItem{
			offset: r.GetValueAsInt(constRangeFieldOffset),
			rec:    r,
		})
	}
	for _, sg := range subgroups {
		items = append(items, structMemberItem{
			offset:     sg.GetValueAsInt(constPeripheralSubgroupFieldOffset),
			isSubgroup: true,
			rec:        sg,
		})
	}
	slices.SortStableFunc(items, func(a, b structMemberItem) int {
		return cmp.Compare(a.offset, b.offset)
	})

	position := int64(0)
	var allRegisters []taggedRegister
	var subTypes []*tablegen.Record
	var overlaps []overlapAccessor
	usedUnsafe := false

	for _, item := range items {
		if item.offset > position {
			fmt.Fprintf(builder, "_ [%d]byte\n", item.offset-position)
		}

		if !item.isSubgroup {
			register := item.rec
			count := register.GetValueAsInt(constRegisterFieldCount)
			width := (register.GetValueAsInt(constRangeFieldWidth) / 8) * count
			fieldName := formatRegisterFieldName(register)
			effName := effectiveRegName(register, regPrefix, collisions)
			typeName := formatRegisterTypeNameByString(effName)
			if item.offset < position {
				overlaps = append(overlaps, overlapAccessor{
					recvType:  structTypeName,
					fieldName: fieldName,
					typeName:  typeName,
					offset:    item.offset,
				})
				usedUnsafe = true
				allRegisters = append(allRegisters, taggedRegister{effectiveName: effName, rec: register, siblings: registers})
				continue
			}
			if count > 1 {
				fmt.Fprintf(builder, "%s [%d]%s\n", fieldName, count, typeName)
			} else {
				fmt.Fprintf(builder, "%s %s\n", fieldName, typeName)
			}
			position = item.offset + width
			allRegisters = append(allRegisters, taggedRegister{effectiveName: effName, rec: register, siblings: registers})
		} else {
			sg := item.rec
			sgName := sg.GetValueAsString(constObjectFieldName)
			sgCount := sg.GetValueAsInt(constPeripheralSubgroupFieldCount)
			sgStride := sg.GetValueAsInt(constPeripheralSubgroupFieldStride)
			sgType := sg.GetValueAsDef(constPeripheralSubgroupFieldType)
			subStructName := "_sub" + formatGoIdentifier(formatCamelCase(strings.Split(sgName, "_")...), true)
			fieldName := formatGoIdentifier(formatCamelCase(strings.Split(sgName, "_")...), true)

			elemSize := sgStride
			if elemSize <= 0 && sgType.HasValue(constPeripheralTypeFieldSize) {
				elemSize = sgType.GetValueAsInt(constPeripheralTypeFieldSize)
			}
			if elemSize <= 0 {
				for _, r := range sgType.GetValueAsListOfDefs(constPeripheralTypeFieldRegisters) {
					end := r.GetValueAsInt(constRangeFieldOffset) + (r.GetValueAsInt(constRangeFieldWidth)/8)*r.GetValueAsInt(constRegisterFieldCount)
					if end > elemSize {
						elemSize = end
					}
				}
			}

			if sgCount > 1 {
				fmt.Fprintf(builder, "%s [%d]%s\n", fieldName, sgCount, subStructName)
			} else {
				fmt.Fprintf(builder, "%s %s\n", fieldName, subStructName)
			}
			position = item.offset + elemSize*sgCount
			subTypes = append(subTypes, sg)
		}
	}

	if peripheralType.HasValue(constPeripheralTypeFieldSize) {
		declaredSize := peripheralType.GetValueAsInt(constPeripheralTypeFieldSize)
		if declaredSize > position {
			fmt.Fprintf(builder, "_ [%d]byte\n", declaredSize-position)
		}
	}

	fmt.Fprintf(builder, "}\n\n")

	for _, ov := range overlaps {
		fmt.Fprintf(builder, "func (p *%s) %s() *%s {\n", ov.recvType, ov.fieldName, ov.typeName)
		fmt.Fprintf(builder, "return (*%s)(unsafe.Add(unsafe.Pointer(p), %#x))\n", ov.typeName, ov.offset)
		fmt.Fprintf(builder, "}\n\n")
	}

	// Emit nested subgroup struct types and collect their registers.
	emittedSubStructs := map[string]bool{}
	for _, sg := range subTypes {
		sgName := sg.GetValueAsString(constObjectFieldName)
		subStructName := "_sub" + formatGoIdentifier(formatCamelCase(strings.Split(sgName, "_")...), true)
		if emittedSubStructs[subStructName] {
			continue
		}
		emittedSubStructs[subStructName] = true
		sgType := sg.GetValueAsDef(constPeripheralSubgroupFieldType)
		nextPrefix := sgName
		if regPrefix != "" {
			nextPrefix = regPrefix + "_" + sgName
		}
		fmt.Fprintf(builder, "type %s struct {\n", subStructName)
		subRegs, subUnsafe, err := emitPeripheralBody(builder, sgType, subStructName, nextPrefix, collisions)
		if err != nil {
			return nil, false, err
		}
		if subUnsafe {
			usedUnsafe = true
		}
		allRegisters = append(allRegisters, subRegs...)
	}

	return allRegisters, usedUnsafe, nil
}

func generatePeripheralType(out io.Writer, peripheralType *tablegen.Record, instances []*tablegen.Record, groups []*tablegen.Record, requiredTags []string, optionalTags []string) (int, error) {
	registers := peripheralType.GetValueAsListOfDefs(constPeripheralTypeFieldRegisters)
	var subgroups []*tablegen.Record
	if peripheralType.HasValue(constPeripheralTypeFieldSubgroups) {
		subgroups = peripheralType.GetValueAsListOfDefs(constPeripheralTypeFieldSubgroups)
	}
	if len(instances) == 0 && len(registers) == 0 && len(subgroups) == 0 {
		return 0, nil
	}

	var builder strings.Builder

	peripheralName := peripheralType.GetValueAsString(constObjectFieldName)
	peripheralCount := peripheralType.GetValueAsInt(constPeripheralTypeFieldCount)

	packageName := strings.ToLower(formatGoIdentifier(strings.ToLower(sanitizeName(peripheralName, peripheralName)), true))
	cleanCamel := formatCamelCase(strings.Split(sanitizeName(peripheralName, peripheralName), "_")...)
	className := "_" + formatGoIdentifier(cleanCamel, false)
	regsClassName := "_regs" + formatGoIdentifier(cleanCamel, true)

	if len(requiredTags) > 0 || len(optionalTags) > 0 {
		fmt.Fprintf(&builder, "//go:build %s\n\n", tagsString(requiredTags, optionalTags))
	}

	var bodyBuilder strings.Builder
	bodyStructName := className
	if peripheralCount > 1 {
		memberName := formatGoIdentifier(cleanCamel, true)
		arrayLabel := peripheralType.GetValueAsString(constPeripheralTypeArrayLabel)
		if len(arrayLabel) == 0 {
			arrayLabel = memberName
		}
		arrayLabel = formatGoIdentifier(arrayLabel, true)

		fmt.Fprintf(&bodyBuilder, "%s [%d]%s\n", arrayLabel, peripheralCount, regsClassName)
		fmt.Fprintf(&bodyBuilder, "}\n\n")
		fmt.Fprintf(&bodyBuilder, "type %s struct {\n", regsClassName)
		bodyStructName = regsClassName
	}

	collisions := collectCollidingRegisterTypeNames(peripheralType)
	allRegisters, bodyUsedUnsafe, err := emitPeripheralBody(&bodyBuilder, peripheralType, bodyStructName, "", collisions)
	if err != nil {
		return 0, err
	}

	// A WriteSync register's methods read its status register through
	// unsafe.Add and yield while waiting.
	needRuntime := false
	for _, tr := range allRegisters {
		ws, err := parseWriteSync(tr.rec, tr.siblings)
		if err != nil {
			return 0, fmt.Errorf("register %s: %w", tr.effectiveName, err)
		}
		if ws != nil {
			needRuntime = true
		}
	}

	fmt.Fprintf(&builder, "package %s\n\n", packageName)
	needUnsafe := len(instances) > 0 || bodyUsedUnsafe || needRuntime
	needVolatile := len(registers) > 0 || len(subgroups) > 0
	if needUnsafe || needVolatile {
		fmt.Fprintf(&builder, "import (\n")
		if needRuntime {
			fmt.Fprintf(&builder, "\"runtime\"\n")
		}
		if needUnsafe {
			fmt.Fprintf(&builder, "\"unsafe\"\n")
		}
		if needVolatile {
			fmt.Fprintf(&builder, "\"volatile\"\n")
		}
		fmt.Fprintf(&builder, ")\n\n")
	}

	if len(instances) > 0 {
		fmt.Fprintf(&builder, "var (\n")
		for _, instance := range instances {
			instanceName := instance.GetValueAsString(constObjectFieldName)
			varName := formatGoIdentifier(formatCamelCase(strings.Split(sanitizeName(instanceName, instanceName), "_")...), true)
			baseAddress := instance.GetValueAsInt(constPeripheralInstanceFieldBase)

			fmt.Fprintf(&builder, "%s = (*%s)(unsafe.Pointer(uintptr(%#x)))\n", varName, className, baseAddress)
		}

		if len(groups) > 0 {
			fmt.Fprintf(&builder, "\n")
			for _, group := range groups {
				varName := formatGoIdentifier(group.GetValueAsString(constObjectFieldName), true)
				members := group.GetValueAsListOfDefs(constPeripheralGroupFieldInstances)
				fmt.Fprintf(&builder, "%s = [%d]*%s{\n", varName, len(members), className)
				for _, member := range members {
					instanceName := member.GetValueAsString(constObjectFieldName)
					memberVarName := formatGoIdentifier(formatCamelCase(strings.Split(sanitizeName(instanceName, instanceName), "_")...), true)
					fmt.Fprintf(&builder, "%s,\n", memberVarName)
				}
				fmt.Fprintf(&builder, "}\n")
			}
		}
		fmt.Fprintf(&builder, ")\n\n")
	}

	if len(instances) == 0 {
		fmt.Fprintf(&builder, "type PeripheralType = %s\n\n", className)
	}
	fmt.Fprintf(&builder, "type %s struct {\n", className)
	builder.WriteString(bodyBuilder.String())

	// Generate register types (deduplicated by register type name).
	emittedRegTypes := map[string]bool{}
	for _, tr := range allRegisters {
		rtName := formatRegisterTypeNameByString(tr.effectiveName)
		if emittedRegTypes[rtName] {
			continue
		}
		emittedRegTypes[rtName] = true
		_, err := generateRegister(&builder, tr.rec, tr.effectiveName, tr.siblings)
		if err != nil {
			return 0, err
		}
	}

	// Format the final output.
	srcStr := builder.String()
	src, err := format.Source([]byte(srcStr))
	if err != nil {
		fmt.Fprintf(os.Stderr, "*** START ***\n%s\n*** END ***\n", srcStr)
		return 0, err
	}
	return fmt.Fprint(out, string(src))
}

func generateRegister(out io.Writer, register *tablegen.Record, regName string, siblings []*tablegen.Record) (int, error) {
	var builder strings.Builder

	registerWidth := register.GetValueAsInt(constRangeFieldWidth)
	registerTypeName := formatRegisterTypeNameByString(regName)
	registerDescription := register.GetValueAsString(constObjectFieldDescription)
	registerUnderlyingType, err := typeForWidth(registerWidth)
	if err != nil {
		return 0, err
	}

	addr := fmt.Sprintf("(*%s)(r)", registerUnderlyingType)
	load := fmt.Sprintf("volatile.LoadUint%d(%s)", registerWidth, addr)

	if len(registerDescription) > 0 {
		fmt.Fprintf(&builder, "// %s %s\n", registerTypeName, registerDescription)
	}

	fmt.Fprintf(&builder, "type %s %s\n\n", registerTypeName, registerUnderlyingType)

	fields := register.GetValueAsListOfDefs(constRegisterFieldFields)
	modes := make([]accessMode, len(fields))
	var masks registerWriteMasks
	for i, field := range fields {
		value := field.GetValueAsDef(constFieldFieldAccess).GetValueAsString(constAccessModeValue)
		mode, err := parseAccessMode(value)
		if err != nil {
			return 0, fmt.Errorf("register %s field %s: %w", regName, field.GetValueAsString(constObjectFieldName), err)
		}
		modes[i] = mode
		width := field.GetValueAsInt(constRangeFieldWidth)
		mask := uint64((1<<width)-1) << field.GetValueAsInt(constRangeFieldOffset)
		switch {
		case mode.isAction():
			masks.hasAction = true
			if mode.write == writeZeroToClear {
				masks.zeroToClear |= mask
			}
		case mode.read && mode.write == writePlain:
			masks.keep |= mask
		}
		if mode.readClears {
			masks.readClears = append(masks.readClears, formatRegisterFieldName(field))
		}
	}

	rb, err := parseReadBack(register)
	if err != nil {
		return 0, fmt.Errorf("register %s: %w", regName, err)
	}
	ws, err := parseWriteSync(register, siblings)
	if err != nil {
		return 0, fmt.Errorf("register %s: %w", regName, err)
	}
	switch {
	case rb.noReadModifyWrite() && ws != nil:
		return 0, fmt.Errorf("register %s: a ReadBack other than ReadsWritten and a WriteSync together are not supported", regName)
	case rb.noReadModifyWrite() && masks.hasAction:
		return 0, fmt.Errorf("register %s: a ReadBack other than ReadsWritten is not supported on a register with action fields", regName)
	}
	// readNote is added to the doc of every method that reads the register.
	readNote := rb.loadNote()
	if ws != nil {
		readNote = "A read may be stale while a write is in progress (see WriteComplete)."
	}

	// base is the value a store to an action register starts from when it
	// changes only the bits in exclude: the readable plain fields read back,
	// the zero-to-clear flags written as 1 so that they stay as they are, and
	// every write-one action bit written as 0 so that it does nothing.
	base := func(exclude uint64) (expr string, loads bool) {
		keep := masks.keep &^ exclude
		if keep == 0 {
			return fmt.Sprintf("%s(%#x)", registerUnderlyingType, masks.zeroToClear), false
		}
		expr = fmt.Sprintf("(%s&%#x)", load, keep)
		if masks.zeroToClear != 0 {
			expr = fmt.Sprintf("(%s|%#x)", expr, masks.zeroToClear)
		}
		return expr, true
	}
	readClearsNote := ""
	if len(masks.readClears) > 0 {
		readClearsNote = fmt.Sprintf("Reading the register clears %s.", strings.Join(masks.readClears, ", "))
	}
	methods := map[string]bool{"Load": true, "Store": true, "StoreBits": true, "ClearBits": true, "HasBits": true,
		"LoadValue": true, "StoreValue": true, "WriteComplete": true, "WaitWrite": true, "StoreAndWait": true}
	// waitStmt follows every store a setter makes to a WriteSync register.
	waitStmt := ""
	if ws != nil {
		waitStmt = "r.WaitWrite()"
	}
	methodName := func(name string) string {
		for methods[name] {
			name += "Field"
		}
		methods[name] = true
		return name
	}

	// Generate generic API.
	if readNote != "" {
		fmt.Fprintf(&builder, "// Load reads the register. %s\n", readNote)
	}
	fmt.Fprintf(&builder, "func (r *%s) Load() %s {\n", registerTypeName, registerUnderlyingType)
	fmt.Fprintf(&builder, "return %s\n", load)
	fmt.Fprintf(&builder, "}\n\n")

	if ws != nil {
		fmt.Fprintf(&builder, "// Store writes value without waiting for the write to complete: see\n")
		fmt.Fprintf(&builder, "// StoreAndWait.\n")
	}
	fmt.Fprintf(&builder, "func (r *%s) Store(value %s) {\n", registerTypeName, registerUnderlyingType)
	fmt.Fprintf(&builder, "volatile.StoreUint%d(%s, value)\n", registerWidth, addr)
	fmt.Fprintf(&builder, "}\n\n")

	if masks.hasAction {
		expr, _ := base(0)
		storeBits, clearBits := expr+"|mask", expr+"&^mask"
		if expr == fmt.Sprintf("%s(0x0)", registerUnderlyingType) {
			storeBits, clearBits = "mask", "0"
		}
		fmt.Fprintf(&builder, "// StoreBits writes 1 to the bits in mask on top of the readable plain\n")
		fmt.Fprintf(&builder, "// fields. Writing 1 to an action bit performs its action (clear, set or\n")
		fmt.Fprintf(&builder, "// toggle); the other action bits are written so that they do nothing.\n")
		if ws != nil {
			fmt.Fprintf(&builder, "// It waits for the write to complete.\n")
		}
		fmt.Fprintf(&builder, "func (r *%s) StoreBits(mask %s) {\n", registerTypeName, registerUnderlyingType)
		fmt.Fprintf(&builder, "volatile.StoreUint%d(%s, %s)\n", registerWidth, addr, storeBits)
		if waitStmt != "" {
			fmt.Fprintf(&builder, "%s\n", waitStmt)
		}
		fmt.Fprintf(&builder, "}\n\n")

		fmt.Fprintf(&builder, "// ClearBits writes 0 to the bits in mask on top of the readable plain\n")
		fmt.Fprintf(&builder, "// fields; writing 0 to a zero-to-clear flag clears it. The other action\n")
		fmt.Fprintf(&builder, "// bits are written so that they do nothing.\n")
		if ws != nil {
			fmt.Fprintf(&builder, "// It waits for the write to complete.\n")
		}
		fmt.Fprintf(&builder, "func (r *%s) ClearBits(mask %s) {\n", registerTypeName, registerUnderlyingType)
		fmt.Fprintf(&builder, "volatile.StoreUint%d(%s, %s)\n", registerWidth, addr, clearBits)
		if waitStmt != "" {
			fmt.Fprintf(&builder, "%s\n", waitStmt)
		}
		fmt.Fprintf(&builder, "}\n\n")
	} else if !rb.noReadModifyWrite() {
		if ws != nil {
			fmt.Fprintf(&builder, "// StoreBits sets the bits in mask and waits for the write to complete.\n")
		}
		fmt.Fprintf(&builder, "func (r *%s) StoreBits(mask %s) {\n", registerTypeName, registerUnderlyingType)
		fmt.Fprintf(&builder, "value := %s\n", load)
		fmt.Fprintf(&builder, "volatile.StoreUint%d(%s, value|mask)\n", registerWidth, addr)
		if waitStmt != "" {
			fmt.Fprintf(&builder, "%s\n", waitStmt)
		}
		fmt.Fprintf(&builder, "}\n\n")

		if ws != nil {
			fmt.Fprintf(&builder, "// ClearBits clears the bits in mask and waits for the write to complete.\n")
		}
		fmt.Fprintf(&builder, "func (r *%s) ClearBits(mask %s) {\n", registerTypeName, registerUnderlyingType)
		fmt.Fprintf(&builder, "value := %s\n", load)
		fmt.Fprintf(&builder, "volatile.StoreUint%d(%s, value &^ mask)\n", registerWidth, addr)
		if waitStmt != "" {
			fmt.Fprintf(&builder, "%s\n", waitStmt)
		}
		fmt.Fprintf(&builder, "}\n\n")
	}

	fmt.Fprintf(&builder, "func (r *%s) HasBits(mask %s) bool {\n", registerTypeName, registerUnderlyingType)
	fmt.Fprintf(&builder, "value := %s\n", load)
	fmt.Fprintf(&builder, "return value&mask != 0")
	fmt.Fprintf(&builder, "}\n\n")

	for fieldIndex, field := range fields {
		mode := modes[fieldIndex]
		fieldName := formatRegisterFieldName(field)
		fieldDescription := field.GetValueAsString(constObjectFieldDescription)
		fieldOffset := field.GetValueAsInt(constRangeFieldOffset)
		fieldWidth := field.GetValueAsInt(constRangeFieldWidth)
		fieldEnums := field.GetValueAsListOfDefs(constFieldFieldEnums)
		fieldEnumType := formatRegisterFieldEnumTypeNameByString(regName, field)
		fieldUnderlyingType, err := typeForWidth(fieldWidth)
		if err != nil {
			return 0, err
		}

		// Generate constants.
		constPrefix := formatRegisterConstPrefixByString(regName, field)
		constShift := fmt.Sprintf("%sShift", constPrefix)
		constMask := fmt.Sprintf("%sMask", constPrefix)
		mask := ((1 << fieldWidth) - 1) << fieldOffset

		if len(fieldEnums) > 0 {
			enumUnderlying := fieldUnderlyingType
			if fieldWidth == 1 {
				enumUnderlying = "bool"
			}
			fmt.Fprintf(&builder, "type %s %s\n\n", fieldEnumType, enumUnderlying)
		}

		fmt.Fprintf(&builder, "const (\n")

		paramType := fieldUnderlyingType
		if len(fieldEnums) > 0 {
			for _, enum := range fieldEnums {
				paramType = fieldEnumType
				enumName := formatRegisterFieldEnumValueNameByString(regName, field, enum)
				enumDescription := enum.GetValueAsString(constObjectFieldDescription)
				enumValue := enum.GetValueAsInt(constEnumFieldValue)

				trailingNewline := false
				if len(enumDescription) > 0 {
					fmt.Fprintf(&builder, "// %s %s\n", enumName, enumDescription)
					trailingNewline = true
				}

				if fieldWidth == 1 {
					if enumValue == 0 {
						fmt.Fprintf(&builder, "%s %s = false\n", enumName, fieldEnumType)
					} else {
						fmt.Fprintf(&builder, "%s %s = true\n", enumName, fieldEnumType)
					}
				} else {
					fmt.Fprintf(&builder, "%s %s = %#x\n", enumName, fieldEnumType, enumValue)
				}

				if trailingNewline {
					fmt.Fprintf(&builder, "\n")
				}
			}
			fmt.Fprintf(&builder, "\n")
		} else if fieldWidth == 1 {
			paramType = "bool"
		}

		fmt.Fprintf(&builder, "%s = %d\n", constShift, fieldOffset)
		fmt.Fprintf(&builder, "%s = %#x\n", constMask, mask)
		fmt.Fprintf(&builder, ")\n\n")

		if mode.read {
			// Generate read API.
			getName := methodName("Get" + fieldName)
			if len(fieldDescription) > 0 {
				fmt.Fprintf(&builder, "// %s %s\n", getName, fieldDescription)
			}
			if readClearsNote != "" {
				if len(fieldDescription) > 0 {
					fmt.Fprintf(&builder, "//\n")
				}
				fmt.Fprintf(&builder, "// %s\n", readClearsNote)
			}
			if readNote != "" {
				if len(fieldDescription) > 0 || readClearsNote != "" {
					fmt.Fprintf(&builder, "//\n")
				}
				fmt.Fprintf(&builder, "// %s\n", readNote)
			}

			if fieldWidth == 1 {
				retType := "bool"
				if len(fieldEnums) > 0 {
					retType = paramType
				}
				fmt.Fprintf(&builder, "func (r *%s) %s() %s {\n", registerTypeName, getName, retType)
				fmt.Fprintf(&builder, "return (%s&%s) != 0\n", load, constMask)
				fmt.Fprintf(&builder, "}\n\n")
			} else {
				fmt.Fprintf(&builder, "func (r *%s) %s() %s {\n", registerTypeName, getName, paramType)
				fmt.Fprintf(&builder, "return %s((%s&%s) >> %s)\n", paramType, load, constMask, constShift)
				fmt.Fprintf(&builder, "}\n\n")
			}
		}

		if mode.write == writeNone || rb.noReadModifyWrite() {
			continue
		}
		if !masks.hasAction {
			description := fieldDescription
			if ws != nil {
				description = joinDoc(description, "The setter waits for the write to complete (see WaitWrite).")
			}
			emitPlainSetter(&builder, registerTypeName, methodName("Set"+fieldName), description, readClearsNote,
				fieldWidth, paramType, registerWidth, registerUnderlyingType, addr, load, constMask, constShift, waitStmt)
			continue
		}
		description := fieldDescription
		if ws != nil {
			description = joinDoc(description, "The setter waits for the write to complete (see WaitWrite).")
		}
		emitActionRegisterSetter(&builder, registerTypeName, mode, fieldName, description, readClearsNote, methodName,
			fieldWidth, uint64(mask), paramType, registerWidth, registerUnderlyingType, addr, constMask, constShift, base,
			waitStmt)
	}

	if rb.noReadModifyWrite() || ws != nil {
		valueType := formatGoIdentifier(formatCamelCase("register", formatCamelCase(strings.Split(regName, "_")...), "Value"), true)
		if err := emitValueBuilder(&builder, registerTypeName, valueType, registerUnderlyingType, registerWidth, rb, ws,
			regName, fields, modes); err != nil {
			return 0, fmt.Errorf("register %s: %w", regName, err)
		}
	}
	if ws != nil {
		emitWriteSyncMethods(&builder, registerTypeName, registerUnderlyingType, ws)
	}

	return fmt.Fprint(out, builder.String())
}

func formatRegisterConstPrefixByString(registerName string, field *tablegen.Record) string {
	registerName = formatCamelCase(strings.Split(registerName, "_")...)

	fieldName := field.GetValueAsString(constObjectFieldName)
	fieldName = formatCamelCase(strings.Split(fieldName, "_")...)
	return formatGoIdentifier(formatCamelCase("Register", registerName, "Field", fieldName), true)
}

func formatRegisterFieldName(def *tablegen.Record) string {
	fieldName := def.GetValueAsString(constObjectFieldName)
	fieldName = formatCamelCase(strings.Split(fieldName, "_")...)
	return formatGoIdentifier(strings.ToLower(fieldName), true)
}

func formatRegisterTypeName(def *tablegen.Record) string {
	return formatRegisterTypeNameByString(def.GetValueAsString(constObjectFieldName))
}

func formatRegisterTypeNameByString(registerName string) string {
	registerName = formatCamelCase(strings.Split(registerName, "_")...)

	return formatGoIdentifier(formatCamelCase("register", registerName, "Type"), true)
}

func formatRegisterFieldEnumTypeNameByString(registerName string, field *tablegen.Record) string {
	registerName = formatCamelCase(strings.Split(registerName, "_")...)

	fieldName := field.GetValueAsString(constObjectFieldName)
	return formatGoIdentifier(formatCamelCase("Register", registerName, "Field", fieldName, "Enum", "Type"), true)
}

func formatRegisterFieldEnumValueNameByString(registerName string, field, enum *tablegen.Record) string {
	registerName = formatCamelCase(strings.Split(registerName, "_")...)

	fieldName := field.GetValueAsString(constObjectFieldName)
	fieldName = formatCamelCase(strings.Split(fieldName, "_")...)
	enumName := enum.GetValueAsString(constObjectFieldName)
	return formatGoIdentifier(formatCamelCase("Register", registerName, "Field", fieldName, "Enum", enumName), true)
}
