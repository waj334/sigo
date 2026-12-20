package main

import (
	"cmp"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/cmd/tbdef-gen/common"
	"pkg.si-go.dev/sigo/cmd/tbdef-gen/svd"
)

func translateSVD(ctx context.Context, inputFilename string) error {
	// Open the input file.
	file, err := os.Open(inputFilename)
	if err != nil {
		return err
	}

	// Read the file into memory.
	b, err := io.ReadAll(file)
	if err != nil {
		return err
	}

	// Unmarshal in the SVD.
	var element svd.DeviceElement
	err = xml.Unmarshal(b, &element)
	if err != nil {
		return err
	}

	// Map instances to their respective base peripheral.
	instanceMap := map[int][]svd.PeripheralElement{}
	for i, peripheral := range element.Peripherals.Elements {
		if peripheral.DerivedFrom != nil {
			derivedFrom := *peripheral.DerivedFrom
			index, ok := element.Peripherals.Find(derivedFrom)
			if ok {
				instanceMap[index] = append(instanceMap[index], peripheral)
			}
		} else {
			instanceMap[i] = append(instanceMap[i], peripheral)
		}
	}

	var includes []string
	for baseIndex, instances := range instanceMap {
		// Look up the base peripheral that the instances will be created from.
		basePeripheral := element.Peripherals.Elements[baseIndex]

		// Format the base filename.
		peripheralName := sanitizeName(basePeripheral.Name, basePeripheral.Name)
		peripheralName = strings.ToLower(peripheralName)

		// Format the path to the peripheral TableGen file.
		filename := filepath.Join(outputDirectory, "peripherals", peripheralName+".td")

		// Add this file to the list of includes.
		includes = append(includes, filename)

		// Create the directory.
		err = os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			return err
		}

		// Create the peripheral TableGen file that will be written to.
		file, err = os.OpenFile(filename, os.O_RDWR|os.O_CREATE|os.O_TRUNC, os.ModePerm)
		if err != nil {
			return err
		}

		// Write the contents of the peripheral TableGen file.
		_, err = generatePeripheral(ctx, file, basePeripheral, instances)
		if err != nil {
			return err
		}
	}

	{
		// Format the path to the series TableGen file.
		filename := filepath.Join(outputDirectory, "platform.td")

		// Create the directory.
		err = os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			return err
		}

		// Create the peripheral TableGen file that will be written to.
		file, err = os.OpenFile(filename, os.O_RDWR|os.O_CREATE|os.O_TRUNC, os.ModePerm)
		if err != nil {
			return err
		}

		// Write the contents of the peripheral TableGen file.
		_, err = generateSeries(ctx, file, element, includes)
		if err != nil {
			return err
		}
	}

	{
		// Format the path to the series init source file.
		filename := filepath.Join(outputDirectory, "init.go")

		// Create the directory.
		err = os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			return err
		}

		// Create the peripheral TableGen file that will be written to.
		file, err = os.OpenFile(filename, os.O_RDWR|os.O_CREATE|os.O_TRUNC, os.ModePerm)
		if err != nil {
			return err
		}

		fmt.Fprintf(file, "// TODO: Add build tags below to control which target MCU variants can import this package.\n")
		fmt.Fprintf(file, "//go:build variantA || variantB || varintC\n\n")
		fmt.Fprintf(file, "package def\n\n")
	}

	return nil
}

func hasRegistersOrClusters(p svd.PeripheralElement) bool {
	if p.Registers == nil {
		return false
	}
	return len(p.Registers.RegisterElements) > 0 || len(p.Registers.ClusterElements) > 0
}

func expandStridedRegisters(regs []svd.RegisterElement) []svd.RegisterElement {
	out := make([]svd.RegisterElement, 0, len(regs))
	for _, reg := range regs {
		width := 32
		if reg.Size != 0 {
			width = int(reg.Size.Value())
		}
		count := int(reg.Count.Value())
		inc := int(reg.Increment.Value())
		if count > 1 && inc > 0 && inc != width/8 {
			indices := parseDimIndices(reg.DimIndex, count)
			for i := 0; i < count; i++ {
				elem := reg
				elem.Count = 0
				elem.Increment = 0
				elem.DimIndex = ""
				elem.AddressOffset = common.Address(int(reg.AddressOffset.Value()) + i*inc)
				idx := indices[i]
				if strings.Contains(elem.Name, "%s") {
					elem.Name = strings.ReplaceAll(elem.Name, "[%s]", idx)
					elem.Name = strings.ReplaceAll(elem.Name, "%s", idx)
				} else {
					elem.Name = elem.Name + idx
				}
				if strings.Contains(elem.DisplayName, "%s") {
					elem.DisplayName = strings.ReplaceAll(elem.DisplayName, "[%s]", idx)
					elem.DisplayName = strings.ReplaceAll(elem.DisplayName, "%s", idx)
				} else if elem.DisplayName != "" {
					elem.DisplayName = elem.DisplayName + idx
				}
				out = append(out, elem)
			}
			continue
		}
		out = append(out, reg)
	}
	return out
}

func parseDimIndices(dimIndex string, count int) []string {
	dimIndex = strings.TrimSpace(dimIndex)
	if dimIndex != "" {
		if strings.Contains(dimIndex, ",") {
			parts := strings.Split(dimIndex, ",")
			if len(parts) == count {
				for i := range parts {
					parts[i] = strings.TrimSpace(parts[i])
				}
				return parts
			}
		} else if loStr, hiStr, ok := strings.Cut(dimIndex, "-"); ok {
			lo, err1 := strconv.Atoi(strings.TrimSpace(loStr))
			hi, err2 := strconv.Atoi(strings.TrimSpace(hiStr))
			if err1 == nil && err2 == nil && hi-lo+1 == count {
				res := make([]string, count)
				for i := 0; i < count; i++ {
					res[i] = strconv.Itoa(lo + i)
				}
				return res
			}
		}
	}
	res := make([]string, count)
	for i := 0; i < count; i++ {
		res[i] = strconv.Itoa(i)
	}
	return res
}

func parseSVDEnumValue(raw string) (uint64, bool) {
	s := strings.ToLower(strings.TrimSpace(strings.Trim(raw, "\"")))
	if s == "" || strings.Contains(s, "x") && !strings.HasPrefix(s, "0x") {
		return 0, false
	}
	if strings.HasPrefix(s, "0x") {
		if strings.Contains(s[2:], "x") {
			return 0, false
		}
		v, err := strconv.ParseUint(s[2:], 16, 64)
		return v, err == nil
	}
	if strings.HasPrefix(s, "0b") {
		v, err := strconv.ParseUint(s[2:], 2, 64)
		return v, err == nil
	}
	if strings.HasPrefix(s, "#") {
		v, err := strconv.ParseUint(s[1:], 2, 64)
		return v, err == nil
	}
	v, err := strconv.ParseUint(s, 10, 64)
	return v, err == nil
}

func writeRegistersList(builder *strings.Builder, regs []svd.RegisterElement) {
	regs = expandStridedRegisters(regs)
	if len(regs) == 0 {
		return
	}
	slices.SortFunc(regs, func(a, b svd.RegisterElement) int {
		return cmp.Compare(a.AddressOffset, b.AddressOffset)
	})

	fmt.Fprintf(builder, "  let registers = [\n")
	for _, reg := range regs {
		regName := strings.ToUpper(sanitizeName(reg.DisplayName, reg.Name))
		offset := reg.AddressOffset.Value()
		width := 32 // fallback default

		if reg.Size != 0 {
			width = int(reg.Size.Value())
		}

		count := 1
		if reg.Count > 1 {
			count = int(reg.Count.Value())
		}

		regDesc := ""
		if len(reg.Description) > 0 {
			regDesc = sanitizeDescription(reg.Description)
		}

		if count > 1 {
			fmt.Fprintf(builder, "    RepeatingRegister<\"%s\", %d, %#x, %d, [\n", regName, count, offset, width)
		} else {
			fmt.Fprintf(builder, "    Register<\"%s\", %#x, %d, [\n", regName, offset, width)
		}

		// Sort fields by offset.
		fieldOffsetWidth := func(field svd.FieldElement) (int, int) {
			if len(field.BitRange) > 0 {
				return bitRangeToOffsetWidth(field.BitRange)
			}
			if field.LSB != nil && field.MSB != nil {
				lo := int(field.LSB.Value())
				hi := int(field.MSB.Value())
				return lo, hi - lo + 1
			}
			return int(field.BitOffset.Value()), int(field.BitWidth.Value())
		}
		slices.SortFunc(reg.Fields.Elements, func(a, b svd.FieldElement) int {
			oa, _ := fieldOffsetWidth(a)
			ob, _ := fieldOffsetWidth(b)
			return cmp.Compare(oa, ob)
		})

		// Fields
		for _, field := range reg.Fields.Elements {
			fieldName := strings.ToUpper(sanitizeName(field.Name, ""))
			fieldDesc := ""
			if len(field.Description) > 0 {
				fieldDesc = sanitizeDescription(field.Description)
			}

			offset, width := fieldOffsetWidth(field)

			rawAccess := field.Access
			if rawAccess == "" {
				rawAccess = reg.Access
			}
			modifiedWriteValues := field.ModifiedWriteValues
			if modifiedWriteValues == "" {
				modifiedWriteValues = reg.ModifiedWriteValues
			}
			readAction := field.ReadAction
			if readAction == "" {
				readAction = reg.ReadAction
			}
			access := accessMode(rawAccess, modifiedWriteValues, readAction)

			fmt.Fprintf(builder, "      Field<\"%s\", %d, %d, %s", fieldName, offset, width, access)

			if fieldDesc != "" {
				fmt.Fprintf(builder, ", \"%s\"", fieldDesc)
			}

			namedEnums := []string{}
			seenEnumNames := map[string]int{}
			for _, enum := range field.EnumeratedValues.Elements {
				enumName := sanitizeName(enum.Name, "")
				if enumName == "" {
					continue // skip unnamed enums
				}
				val, ok := parseSVDEnumValue(enum.Value)
				if !ok {
					continue // skip default or wildcard (don't-care 'x') SVD enums
				}
				key := strings.ToLower(enumName)
				if seenEnumNames[key] > 0 {
					enumName = fmt.Sprintf("%s_%d", enumName, val)
				}
				seenEnumNames[key]++
				enumDesc := ""
				if len(enum.Description) > 0 {
					enumDesc = sanitizeDescription(enum.Description)
				}

				var enumBuilder strings.Builder
				fmt.Fprintf(&enumBuilder, "        Enum<\"%s\", %d", enumName, val)
				if enumDesc != "" {
					fmt.Fprintf(&enumBuilder, ", \"%s\"", enumDesc)
				}
				fmt.Fprintf(&enumBuilder, ">,\n")

				namedEnums = append(namedEnums, enumBuilder.String())
			}

			if len(namedEnums) > 0 {
				if fieldDesc == "" {
					fmt.Fprintf(builder, ", \"\"")
				}
				fmt.Fprintf(builder, ", [\n")
				for _, enumStr := range namedEnums {
					builder.WriteString(enumStr)
				}
				fmt.Fprintf(builder, "      ]")
			}

			fmt.Fprintf(builder, ">,\n")
		}

		fmt.Fprintf(builder, "    ], \"%s\">,\n", regDesc)
	}
	fmt.Fprintf(builder, "  ];\n")
}

func generatePeripheral(ctx context.Context, out io.Writer, peripheral svd.PeripheralElement, instances []svd.PeripheralElement) (int, error) {
	var builder strings.Builder

	defName := fmt.Sprintf("%sPeripheral", peripheral.Name)
	name := sanitizeName(peripheral.Name, peripheral.Name)
	description := ""
	if peripheral.Description != nil {
		description = sanitizeDescription(*peripheral.Description)
	}

	if !hasRegistersOrClusters(peripheral) {
		return 0, nil
	}

	fmt.Fprintf(&builder, "#ifndef _PERIPHERALS_%s_TD\n", strings.ToUpper(name))
	fmt.Fprintf(&builder, "#define _PERIPHERALS_%s_TD\n\n", strings.ToUpper(name))
	fmt.Fprintf(&builder, "include \"base.td\"\n\n")

	clusters := slices.Clone(peripheral.Registers.ClusterElements)
	slices.SortFunc(clusters, func(a, b svd.ClusterElement) int {
		return cmp.Compare(a.AddressOffset, b.AddressOffset)
	})

	for _, cluster := range clusters {
		clusterName := strings.ToUpper(sanitizeName(cluster.Name, cluster.Name))
		clusterDefName := fmt.Sprintf("%s_%sPeripheral", peripheral.Name, clusterName)
		clusterDesc := sanitizeDescription(cluster.Description)
		fmt.Fprintf(&builder, "def %s : PeripheralType<\"%s\", \"%s\"> {\n", clusterDefName, clusterName, clusterDesc)
		fmt.Fprintf(&builder, "  let accessWidth = 32;\n")
		if cluster.Increment > 0 {
			fmt.Fprintf(&builder, "  let size = %#x;\n", cluster.Increment.Value())
		}
		writeRegistersList(&builder, cluster.Registers)
		fmt.Fprintf(&builder, "}\n\n")
	}

	if description != "" {
		fmt.Fprintf(&builder, "def %s : PeripheralType<\"%s\", \"%s\"> {\n", defName, name, description)
	} else {
		fmt.Fprintf(&builder, "def %s : PeripheralType<\"%s\"> {\n", defName, name)
	}

	fmt.Fprintf(&builder, "  let accessWidth = 32;\n")
	if len(clusters) > 0 {
		fmt.Fprintf(&builder, "  let subgroups = [\n")
		for _, cluster := range clusters {
			clusterName := strings.ToUpper(sanitizeName(cluster.Name, cluster.Name))
			clusterDefName := fmt.Sprintf("%s_%sPeripheral", peripheral.Name, clusterName)
			count := 1
			if cluster.Count > 1 {
				count = int(cluster.Count.Value())
			}
			stride := 0
			if cluster.Increment > 0 {
				stride = int(cluster.Increment.Value())
			}
			fmt.Fprintf(&builder, "    PeripheralSubgroup<\"%s\", %#x, %d, %s, %d>,\n",
				clusterName, cluster.AddressOffset.Value(), count, clusterDefName, stride)
		}
		fmt.Fprintf(&builder, "  ];\n")
	}
	writeRegistersList(&builder, peripheral.Registers.RegisterElements)

	fmt.Fprintf(&builder, "}\n\n")

	if len(instances) > 0 {
		// Sort instances by address.
		slices.SortFunc(instances, func(a, b svd.PeripheralElement) int {
			return cmp.Compare(a.BaseAddress, b.BaseAddress)
		})

		instanceClassName := fmt.Sprintf("%sInstance", name)
		fmt.Fprintf(&builder, "class %s<string Name, int Base> : PeripheralInstance<Name, Base, %s>;\n", instanceClassName, defName)
		for _, instance := range instances {
			instanceName := sanitizeName(instance.Name, instance.Name)
			fmt.Fprintf(&builder, "def %s : %s<\"%s\", %#x>;\n", instanceName, instanceClassName, instanceName, instance.BaseAddress.Value())
		}
		fmt.Fprintf(&builder, "\n")
	}

	fmt.Fprintf(&builder, "#endif // _PERIPHERALS_%s_TD\n", strings.ToUpper(name))

	return writeFormatted(out, builder.String())
}

func generateSeries(ctx context.Context, out io.Writer, device svd.DeviceElement, includes []string) (int, error) {
	var builder strings.Builder

	name := sanitizeName(device.Name, device.Name)
	baseVariantClassType := "Variant"

	fmt.Fprintf(&builder, "#ifndef _%s_TD\n", strings.ToUpper(name))
	fmt.Fprintf(&builder, "#define _%s_TD\n\n", strings.ToUpper(name))
	fmt.Fprintf(&builder, "include \"base.td\"\n")

	var arch string
	switch strings.ToUpper(device.CPU.Name) {
	case "CM0":
		arch = "CortexM0"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM0PLUS":
		arch = "CortexM0Plus"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM0+":
		arch = "CortexM0Plus"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM1":
		arch = "CortexM1"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM3":
		arch = "CortexM3"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM4":
		arch = "CortexM4"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM7":
		arch = "CortexM7"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM23":
		arch = "CortexM23"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM33":
		arch = "CortexM33"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM35P":
		arch = "CortexM35P"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM52":
		arch = "CortexM52"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM55":
		arch = "CortexM55"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	case "CM85":
		arch = "CortexM85"
		baseVariantClassType = "CortexMVariant"
		writeCortexMIncludes(&builder)
	default:
		return 0, errors.New("unknown architecture " + device.CPU.Name)
	}

	// Sort includes.
	slices.Sort(includes)

	// Generate includes section.
	fmt.Fprintf(&builder, "\n")
	for _, include := range includes {
		include, err := filepath.Rel(outputDirectory, include)
		if err != nil {
			return 0, err
		}

		fmt.Fprintf(&builder, "include \"%s\"\n", include)
	}
	fmt.Fprintf(&builder, "\n")

	// Sort peripherals by name.
	slices.SortFunc(device.Peripherals.Elements, func(a, b svd.PeripheralElement) int {
		return strings.Compare(a.Name, b.Name)
	})

	// Generate peripheral list.
	fmt.Fprintf(&builder, "defvar peripherals = [\n")
	for _, peripheral := range device.Peripherals.Elements {
		if !hasRegistersOrClusters(peripheral) {
			// Skip peripherals that don't have registers.
			continue
		}

		defName := fmt.Sprintf("%sPeripheral", peripheral.Name)
		fmt.Fprintf(&builder, "  %s,\n", defName)
	}
	fmt.Fprintf(&builder, "];\n\n")

	// Gather interrupts (deduplicated by line number; derived peripherals may repeat them).
	interrupts := make([]svd.InterruptElement, 0, len(device.Peripherals.Elements))
	seenLines := map[int]bool{}
	for _, peripheral := range device.Peripherals.Elements {
		if peripheral.Interrupts != nil {
			for _, interrupt := range *peripheral.Interrupts {
				if seenLines[interrupt.Value] {
					continue
				}
				seenLines[interrupt.Value] = true
				interrupts = append(interrupts, interrupt)
			}
		}
	}

	// Sort the interrupts by line number.
	slices.SortFunc(interrupts, func(a, b svd.InterruptElement) int {
		return cmp.Compare(a.Value, b.Value)
	})

	if len(interrupts) > 0 {
		// Generate the interrupt list.
		fmt.Fprintf(&builder, "defvar interrupts = [\n")
		for _, interrupt := range interrupts {
			interruptName := strings.ToUpper(sanitizeName(interrupt.Name, interrupt.Name))
			if len(interrupt.Description) > 0 {
				description := sanitizeDescription(interrupt.Description)
				fmt.Fprintf(&builder, "  Interrupt<\"%s\", %d, \"%s\">,\n", interruptName, interrupt.Value, description)
			} else {
				fmt.Fprintf(&builder, "  Interrupt<\"%s\", %d>,\n", interruptName, interrupt.Value)
			}
		}
		fmt.Fprintf(&builder, "];\n\n")
	}

	// Generate default tags list.
	fmt.Fprintf(&builder, "defvar tags = [ \"%s\" ];\n\n", strings.ToLower(name))

	// Generate the variant class type.
	variantClassType := fmt.Sprintf("%sVariant", name)
	fmt.Fprintf(&builder,
		`class %s<string Name, list<MemoryRange> Memories, MemoryUnit StackSize, list<string> Tags = [], 
    string Description = ""> 
      : %s<Name, Memories, interrupts, StackSize, !listconcat(tags, Tags), Description>;`+"\n\n",
		variantClassType, baseVariantClassType)

	// Generate variants.
	fmt.Fprintf(&builder, "def %s : Series<\"%s\", %s> {\n", name, name, arch)
	fmt.Fprintf(&builder, "  let variants = [];\n")
	fmt.Fprintf(&builder, "  let peripheralTypes = peripherals;\n")
	fmt.Fprintf(&builder, "}\n\n")

	fmt.Fprintf(&builder, "#endif // _%s_TD\n", strings.ToUpper(name))
	return writeFormatted(out, builder.String())
}

// accessMode returns the base.td AccessMode of a field from its SVD access,
// modifiedWriteValues and readAction.
func accessMode(svdAccess, modifiedWriteValues, readAction string) string {
	var read, write bool
	switch strings.ToLower(svdAccess) {
	case "read-only":
		read = true
	case "write-only", "writeonce":
		write = true
	default: // read-write, read-writeOnce, or unspecified
		read, write = true, true
	}

	if write {
		prefix := "ReadWrite"
		if !read {
			prefix = "Write"
		}
		switch modifiedWriteValues {
		case "oneToClear":
			return prefix + "OneToClear"
		case "oneToSet":
			return prefix + "OneToSet"
		case "oneToToggle":
			return prefix + "OneToToggle"
		case "zeroToClear":
			if read {
				return "ReadWriteZeroToClear"
			}
		}
		// zeroToSet, zeroToToggle, clear, set and modify have no AccessMode:
		// zeroToSet and zeroToToggle do not occur in practice, and the others
		// describe what the hardware does after a write rather than what the
		// written value does.
	}

	switch {
	case read && !write && readAction == "clear":
		return "ReadClear"
	case read && write:
		return "ReadWrite"
	case read:
		return "Read"
	default:
		return "Write"
	}
}

func bitRangeToOffsetWidth(br string) (offset, width int) {
	// Format: [high:low]
	var hi, lo int
	fmt.Sscanf(br, "[%d:%d]", &hi, &lo)
	return lo, hi - lo + 1
}

func writeCortexMIncludes(out io.Writer) {
	fmt.Fprintf(out, "include \"arm/cortexm/interrupts.td\"\n")
	fmt.Fprintf(out, "include \"arm/cortexm/registers.td\"\n")
	fmt.Fprintf(out, "include \"arm/cortexm/variant.td\"\n")
	fmt.Fprintf(out, "include \"arm/family.td\"\n")
}
