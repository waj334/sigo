package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

var (
	input     string
	outputDir string
	includes  includeDirs
)

type includeDirs []string

func (i *includeDirs) String() string {
	return fmt.Sprintf("%v", *i)
}

func (i *includeDirs) Set(value string) error {
	*i = append(*i, value)
	return nil
}

func init() {
	flag.StringVar(&input, "in", "", "input file")
	flag.StringVar(&outputDir, "out", "", "output directory")
	flag.Var(&includes, "I", "Add an include directory")
	flag.Parse()
}

func variantArch(series, variant *tablegen.Record) *tablegen.Record {
	if variant != nil && variant.HasValue("arch") {
		if a := variant.GetValueAsDef("arch"); a != nil && a.GetValueAsString(constObjectFieldName) != "" {
			return a
		}
	}
	return series.GetValueAsDef(constSeriesFieldArchitecture)
}

func isRiscvArch(arch *tablegen.Record) bool {
	return arch != nil && arch.GetValueAsDef("family").GetValueAsString(constObjectFieldName) == "riscv"
}

func main() {
	// Path of input file to includes.
	currentFile, err := filepath.Abs(input)
	if err != nil {
		log.Fatalln(err)
	}

	includes = append(includes, filepath.Dir(currentFile))

	recordKeeper := tablegen.NewRecordKeeper()
	ok := tablegen.ParseTableGenFile(input, recordKeeper, includes)
	if !ok {
		log.Fatalf("failed to parse the input file\n")
	}

	// Get the series of which code will be generated for.
	// NOTE: Only a single series can be defined!.
	var series *tablegen.Record
	if allSeries := recordKeeper.GetDerivedRecords(constRecordSeries); len(allSeries) == 0 {
		log.Fatalf("no series defined\n")
	} else if len(allSeries) > 1 {
		log.Fatalf("multiple series defined\n")
	} else {
		series = allSeries[0]
	}

	peripheralTypes := series.GetValueAsListOfDefs(constSeriesFieldPeripheralTypes)
	variants := series.GetValueAsListOfDefs(constSeriesFieldVariants)
	arch := series.GetValueAsDef(constSeriesFieldArchitecture)

	peripheralInstances := map[string][]*tablegen.Record{}
	peripheralGroups := map[string][]*tablegen.Record{}

	requiredTags := arch.GetValueAsListOfStrings(constArchitectureTags)
	optionalTags := make([]string, 0, len(variants))
	archFamilies := map[string]*tablegen.Record{}
	for _, variant := range variants {
		variantName := variant.GetValueAsString(constObjectFieldName)
		variantName = strings.ToLower(sanitizeName(variantName, variantName))
		optionalTags = append(optionalTags, variantName)
		vArch := variantArch(series, variant)
		fam := vArch.GetValueAsDef("family").GetValueAsString(constObjectFieldName)
		if _, exists := archFamilies[fam]; !exists {
			archFamilies[fam] = vArch
		}
	}
	if len(archFamilies) > 1 {
		// Peripherals are shared across multiple CPU architectures (e.g. ARM + RISC-V on RP2350).
		requiredTags = nil
	}

	// Resolve groups.
	for _, def := range recordKeeper.GetDerivedRecords(constRecordPeripheralGroup) {
		members := def.GetValueAsListOfDefs(constPeripheralGroupFieldInstances)
		if len(members) == 0 {
			continue
		}

		peripheralType := members[0].GetValueAsDef(constPeripheralInstanceFieldType)
		typeRecordName := peripheralType.GetName()

		// Check that all members of the group are the same type.
		for _, member := range members {
			memberType := member.GetValueAsDef(constPeripheralInstanceFieldType)
			memberTypeRecordName := memberType.GetName()
			if memberTypeRecordName != typeRecordName {
				log.Fatalln("mismatch type in peripheral group")
			}
		}

		// Append the peripheral group instance to the slice under the peripheral type's record name.
		s := peripheralGroups[typeRecordName]
		s = append(s, def)
		peripheralGroups[typeRecordName] = s
	}

	for _, def := range recordKeeper.GetDerivedRecords(constRecordPeripheralInstance) {
		peripheralType := def.GetValueAsDef(constPeripheralInstanceFieldType)
		typeRecordName := peripheralType.GetName()

		// Append the peripheral instance to the slice under the peripheral type's record name.
		s := peripheralInstances[typeRecordName]
		s = append(s, def)
		peripheralInstances[typeRecordName] = s
	}

	// Determine which peripherals need to be generated.
	for _, def := range peripheralTypes {
		name := def.GetValueAsString(constObjectFieldName)
		name = strings.ToLower(sanitizeName(name, name))

		filename := filepath.Join(outputDir, "reg", name, "peripheral.go")

		// Create the directory where the peripheral API will be placed.
		err := os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			log.Fatalln(err)
		}

		// Create the source file that will be written.
		file, err := os.Create(filename)
		if err != nil {
			log.Fatalln(err)
		}

		instances := peripheralInstances[def.GetName()]
		groups := peripheralGroups[def.GetName()]
		n, err := generatePeripheralType(file, def, instances, groups, requiredTags, optionalTags)
		file.Close()
		if err != nil {
			log.Fatalln(err)
		}
		if n == 0 {
			_ = os.RemoveAll(filepath.Dir(filename))
		}
	}

	// Generate linker scripts.
	for _, def := range variants {
		name := def.GetValueAsString(constObjectFieldName)
		name = strings.ToLower(sanitizeName(name, name))

		filename := fmt.Sprintf("linker_%s.ld", name)
		filename = filepath.Join(outputDir, filename)

		// Create the directory where the peripheral API will be placed.
		err := os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			log.Fatalln(err)
		}

		// Create the linker file that will be written.
		file, err := os.Create(filename)
		if err != nil {
			log.Fatalln(err)
		}

		_, err = generateLinkerScript(file, def)
		if err != nil {
			log.Fatalln(err)
		}
	}

	// Generate interrupt vector.
	for _, variant := range variants {
		if len(variant.GetValueAsListOfDefs("interrupts")) == 0 {
			continue
		}

		name := variant.GetValueAsString(constObjectFieldName)
		name = strings.ToLower(sanitizeName(name, name))

		filename := fmt.Sprintf("isr_%s.S", name)
		filename = filepath.Join(outputDir, filename)

		// Create the directory where the peripheral API will be placed.
		err := os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			log.Fatalln(err)
		}

		// Create the assembly file that will be written.
		file, err := os.Create(filename)
		if err != nil {
			log.Fatalln(err)
		}

		if arch := variantArch(series, variant); isXtensaArch(arch) {
			_, err = generateXtensaInterruptTable(file, variant)
		} else if isRiscvArch(arch) {
			_, err = generateRiscvInterruptTable(file, variant)
		} else {
			_, err = generateArmInterruptVector(file, variant)
		}
		file.Close()
		if err != nil {
			log.Fatalln(err)
		}
	}

	// Generate interrupts_variant.go.
	for _, variant := range variants {
		if len(variant.GetValueAsListOfDefs("interrupts")) == 0 {
			continue
		}

		name := variant.GetValueAsString(constObjectFieldName)
		name = strings.ToLower(sanitizeName(name, name))

		filename := fmt.Sprintf("interrupts_%s.go", name)
		filename = filepath.Join(outputDir, filename)

		// Create the directory where the peripheral API will be placed.
		err := os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			log.Fatalln(err)
		}

		// Create the source file that will be written.
		file, err := os.Create(filename)
		if err != nil {
			log.Fatalln(err)
		}

		var n int
		if arch := variantArch(series, variant); isXtensaArch(arch) {
			n, err = generateXtensaInterruptsSource(file, series, variant)
		} else if isRiscvArch(arch) {
			n, err = generateRiscvInterruptsSource(file, series, variant)
		} else {
			n, err = generateArmInterruptsSource(file, series, variant)
		}
		file.Close()
		if err != nil {
			log.Fatalln(err)
		}

		if n == 0 {
			os.Remove(filename)
		}
	}

	// Generate init.go (or per-family init_<family>.go when variants span multiple architectures).
	if len(archFamilies) > 1 {
		_ = os.Remove(filepath.Join(outputDir, "init.go"))
		for fam, famArch := range archFamilies {
			filename := filepath.Join(outputDir, fmt.Sprintf("init_%s.go", fam))
			if err := os.MkdirAll(filepath.Dir(filename), os.ModePerm); err != nil {
				log.Fatalln(err)
			}
			file, err := os.Create(filename)
			if err != nil {
				log.Fatalln(err)
			}
			famReq := []string{fam}
			if fam == "arm" {
				// 32-bit RISC-V and Xtensa targets run go list with GOARCH=arm
				// and -tags=riscv or xtensa (see compiler/ssa/golist.go), so
				// ARM-only files also exclude both.
				famReq = append(famReq, "!riscv", "!xtensa")
			}
			n, err := generateSeriesInitForArch(file, series, famArch, famReq, optionalTags)
			file.Close()
			if err != nil {
				log.Fatalln(err)
			}
			if n == 0 {
				_ = os.Remove(filename)
			}
		}
	} else {
		filename := filepath.Join(outputDir, "init.go")

		// Create the directory where the peripheral API will be placed.
		err := os.MkdirAll(filepath.Dir(filename), os.ModePerm)
		if err != nil {
			log.Fatalln(err)
		}

		// Create the source file that will be written.
		file, err := os.Create(filename)
		if err != nil {
			log.Fatalln(err)
		}

		n, err := generateSeriesInit(file, series, nil, optionalTags)
		file.Close()
		if err != nil {
			log.Fatalln(err)
		}

		if n == 0 {
			os.Remove(filename)
		}
	}

}
