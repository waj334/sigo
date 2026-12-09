package main

import (
	"cmp"
	"fmt"
	"go/format"
	"io"
	"slices"
	"strings"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// Xtensa cores have no hardware table of handler addresses either: level-1
// interrupts enter the lx runtime's user exception handler, and the
// platform maps the pending core interrupt to a line (an interrupt-matrix
// source on ESP32 chips). As on RISC-V, the line indexes __irq_table, which
// holds one weak handler per line defaulting to DefaultInterruptHandler; the
// platform calls lx_dispatch_interrupt(line) to run it.

func isXtensaArch(arch *tablegen.Record) bool {
	return arch != nil && arch.GetValueAsDef("family").GetValueAsString(constObjectFieldName) == "xtensa"
}

func generateXtensaInterruptTable(out io.Writer, variant *tablegen.Record) (int, error) {
	interrupts := variant.GetValueAsListOfDefs(constVariantFieldInterrupts)
	if len(interrupts) == 0 {
		return 0, nil
	}
	slices.SortFunc(interrupts, func(a, b *tablegen.Record) int {
		return cmp.Compare(a.GetValueAsInt(constInterruptFieldLine), b.GetValueAsInt(constInterruptFieldLine))
	})

	var table, weak strings.Builder
	maxHandlerLength := 0
	for _, interrupt := range interrupts {
		maxHandlerLength = max(maxHandlerLength, len(riscvHandlerName(interrupt)))
	}

	next := int64(0)
	for _, interrupt := range interrupts {
		name := riscvHandlerName(interrupt)
		line := interrupt.GetValueAsInt(constInterruptFieldLine)
		if line < next {
			return 0, fmt.Errorf("interrupt %s: line %d is negative or repeated", name, line)
		}
		for ; next < line; next++ {
			table.WriteString("    .word DefaultInterruptHandler\n")
		}
		fmt.Fprintf(&table, "    .word %s\n", name)
		next = line + 1

		if description := interrupt.GetValueAsString(constObjectFieldDescription); description != "" {
			fmt.Fprintf(&weak, "    IRQ %-*s // %s\n", maxHandlerLength, name, description)
		} else {
			fmt.Fprintf(&weak, "    IRQ %s\n", name)
		}
	}

	return fmt.Fprintf(out, `//go:build xtensa

// Handlers are ordinary windowed-ABI functions.
.section .text.DefaultInterruptHandler, "ax", @progbits
.global  DefaultInterruptHandler
.type    DefaultInterruptHandler, @function
.balign  4
DefaultInterruptHandler:
    entry a1, 32
    retw
.size DefaultInterruptHandler, .-DefaultInterruptHandler

.macro IRQ handler
    .weak  \handler
    .set   \handler, DefaultInterruptHandler
.endm

.section .rodata.__irq_table, "a", @progbits
.balign  4
.global  __irq_table
__irq_table:
%s
.global  __irq_table_size
.set     __irq_table_size, %d

// lx_dispatch_interrupt(line uint32) calls __irq_table[line], ignoring
// lines past the table.
.section .text.lx_dispatch_interrupt, "ax", @progbits
.literal_position
.literal .Lirq_table, __irq_table
.global  lx_dispatch_interrupt
.type    lx_dispatch_interrupt, @function
.balign  4
lx_dispatch_interrupt:
    entry  a1, 32
    movi   a3, %d
    bgeu   a2, a3, 1f
    l32r   a3, .Lirq_table
    addx4  a3, a2, a3
    l32i   a8, a3, 0
    callx8 a8
1:  retw
.size lx_dispatch_interrupt, .-lx_dispatch_interrupt

%s`, table.String(), next, next, weak.String())
}

func generateXtensaInterruptsSource(out io.Writer, series *tablegen.Record, variant *tablegen.Record) (int, error) {
	seriesName := series.GetValueAsString(constObjectFieldName)
	packageName := strings.ToLower(formatGoIdentifier(strings.ToLower(seriesName), true))
	rawVariantName := variant.GetValueAsString(constObjectFieldName)
	variantName := strings.ToLower(sanitizeName(rawVariantName, rawVariantName))

	interrupts := variant.GetValueAsListOfDefs(constVariantFieldInterrupts)
	if len(interrupts) == 0 {
		return 0, nil
	}
	slices.SortFunc(interrupts, func(a, b *tablegen.Record) int {
		return cmp.Compare(a.GetValueAsInt(constInterruptFieldLine), b.GetValueAsInt(constInterruptFieldLine))
	})

	var builder strings.Builder
	fmt.Fprintf(&builder, "//go:build xtensa && %s && %s\n\n", packageName, variantName)
	fmt.Fprintf(&builder, "package %s\n\n", packageName)
	builder.WriteString("import \"pkg.si-go.dev/chip/xtensa/lx\"\n\n")
	builder.WriteString("const (\n")
	for _, interrupt := range interrupts {
		name := interrupt.GetValueAsString(constObjectFieldName)
		constName := "Irq" + formatGoIdentifier(formatCamelCase(strings.Split(name, "_")...), true)
		if description := sanitizeDescription(interrupt.GetValueAsString(constObjectFieldDescription)); description != "" {
			fmt.Fprintf(&builder, "// %s %s\n", constName, description)
		}
		fmt.Fprintf(&builder, "%s lx.Interrupt = %d\n\n", constName, interrupt.GetValueAsInt(constInterruptFieldLine))
	}
	builder.WriteString(")\n")

	src, err := format.Source([]byte(builder.String()))
	if err != nil {
		return 0, err
	}
	return out.Write(src)
}
