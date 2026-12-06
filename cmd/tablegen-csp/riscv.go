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

// RISC-V has no hardware vector table of handler addresses: every trap
// enters the rv32 runtime's trap handler, and the platform maps an external
// interrupt to a line (a PLIC source on QEMU virt, an interrupt-matrix
// source on ESP32). The line indexes __irq_table, which holds one handler
// per line, weak and defaulting to DefaultInterruptHandler; the platform
// calls rv32_dispatch_interrupt(line) to run it.

func generateRiscvInterruptTable(out io.Writer, variant *tablegen.Record) (int, error) {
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

	return fmt.Fprintf(out, `//go:build riscv

.section .text.DefaultInterruptHandler, "ax", @progbits
.global  DefaultInterruptHandler
.type    DefaultInterruptHandler, @function
DefaultInterruptHandler:
    ret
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

// rv32_dispatch_interrupt(line uint32) calls __irq_table[line], ignoring
// lines past the table.
.section .text.rv32_dispatch_interrupt, "ax", @progbits
.global  rv32_dispatch_interrupt
.type    rv32_dispatch_interrupt, @function
rv32_dispatch_interrupt:
    li   t0, %d
    bgeu a0, t0, 1f
    la   t1, __irq_table
    slli a0, a0, 2
    add  t1, t1, a0
    lw   t1, 0(t1)
    jr   t1
1:  ret
.size rv32_dispatch_interrupt, .-rv32_dispatch_interrupt

%s`, table.String(), next, next, weak.String())
}

func riscvHandlerName(interrupt *tablegen.Record) string {
	name := interrupt.GetValueAsString(constObjectFieldName)
	return formatGoIdentifier(formatCamelCase(strings.Split(name, "_")...), true) + "Handler"
}

func generateRiscvInterruptsSource(out io.Writer, series *tablegen.Record, variant *tablegen.Record) (int, error) {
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
	fmt.Fprintf(&builder, "//go:build riscv && %s && %s\n\n", packageName, variantName)
	fmt.Fprintf(&builder, "package %s\n\n", packageName)
	builder.WriteString("import \"pkg.si-go.dev/chip/riscv/rv32\"\n\n")
	builder.WriteString("const (\n")
	for _, interrupt := range interrupts {
		name := interrupt.GetValueAsString(constObjectFieldName)
		constName := "Irq" + formatGoIdentifier(formatCamelCase(strings.Split(name, "_")...), true)
		if description := sanitizeDescription(interrupt.GetValueAsString(constObjectFieldDescription)); description != "" {
			fmt.Fprintf(&builder, "// %s %s\n", constName, description)
		}
		fmt.Fprintf(&builder, "%s rv32.Interrupt = %d\n\n", constName, interrupt.GetValueAsInt(constInterruptFieldLine))
	}
	builder.WriteString(")\n")

	src, err := format.Source([]byte(builder.String()))
	if err != nil {
		return 0, err
	}
	return out.Write(src)
}
