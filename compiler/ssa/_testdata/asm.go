// RUN: FileCheck %s

package main

import (
	"asm"
	"asm/register"
)

// CHECK-LABEL: go.func @main.asmOps(%arg[[#]]: !go.ui32, %arg[[#]]: f32) -> !go.ui32
// CHECK: inline_asm {asm_string = "nop", registerClobbers = []}, []  : () -> ()
// CHECK{LITERAL}: inline_asm {asm_string = "rev {{out}}, {{v}}", registerClobbers = []}, [#go.asm_constraint<"l" out alias "out" index 0 reserve>, #go.asm_constraint<"l" in alias "v" index 1>]
// CHECK{LITERAL}: inline_asm {asm_string = "subs {{acc}}, #1", registerClobbers = ["cc"]}, [#go.asm_constraint<"r" in out alias "acc" index 0>]
// CHECK{LITERAL}: inline_asm {asm_string = "vsqrt.f32 {{fout}}, {{fin}}", registerClobbers = []}, [#go.asm_constraint<"t" out alias "fout" index 0>, #go.asm_constraint<"t" in alias "fin" index 1>]
func asmOps(v uint32, fin float32) uint32 {
	asm.Inline("nop")

	var out uint32
	asm.Inline("rev {{out}}, {{v}}",
		asm.Out(register.L, &out, asm.Reserve),
		asm.In(register.L, v))

	acc := out
	asm.Inline("subs {{acc}}, #1",
		asm.InOut(register.R, &acc),
		asm.Clobber(asm.Register("cc")))

	var fout float32
	asm.Inline("vsqrt.f32 {{fout}}, {{fin}}",
		asm.Out(register.T, &fout),
		asm.In(register.T, fin))

	return acc + uint32(fout)
}
