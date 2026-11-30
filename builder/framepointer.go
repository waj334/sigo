package builder

import "pkg.si-go.dev/go-mlir/mlir"

// ensureARMFramePointers sets "frame-pointer"="non-leaf" on ARM functions that
// still contain large outgoing call frames (>= 1024 bytes) or dynamic/non-entry
// allocas after LLVM optimization passes (such as function inlining) and CGo
// module linking, avoiding an upstream LLVM ARM/Thumb-2 assertion when
// !hasReservedCallFrame(MF) accesses the RegScavenger emergency spill slot.
func ensureARMFramePointers(module mlir.LLVMModuleRef, dataLayout mlir.LLVMTargetDataRef, arch string) {
	if goarch(arch) != "arm" || module.IsNil() || dataLayout.IsNil() {
		return
	}

	ctx := module.Context()
	nakedKind := mlir.EnumAttributeKindForName("naked")
	fpNonLeafAttr := ctx.CreateStringAttribute("frame-pointer", "non-leaf")

	for fn := module.FirstFunction(); !fn.IsNil(); fn = fn.NextFunction() {
		if fn.IsDeclaration() {
			continue
		}
		if nakedKind != 0 && !fn.EnumAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, nakedKind).IsNil() {
			continue
		}
		if !fn.StringAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, "frame-pointer").IsNil() {
			continue
		}

		needsFP := false
		entryBB := fn.FirstBasicBlock()
		for bb := entryBB; !bb.IsNil() && !needsFP; bb = bb.NextBasicBlock() {
			isEntry := bb == entryBB
			for inst := bb.FirstInstruction(); !inst.IsNil() && !needsFP; inst = inst.NextInstruction() {
				switch inst.InstructionOpcode() {
				case mlir.LLVMAlloca:
					arrSz := inst.Operand(0)
					if !isEntry || !arrSz.IsAConstantInt() {
						needsFP = true
					}
				case mlir.LLVMCall, mlir.LLVMInvoke:
					numArgs := inst.NumArgOperands()
					var callBytes uint64
					for i := 0; i < numArgs; i++ {
						argTy := inst.Operand(i).TypeOf()
						if argTy.Kind() == mlir.LLVMMetadataTypeKind {
							continue
						}
						callBytes = (callBytes + 7) &^ 7
						callBytes += dataLayout.ABISizeOfType(argTy)
					}
					if callBytes >= 1024 {
						needsFP = true
					}
				}
			}
		}

		if needsFP {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, fpNonLeafAttr)
		}
	}
}
