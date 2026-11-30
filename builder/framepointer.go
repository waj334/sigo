package builder

/*
#include <stdint.h>
#include <string.h>
#include <llvm-c/Core.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>

static void sigoEnsureARMFramePointers(void *modPtr, void *tmPtr) {
    LLVMModuleRef mod = (LLVMModuleRef)modPtr;
    LLVMTargetMachineRef tm = (LLVMTargetMachineRef)tmPtr;
    if (!mod || !tm) {
        return;
    }

    LLVMContextRef ctx = LLVMGetModuleContext(mod);
    LLVMTargetDataRef td = LLVMCreateTargetDataLayout(tm);
    unsigned nakedKind = LLVMGetEnumAttributeKindForName("naked", 5);
    LLVMAttributeRef fpNonLeafAttr =
        LLVMCreateStringAttribute(ctx, "frame-pointer", 13, "non-leaf", 8);

    for (LLVMValueRef fn = LLVMGetFirstFunction(mod); fn != NULL; fn = LLVMGetNextFunction(fn)) {
        if (LLVMIsDeclaration(fn)) {
            continue;
        }
        if (nakedKind != 0 &&
            LLVMGetEnumAttributeAtIndex(fn, LLVMAttributeFunctionIndex, nakedKind) != NULL) {
            continue;
        }
        if (LLVMGetStringAttributeAtIndex(fn, LLVMAttributeFunctionIndex, "frame-pointer", 13) != NULL) {
            continue;
        }

        int needsFP = 0;
        LLVMBasicBlockRef entryBB = LLVMGetFirstBasicBlock(fn);
        for (LLVMBasicBlockRef bb = entryBB; bb != NULL && !needsFP; bb = LLVMGetNextBasicBlock(bb)) {
            int isEntry = (bb == entryBB);
            for (LLVMValueRef inst = LLVMGetFirstInstruction(bb);
                 inst != NULL && !needsFP;
                 inst = LLVMGetNextInstruction(inst)) {
                LLVMOpcode opc = LLVMGetInstructionOpcode(inst);
                if (opc == LLVMAlloca) {
                    LLVMValueRef arrSz = LLVMGetOperand(inst, 0);
                    if (!isEntry || !LLVMIsAConstantInt(arrSz)) {
                        needsFP = 1;
                    }
                } else if (opc == LLVMCall || opc == LLVMInvoke) {
                    unsigned numArgs = LLVMGetNumArgOperands(inst);
                    uint64_t callBytes = 0;
                    for (unsigned i = 0; i < numArgs; i++) {
                        LLVMValueRef arg = LLVMGetOperand(inst, i);
                        LLVMTypeRef argTy = LLVMTypeOf(arg);
                        if (LLVMGetTypeKind(argTy) == LLVMMetadataTypeKind) {
                            continue;
                        }
                        callBytes = (callBytes + 7ULL) & ~7ULL;
                        callBytes += (uint64_t)LLVMABISizeOfType(td, argTy);
                    }
                    if (callBytes >= 1024) {
                        needsFP = 1;
                    }
                }
            }
        }

        if (needsFP) {
            LLVMAddAttributeAtIndex(fn, LLVMAttributeFunctionIndex, fpNonLeafAttr);
        }
    }

    LLVMDisposeTargetData(td);
}
*/
import "C"

import "pkg.si-go.dev/go-mlir/mlir"

// ensureARMFramePointers sets "frame-pointer"="non-leaf" on ARM functions that
// still contain large outgoing call frames (>= 1024 bytes) or dynamic/non-entry
// allocas after LLVM optimization passes (such as function inlining) and CGo
// module linking, avoiding an upstream LLVM ARM/Thumb-2 assertion when
// !hasReservedCallFrame(MF) accesses the RegScavenger emergency spill slot.
func ensureARMFramePointers(module mlir.LLVMModuleRef, machine mlir.LLVMTargetMachineRef, arch string) {
	if arch != "arm" {
		return
	}
	C.sigoEnsureARMFramePointers(module.Ptr(), machine.Ptr())
}
