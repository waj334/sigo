package pipeline

import (
	"fmt"
	"os"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// RunGoIR runs the full SiGo GoIR optimization and LLVM dialect lowering
// pipeline on module. A freestanding module carries the go.freestanding
// attribute (see SetFreestanding); its pipeline also runs the freestanding
// passes and skips the GC write barriers.
func RunGoIR(module mlir.Module, debug bool) mlir.LogicalResult {
	freestanding := IsFreestanding(module)
	emitDebugInfo := HasDebugInfo(module)
	verify := debug || os.Getenv("SIGO_VERIFY_IR") != "" || ShouldVerifyIR(module)

	moduleOpName := module.Operation().Name().String()
	pm := mlir.NewPassManagerOnOperation(module.Context(), moduleOpName).
		EnableVerifier(verify)
	defer pm.Destroy()

	if os.Getenv("SIGO_TIME_PASSES") != "" {
		pm.EnableTiming()
	}

	if debug {
		module.Context().EnableMultithreading(false)
		flags := mlir.NewOpPrintingFlags().
			WithEnableDebugInfo(true, true).
			WithPrintNameLocAsPrefix()
		defer flags.Destroy()

		pm.EnableIRPrinting(mlir.IRPrinterConfig{
			PrintBeforeAll: true,
			PrintAfterAll:  true,
			Flags:          flags,
		}).
			EnableStatistics(mlir.PassDisplayModePipeline).
			EnableTiming()
	}

	// Erase package initialization and turn panics into traps before any
	// pass can make the runtime reachable from them.
	if freestanding {
		pm.AddOwnedPass(goir.NewFreestandingPreparePass())
	}

	// GoIR passes nested under the module run in parallel, one go.func or
	// go.global each, and must not look at the module's other operations.
	// What they need of those they read from the analysis IndexSymbolsPass
	// computes, which is added right before each nest that needs it: any
	// module pass in between invalidates it.
	pm.AddOwnedPass(goir.NewIndexSymbolsPass())
	pm.NestedUnder("go.func").
		AddOwnedPass(goir.NewValueNormalizationFuncPass()).
		AddOwnedPass(goir.NewEliminateRedundantNilChecksPass())

	// Run ownership & borrow checking and deterministic auto-drop BEFORE
	// ReachabilityDCEPass and GoInlinePass so diagnostics point at
	// user-authored function boundaries and exact source locations.
	pm.AddOwnedPass(goir.NewBorrowCheckPass()).
		AddOwnedPass(goir.NewAutoDropPass())

	// Deduplicate declarations/weak symbols and prune unreachable functions
	// and unused pure globals early so debug-info attachment, inlining,
	// devirtualization, EvalInitPass, and LLVM lowering only process live code.
	pm.AddOwnedPass(goir.NewPreprocessingPass()).
		AddOwnedPass(goir.NewReachabilityDCEPass())

	// Attach per-function debug info (DISubprogramAttr, per-op DIScopeAttr,
	// DILocalVariableAttr on allocas and local constants) AFTER early DCE and
	// BEFORE GoInlinePass so only surviving functions pay DWARF metadata costs
	// while every inlined operation carries its original callee subprogram/scope
	// wrapped in CallSiteLoc (producing valid DWARF DW_TAG_inlined_subroutine).
	if emitDebugInfo {
		pm.AddOwnedPass(goir.NewIndexSymbolsPass())
		dbgFuncPM := pm.NestedUnder("go.func").
			AddOwnedPass(goir.NewAttachDebugInfoToFuncPass())
		dbgFuncPM.NestedUnder("go.alloca").
			AddOwnedPass(goir.NewAttachDebugInfoToAllocaPass())
		dbgFuncPM.NestedUnder("go.constant_decl").
			AddOwnedPass(goir.NewAttachDebugInfoToLocalConstantPass())
	}

	pm.AddOwnedPass(goir.NewGoInlinePass())
	pm.NestedUnder("go.func").
		AddOwnedPass(mlir.NewTransformsCanonicalizer())

	pm.AddOwnedPass(goir.NewDevirtualizePass()).
		AddOwnedPass(goir.NewGoInlinePass())
	pm.NestedUnder("go.func").
		AddOwnedPass(mlir.NewTransformsCanonicalizer()).
		AddOwnedPass(goir.NewEliminateRedundantNilChecksPass())

	pm.AddOwnedPass(goir.NewCallPass())
	if emitDebugInfo {
		pm.AddOwnedPass(goir.NewAttachDebugInfoToConstantPass())
	}
	pm.AddOwnedPass(goir.NewGlobalConstantsPass())

	// Canonicalize functions and globals in parallel following NewGlobalConstantsPass
	// so constant expressions are folded before global immutability analysis.
	pm.AddOwnedPass(goir.NewIndexSymbolsPass())
	pm.NestedUnder("go.func").
		AddOwnedPass(mlir.NewTransformsCanonicalizer())

	pm.NestedUnder("go.global").
		AddOwnedPass(mlir.NewTransformsCanonicalizer()).
		AddOwnedPass(goir.NewValueNormalizationGlobalPass())

	if !freestanding {
		pm.AddOwnedPass(goir.NewEvalInitPass())
	}

	pm.AddOwnedPass(goir.NewImmutableGlobalsPass()).
		AddOwnedPass(goir.NewGlobalInitializerPass())

	if emitDebugInfo {
		pm.NestedUnder("go.global").
			AddOwnedPass(goir.NewAttachDebugInfoToGlobalPass())
	}

	// Handle heap and stack allocations after lowering globals, then canonicalize
	// each go.func in parallel before lowering to Core. Escape analysis runs on
	// the whole module: it steps into callees, which a pass running on another
	// go.func in parallel would be changing under it.
	pm.AddOwnedPass(goir.NewHeapEscapePass()).
		AddOwnedPass(goir.NewStrictSafetyPass()).
		AddOwnedPass(goir.NewIndexSymbolsPass())
	goFuncPM := pm.NestedUnder("go.func").
		AddOwnedPass(goir.NewFuncPass())
	if !freestanding && !IsNoGC(module) {
		// A freestanding or --gc=none build has no GC to tell about pointer stores.
		goFuncPM.AddOwnedPass(goir.NewInsertGCWriteBarrierPass())
	}
	goFuncPM.AddOwnedPass(mlir.NewTransformsCanonicalizer())

	// Lower GoIR dialect to builtin dialects.
	pm.AddOwnedPass(goir.NewLowerToCorePass())

	// Canonicalize lowered func.func and go.global bodies in parallel, then lower to LLVMIR.
	pm.NestedUnder("func.func").
		AddOwnedPass(mlir.NewTransformsCanonicalizer())
	pm.NestedUnder("go.global").
		AddOwnedPass(mlir.NewTransformsCanonicalizer())
	pm.AddOwnedPass(goir.NewLowerToLLVMPass())

	// Attach debug info to CIR-derived llvm.func ops (when -g is enabled),
	// legalize for export, and canonicalize llvm.func and llvm.mlir.global
	// bodies in parallel before dead-symbol elimination.
	llvmFuncPM := pm.NestedUnder("llvm.func")
	if emitDebugInfo {
		llvmFuncPM.AddOwnedPass(goir.NewAttachDebugInfoToLLVMFuncPass())
	}
	llvmFuncPM.
		AddOwnedPass(mlir.NewLLVMLegalizeForExportPass()).
		AddOwnedPass(mlir.NewTransformsCanonicalizer())
	pm.NestedUnder("llvm.mlir.global").
		AddOwnedPass(mlir.NewTransformsCanonicalizer())
	pm.AddOwnedPass(mlir.NewTransformsSymbolDCE())

	// Whatever survived DCE is reachable from the package's exports.
	if freestanding {
		pm.AddOwnedPass(goir.NewFreestandingCheckPass())
	}

	if debug {
		fmt.Printf("Pipeline:\n%s\n", pm.AsOpPassManager().String())
	}

	return pm.Run(module.Operation())
}

// RunOwnershipAnalysis runs only the front half of the GoIR pipeline needed
// for IDE ownership/lifetime/receiver metadata queries and fast borrow
// checking (stopping before GoInlinePass, HeapEscapePass, and LLVM lowering).
func RunOwnershipAnalysis(module mlir.Module) mlir.LogicalResult {
	verify := os.Getenv("SIGO_VERIFY_IR") != "" || ShouldVerifyIR(module)
	moduleOpName := module.Operation().Name().String()
	pm := mlir.NewPassManagerOnOperation(module.Context(), moduleOpName).
		EnableVerifier(verify)
	defer pm.Destroy()

	pm.AddOwnedPass(goir.NewIndexSymbolsPass())
	pm.NestedUnder("go.func").
		AddOwnedPass(goir.NewValueNormalizationFuncPass()).
		AddOwnedPass(goir.NewEliminateRedundantNilChecksPass())

	pm.AddOwnedPass(goir.NewBorrowCheckPass())
	return pm.Run(module.Operation())
}

// freestandingAttr names the module attribute that selects freestanding mode.
// Its value lists the symbols that stay public. Keep it in step with
// kFreestandingAttr in goir/include/Go/Transforms/Util.h.
const freestandingAttr = "go.freestanding"

// SetFreestanding selects freestanding mode for module. Only the symbols named
// by roots stay public; everything unreachable from them is dropped.
func SetFreestanding(module mlir.Module, roots []string) {
	ctx := module.Context()
	attrs := make([]mlir.StringAttr, len(roots))
	for i, root := range roots {
		attrs[i] = mlir.NewStringAttr(ctx, root)
	}
	module.Operation().SetDiscardableAttributeByName(freestandingAttr, mlir.NewArrayAttr(ctx, attrs).AsAttribute())
}

// nilGuardAttr names the module attribute that holds the size of the region
// at address 0 whose accesses fault, in a build whose nil checks rely on it.
const nilGuardAttr = "go.nilguard"

// SetNilGuard records that accesses to the first size bytes of the address
// space fault (the nilguard build tag), so nil checks before an access that
// lies wholly within them may be left to the hardware.
func SetNilGuard(module mlir.Module, size int64) {
	ctx := module.Context()
	attr := mlir.NewIntegerAttr(mlir.NewIntegerType(ctx, 64), size)
	module.Operation().SetDiscardableAttributeByName(nilGuardAttr, attr.AsAttribute())
}

// IsFreestanding reports whether module was built in freestanding mode.
func IsFreestanding(module mlir.Module) bool {
	return !module.Operation().DiscardableAttributeByName(freestandingAttr).IsNull()
}

// noGCAttr names the module attribute that disables GC write barriers for
// --gc=none / -tags nogc builds.
const noGCAttr = "go.no_gc"

// SetNoGC disables GC write barriers on module (paired with the nogc runtime
// build tag).
func SetNoGC(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(noGCAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// IsNoGC reports whether module was built with --gc=none / -tags nogc.
func IsNoGC(module mlir.Module) bool {
	return !module.Operation().DiscardableAttributeByName(noGCAttr).IsNull()
}

// smpAttr names the module attribute marking an SMP multi-core build (paired
// with the smp runtime build tag). Used by GoIR lowering to choose atomic
// acquire vs volatile loads for inline GC write-barrier checks.
const smpAttr = "go.smp"

// SetSMP marks module as targeting a multi-core SMP runtime.
func SetSMP(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(smpAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// wholeProgramAttr names the module attribute enabling whole-program symbol
// internalization in LowerToLLVMPass for full firmware/test binaries.
const wholeProgramAttr = "go.whole_program"

// SetWholeProgram enables whole-program internalization of non-exported Go
// functions and globals in module.
func SetWholeProgram(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(wholeProgramAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// optLevelAttr names the module attribute holding the optimization level
// ("0", "1", "2", "3", "s", "z") consumed by GoIR optimization passes such as
// GoInlinePass.
const optLevelAttr = "go.opt_level"

// SetOptimizationLevel records the requested optimization level on module so
// GoIR optimization passes (e.g. GoInlinePass) can adapt their heuristics.
func SetOptimizationLevel(module mlir.Module, level string) {
	ctx := module.Context()
	attr := mlir.NewStringAttr(ctx, level)
	module.Operation().SetDiscardableAttributeByName(optLevelAttr, attr.AsAttribute())
}

// safetyAttr names the module attribute selecting borrow-checker safety mode:
// "off" (default, checks only //sigo:safe functions), "check", or "strict".
// Keep in step with kSafetyAttr in goir/include/Go/Transforms/Util.h.
const safetyAttr = "go.safety"

// SetSafetyMode configures borrow checking and strict safety enforcement on
// module ("off", "check", or "strict").
func SetSafetyMode(module mlir.Module, mode string) {
	ctx := module.Context()
	attr := mlir.NewStringAttr(ctx, mode)
	module.Operation().SetDiscardableAttributeByName(safetyAttr, attr.AsAttribute())
}

// SafetyMode returns the configured safety mode on module (or "off" if unset).
func SafetyMode(module mlir.Module) string {
	attr := module.Operation().DiscardableAttributeByName(safetyAttr)
	if attr.IsNull() {
		return "off"
	}
	s := attr.String()
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		return s[1 : len(s)-1]
	}
	return s
}

// verifyIRAttr enables MLIR per-pass IR verification inside RunGoIR and
// RunOwnershipAnalysis.
const verifyIRAttr = "go.verify_ir"

// SetVerifyIR enables per-pass MLIR IR verification on module.
func SetVerifyIR(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(verifyIRAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// ShouldVerifyIR reports whether per-pass MLIR verification was requested on module.
func ShouldVerifyIR(module mlir.Module) bool {
	return !module.Operation().DiscardableAttributeByName(verifyIRAttr).IsNull()
}

// noDebugInfoAttr disables DWARF debug-info attachment passes in RunGoIR when
// -g was not requested (lightweight FileLineColLoc diagnostics are retained).
const noDebugInfoAttr = "go.no_debug_info"

// SetNoDebugInfo marks module to skip DWARF debug-info attachment passes.
func SetNoDebugInfo(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(noDebugInfoAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// HasDebugInfo reports whether DWARF debug-info attachment passes should run.
// Defaults to true when go.no_debug_info is unset so standalone tests keep full
// DWARF coverage without extra boilerplate.
func HasDebugInfo(module mlir.Module) bool {
	return module.Operation().DiscardableAttributeByName(noDebugInfoAttr).IsNull()
}

// partitionedAttr marks a module destined for partitioned LLVM .o caching
// (-O0 or explicit --incremental dev builds), preventing whole-program
// internalization from hiding cross-partition symbols before splitting.
const partitionedAttr = "go.partitioned"

// SetPartitioned marks module for partitioned LLVM object compilation.
func SetPartitioned(module mlir.Module) {
	ctx := module.Context()
	module.Operation().SetDiscardableAttributeByName(partitionedAttr, mlir.NewUnitAttr(ctx).AsAttribute())
}

// IsPartitioned reports whether module is configured for partitioned LLVM
// object compilation.
func IsPartitioned(module mlir.Module) bool {
	return !module.Operation().DiscardableAttributeByName(partitionedAttr).IsNull()
}
