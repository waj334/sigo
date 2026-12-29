#ifndef _MLIR_DIALECT_GO_TRANSFORMS_PASSES
#define _MLIR_DIALECT_GO_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def AttachDebugInfoToAllocaPass : Pass<"attach-debug-info-to-alloca-pass", "::mlir::go::AllocaOp"> {
    let summary = "Generates debug information describing local variables.";
    let description = [{
        Generates debug information describing local variables.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def AttachDebugInfoToConstantPass : Pass<"attach-debug-info-to-constant-pass", "::mlir::ModuleOp"> {
    let summary = "Generates debug information describing package-level constants.";
    let description = [{
        Generates debug information describing package-level constant declarations.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def AttachDebugInfoToLocalConstantPass : Pass<"attach-debug-info-to-local-constant-pass", "::mlir::go::ConstantDeclOp"> {
    let summary = "Generates debug information describing function-local constants.";
    let description = [{
        Generates debug information describing function-local constant declarations.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def AttachDebugInfoToFuncPass : Pass<"attach-debug-info-to-func-pass", "::mlir::go::FuncOp"> {
    let summary = "Generates debug information describing functions.";
    let description = [{
        Generates debug information describing functions.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def AttachDebugInfoToGlobalPass : Pass<"attach-debug-info-to-global-pass", "::mlir::go::GlobalOp"> {
    let summary = "Generates debug information describing globals.";
    let description = [{
        Generates debug information describing globals.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def AttachDebugInfoToLLVMFuncPass : Pass<"attach-debug-info-to-llvm-func-pass", "::mlir::LLVM::LLVMFuncOp"> {
    let summary = "Attaches debug information to LLVM functions that lack it.";
    let description = [{
        Walks llvm.func operations that have a FileLineColLoc but no
        DISubprogramAttr. Creates DICompileUnit, DIFile, and DISubprogram
        attributes and fuses them onto the function location. Intended
        for CIR-derived functions that bypass GoIR debug info passes.
    }];
    let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def IndexSymbolsPass : Pass<"go-index-symbols", "::mlir::ModuleOp"> {
    let summary = "Indexes the module's functions and global constants for nested passes.";
    let description = [{
        Computes the ModuleSymbols analysis of the module: the signature of
        every go.func and a copy of every go.constant_global. Passes nested
        under the module run in parallel and must not look at the module's
        other operations, which may be changing; they read this analysis
        instead. Run it immediately before them: it changes nothing, but
        any module pass in between invalidates the analysis.
    }];
}

def CallPass : Pass<"call-pass", "::mlir::ModuleOp"> {
    let summary = "Generates call wrapper functions for special calls.";
    let description = [{
        Generates call wrapper functions for special calls.
    }];
}

def DevirtualizePass : Pass<"go-devirtualize", "::mlir::ModuleOp"> {
    let summary = "Devirtualizes interface calls, go, defer, and type assertions using local propagation and whole-program RTA.";
    let description = [{
        Rewrites go.call_interface, go.call_go (interface), go.call_defer
        (interface), and go.type.assert operations using intraprocedural
        concrete-type propagation and closed-world Rapid Type Analysis (RTA)
        over all instantiated concrete interface types in the module.
    }];
    let options = [
        Option<"optLevel", "opt-level", "std::string", "\"\"",
               "Override optimization level (0, 1, 2, 3, s, z); defaults to module go.opt_level attr">,
        Option<"maxPolymorphicTargets", "max-polymorphic-targets", "unsigned", "3",
               "Maximum concrete targets for inline polymorphic type-tag dispatch">,
        Option<"enableRTA", "enable-rta", "bool", "true",
               "Enable whole-program Rapid Type Analysis devirtualization">
    ];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def FreestandingPreparePass : Pass<"go-freestanding-prepare-pass", "::mlir::ModuleOp"> {
    let summary = "Prepares a module for a freestanding build.";
    let description = [{
        Runs only in a module with the go.freestanding attribute. Erases package
        initializers, marks the globals their $varinit functions set with
        go.needsInit, and replaces go.panic and calls to the runtime's
        check-failure helpers with llvm.intr.trap.
    }];
    let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def FreestandingCheckPass : Pass<"go-freestanding-check-pass", "::mlir::ModuleOp"> {
    let summary = "Rejects runtime services that survived a freestanding build.";
    let description = [{
        Runs after the closing SymbolDCE in a module with the go.freestanding
        attribute. Reports an error for any reachable call to the allocator,
        external function other than memcpy, memmove and memset, type
        descriptor, or global marked go.needsInit, at the first caller outside
        package runtime.
    }];
}

def FuncPass : Pass<"func-pass", "::mlir::go::FuncOp"> {
    let summary = "Function transforms.";
    let description = [{
        Inserts initializers for defer and trampolines for recover.
    }];
}

def GlobalConstantsPass : Pass<"global-constants-pass", "::mlir::ModuleOp"> {
    let summary = "Generates global constants for certain occurences of values.";
    let description = [{
        Creates global constants for repeated string value occurences. Deduplicates global constant
        values in the program.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def EvalInitPass : Pass<"go-eval-init-pass", "::mlir::ModuleOp"> {
    let summary = "Evaluates pure package init() functions at compile time into static global initializers.";
    let description = [{
        Runs before ImmutableGlobalsPass and GlobalInitializerPass at -O1+.
        Interprets pure package initializers (loops building lookup tables,
        CRC/crypto tables, DSP windows, etc.) transactionally within a fixed
        operation budget and materializes resulting pure-value globals into
        static go.global initializers so ImmutableGlobalsPass promotes
        unmodified tables to Flash .rodata with zero boot-time overhead.
    }];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def ImmutableGlobalsPass : Pass<"go-immutable-globals-pass", "::mlir::ModuleOp"> {
    let summary = "Detects package-level globals that are never written to.";
    let description = [{
        Analyzes all uses of go.addressOf for each global. Globals that are never
        the target of a go.store (directly or through GEP chains), and whose
        address does not escape to unknown operations, are marked with a
        go.immutable attribute. Downstream lowering uses this to emit them as
        LLVM constant globals (placed in flash/rodata).
    }];
}

def GlobalInitializerPass : Pass<"global-initializer-pass", "::mlir::ModuleOp"> {
    let summary = "Global Initializer Pass - Lowers package initializers to constant globals";
    let description = [{
        Global Initializer Pass - Lowers package initializers to constant globals
    }];
}

def GoInlinePass : Pass<"go-inline", "::mlir::ModuleOp"> {
    let summary = "Inlines direct GoIR function calls before escape analysis and lowering.";
    let description = [{
        Bottom-up SCC call-graph inliner operating on GoIR `go.func` / `go.call`
        operations before escape analysis and lowering. Honors `//go:inline` and
        `//go:noinline`, uses an embedded-aware and devirtualization-aware cost
        model, promotes cloned single-store parameter-spill allocas while
        preserving DWARF `CallSiteLoc` / `inlinedAt` debug info, and keeps stack
        frame growth bounded for MCU goroutine stacks.
    }];
    let options = [
        Option<"optLevel", "opt-level", "std::string", "\"\"",
               "Override optimization level (0, 1, 2, 3, s, z); defaults to module go.opt_level attr">,
        Option<"maxAllocaBytes", "max-alloca-bytes", "uint64_t", "128",
               "Maximum callee non-parameter static stack bytes allowed for heuristic inlining">,
        Option<"maxInlineDepth", "max-inline-depth", "unsigned", "6",
               "Maximum transitive inline depth">,
        Option<"maxCallerOps", "max-caller-ops", "unsigned", "900",
               "Maximum op count of caller after inlining for heuristic inlines">,
        Option<"maxInlinesPerFunc", "max-inlines-per-func", "unsigned", "32",
               "Maximum heuristic inline expansions per caller function">
    ];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def HeapEscapePass : Pass<"go-heap-escape-pass", "::mlir::ModuleOp"> {
    let summary = "Analyzes stack allocations that escape the stack.";
    let description = [{
        Analyzes stack allocations that escape the stack. It runs on the
        module rather than on each go.func: the analysis steps into callees,
        which must not change under it.
    }];
}

def EliminateRedundantNilChecksPass : Pass<"go-eliminate-redundant-nil-checks-pass", "::mlir::go::FuncOp"> {
    let summary = "Eliminates provably redundant nil pointer checks.";
    let description = [{
        Eliminates nil pointer checks that are provably unnecessary:
        - Checks on freshly allocated pointers (go.alloca)
        - Checks on addresses of globals (go.addressOf)
        - Redundant checks on the same value within a basic block
    }];
}

def InsertGCWriteBarrierPass : Pass<"go-insert-gc-write-barrier-pass", "::mlir::go::FuncOp"> {
    let summary = "Analyzes stores to heap allocations owned by the GC.";
    let description = [{
        Analyzes stores to heap allocations owned by the GC.
    }];
}

def PreprocessingPass : Pass<"go-preprocessing-pass", "::mlir::ModuleOp"> {
    let summary = "Preprocesses the module.";
    let description = [{
        Preprocesses the module.
    }];
}

def ReachabilityDCEPass : Pass<"go-reachability-dce", "::mlir::ModuleOp"> {
    let summary = "Eliminates unreachable functions and unused side-effect-free globals early in the GoIR pipeline.";
    let description = [{
        Performs whole-program reachability analysis from entry roots, package
        initializers, runtime symbols, and interface-dispatched methods on
        boxed concrete types before inlining and LLVM lowering.
    }];
    let dependentDialects = ["mlir::go::GoDialect", "mlir::LLVM::LLVMDialect"];
}

def ValueNormalizationFuncPass : Pass<"go-value-normalization-func-pass", "::mlir::go::FuncOp"> {
    let summary = "Normalizes values at the function level.";
    let description = [{
        Normalizes values at the function level.
    }];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def ValueNormalizationGlobalPass : Pass<"go-value-normalization-global-pass", "::mlir::go::GlobalOp"> {
    let summary = "Normalizes values at the global level.";
    let description = [{
        Normalizes values at the global level.
    }];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def BorrowCheckPass : Pass<"go-borrow-check", "::mlir::ModuleOp"> {
    let summary = "Verifies ownership moves, non-lexical borrow lifetimes, and region validity.";
    let description = [{
        Runs before GoInlinePass and HeapEscapePass. Infers concrete function
        lifetime maps bottom-up, computes non-lexical borrow liveness (NLL),
        tracks affine move/drop states across control flow and loops, and
        enforces shared/mutable/region loan conflict rules, read-only borrow
        and //sigo:ro receiver immutability, local-borrow escape prevention,
        and goroutine/closure capture borrow safety.
    }];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def AutoDropPass : Pass<"go-auto-drop", "::mlir::ModuleOp"> {
    let summary = "Inserts deterministic scope-exit drops for unmoved affine locals with //sigo:drop.";
    let description = [{
        Runs immediately after BorrowCheckPass and before GoInlinePass. For
        affine local variables whose type registers a //sigo:drop method,
        inserts LIFO calls to the drop method on function return edges when
        still Live, or guarded by a stack boolean drop flag when MaybeMoved
        (conditionally moved across branches).
    }];
    let dependentDialects = ["mlir::go::GoDialect"];
}

def StrictSafetyPass : Pass<"go-strict-safety", "::mlir::ModuleOp"> {
    let summary = "Enforces strict safety rules (zero implicit GC heap allocations).";
    let description = [{
        Runs after HeapEscapePass when module go.safety is "strict" (or on
        //sigo:safe functions in strict mode). Rejects any go.alloca promoted
        to heap inside non-//sigo:trusted checked functions.
    }];
}

def LowerToCorePass : Pass<"lower-go-to-core", "::mlir::ModuleOp"> {
    let summary = "Lower Go IR to core dialects";
    let description = [{
        Lower Go IR to core dialects
    }];
}

def LowerToLLVMPass : Pass<"lower-go-to-llvm", "::mlir::ModuleOp"> {
    let summary = "Lower Go IR to LLVM IR";
    let description = [{
        Lower Go IR to LLVM IR
    }];
}

#endif // _MLIR_DIALECT_GO_TRANSFORMS_PASSES