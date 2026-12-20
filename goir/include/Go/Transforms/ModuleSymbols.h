#pragma once

#include <llvm/ADT/StringMap.h>

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/Pass/AnalysisManager.h>

#include "Go/IR/GoOps.h"

namespace mlir::go
{
/// What passes nested under the module (on go.func, go.global, ...) need to
/// know about the module's other top-level operations, taken before they run.
///
/// Nested passes run in parallel, one operation each, and must not look at
/// their siblings: another thread may be changing them. A module pass,
/// go-index-symbols, computes this analysis just before them, and they read it
/// with getCachedParentAnalysis. It holds nothing that refers into the module:
/// function signatures are immutable types, and each global constant is a
/// private copy, read-only while the nested passes run.
class ModuleSymbols
{
public:
  explicit ModuleSymbols(mlir::Operation* op);

  /// The signature of the go.func named name, or a null type.
  FunctionType lookupFunctionType(llvm::StringRef name) const;

  /// A copy of the go.constant_global named name, or a null op. It is not in
  /// the module: clone what it holds, do not change it.
  GlobalConstantOp lookupGlobalConstant(llvm::StringRef name) const;

  /// The operand types a call to the go.func named callee takes: its receiver,
  /// if any, then its parameters. Empty when there is no such function.
  llvm::SmallVector<mlir::Type> calleeOperandTypes(llvm::StringRef callee) const;

  /// Computed for the module as it stands, so any change to it invalidates
  /// this analysis.
  bool isInvalidated(const AnalysisManager::PreservedAnalyses& pa)
  {
    return !pa.isPreserved<ModuleSymbols>();
  }

private:
  llvm::StringMap<FunctionType> m_functionTypes;
  llvm::StringMap<mlir::OwningOpRef<GlobalConstantOp>> m_globalConstants;
};

/// The enclosing module's ModuleSymbols, as a nested pass's runOnOperation
/// gets it:
///
///   auto module = op->getParentOfType<ModuleOp>();
///   const auto* symbols =
///     requireModuleSymbols(getCachedParentAnalysis<ModuleSymbols>(module), op);
///   if (!symbols)
///     return signalPassFailure();
///
/// Null, with an error on op, when the pipeline did not run go-index-symbols
/// on the module first.
inline const ModuleSymbols* requireModuleSymbols(
  std::optional<std::reference_wrapper<ModuleSymbols>> cached,
  mlir::Operation* op)
{
  if (!cached)
  {
    op->emitError() << "this pass needs go-index-symbols to run first, on the enclosing module";
    return nullptr;
  }
  return &cached->get();
}
} // namespace mlir::go
