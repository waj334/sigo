#include "Go/Transforms/ModuleSymbols.h"

#include "Go/Transforms/Passes.h"

namespace mlir::go
{
#define GEN_PASS_DEF_INDEXSYMBOLSPASS
#include "Go/Transforms/Passes.h.inc"

ModuleSymbols::ModuleSymbols(mlir::Operation* op)
{
  auto module = mlir::cast<mlir::ModuleOp>(op);
  for (mlir::Operation& child : *module.getBody())
  {
    if (auto funcOp = mlir::dyn_cast<FuncOp>(child))
    {
      m_functionTypes[funcOp.getSymName()] = funcOp.getFunctionType();
    }
    else if (auto constantOp = mlir::dyn_cast<GlobalConstantOp>(child))
    {
      m_globalConstants[constantOp.getSymName()] = constantOp.clone();
    }
  }
}

FunctionType ModuleSymbols::lookupFunctionType(llvm::StringRef name) const
{
  const auto it = m_functionTypes.find(name);
  return it != m_functionTypes.end() ? it->second : FunctionType();
}

GlobalConstantOp ModuleSymbols::lookupGlobalConstant(llvm::StringRef name) const
{
  const auto it = m_globalConstants.find(name);
  return it != m_globalConstants.end() ? it->second.get() : GlobalConstantOp();
}

llvm::SmallVector<mlir::Type> ModuleSymbols::calleeOperandTypes(llvm::StringRef callee) const
{
  const FunctionType fnT = lookupFunctionType(callee);
  if (!fnT)
  {
    return {};
  }
  llvm::SmallVector<mlir::Type> result;
  if (const auto recvT = fnT.getReceiver())
  {
    result.push_back(recvT);
  }
  llvm::append_range(result, fnT.getInputs());
  return result;
}

namespace
{
struct IndexSymbolsPass : impl::IndexSymbolsPassBase<IndexSymbolsPass>
{
  using IndexSymbolsPassBase::IndexSymbolsPassBase;

  void runOnOperation() override
  {
    // Compute the analysis, and keep it: the module does not change here.
    (void)getAnalysis<ModuleSymbols>();
    markAllAnalysesPreserved();
  }
};
} // namespace
} // namespace mlir::go
