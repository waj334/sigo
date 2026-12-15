#pragma once

#include "Go/IR/GoOps.h"

namespace mlir::go
{

bool isImmutableGlobal(go::GlobalOp globalOp);
bool canMaterializeAsGlobalInitializer(go::GlobalOp globalOp);
bool isConstantInitializerValue(
  mlir::Value value,
  llvm::DenseMap<mlir::Value, bool>& memo,
  llvm::DenseSet<go::GlobalOp>& activeGlobals);

bool canMaterializeImmutableGlobalInitializer(
  go::GlobalOp globalOp,
  llvm::DenseMap<mlir::Value, bool>& memo,
  llvm::DenseSet<go::GlobalOp>& activeGlobals);

// The module attribute that selects freestanding mode. Its value is the
// array of symbol names that stay public: the built package's exports.
inline constexpr llvm::StringLiteral kFreestandingAttr = "go.freestanding";

// The attribute on a global whose initializer was erased because package
// initialization never runs in a freestanding build.
inline constexpr llvm::StringLiteral kNeedsInitAttr = "go.needsInit";

// Reports whether op is in a module built in freestanding mode.
bool isFreestanding(mlir::Operation* op);

// Returns the symbols that stay public in a freestanding module, or null.
mlir::ArrayAttr getFreestandingRoots(mlir::Operation* op);

mlir::Value createGlobalString(mlir::Location loc, mlir::OpBuilder &builder,
                                     mlir::StringRef name, mlir::StringRef value,
                                     mlir::StringRef section,
                                     mlir::LLVM::Linkage linkage);

} // namespace mlir::go
