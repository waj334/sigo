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

/// The module attribute holding the size of the region at address 0 whose
/// accesses fault, in a build whose nil checks rely on it (nilguard).
inline constexpr llvm::StringLiteral kNilGuardAttr = "go.nilguard";

/// Marks a load whose fault on a nil pointer replaces a nil check, in a
/// nilguard build. It survives lowering to llvm.load, where loads whose
/// value is unused are made volatile so they aren't deleted.
inline constexpr llvm::StringLiteral kNilGuardedLoadAttr = "go.nilguarded";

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
                                     mlir::LLVM::Linkage linkage,
                                     uint64_t alignment = 0);

} // namespace mlir::go
