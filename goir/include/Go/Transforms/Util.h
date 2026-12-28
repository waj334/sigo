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

// The module attribute that selects borrow-checker safety mode:
// "off" (default, checks only //sigo:safe functions), "check", or "strict".
inline constexpr llvm::StringLiteral kSafetyAttr = "go.safety";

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

/// Attribute set on `go.make.interface` once its value operand holds a
/// direct-in-word scalar packed into `!go.ptr` rather than a pointer to memory.
inline constexpr llvm::StringLiteral kDirectIfaceAttr = "go.direct";

/// Returns the target pointer bitwidth from the enclosing module's data layout.
unsigned getPointerBitWidth(mlir::Operation* op);

/// Reports whether `type` is a non-pointer scalar stored directly in
/// `_interface.value` (bool, integer, or float with width <= ptrBitWidth,
/// including named types over them).
bool isDirectIfaceScalar(mlir::Type type, unsigned ptrBitWidth);

/// Reports whether `type` is stored directly in `_interface.value` (pointers,
/// unsafe.Pointer, or direct scalars).
bool isDirectIface(mlir::Type type, unsigned ptrBitWidth);

/// Reports whether `type` is a non-empty Go interface (named or unnamed) whose
/// runtime representation carries `*_itab` in slot 1 instead of concrete `*_type`.
inline bool isNonEmptyInterface(mlir::Type type)
{
  if (!type)
    return false;
  if (auto ifaceT = mlir::go::dyn_cast<InterfaceType>(type))
    return !ifaceT.getMethods().empty();
  return false;
}

/// Packs a GoIR direct-scalar value into an opaque `!go.ptr` word.
mlir::Value packDirectIfaceScalar(
  mlir::OpBuilder& builder,
  mlir::Location loc,
  mlir::Value val,
  unsigned ptrBitWidth);

/// Unpacks an opaque `!go.ptr` word holding a direct scalar back to `targetType`.
mlir::Value unpackDirectIfaceScalar(
  mlir::OpBuilder& builder,
  mlir::Location loc,
  mlir::Value ptrVal,
  mlir::Type targetType,
  unsigned ptrBitWidth);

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
