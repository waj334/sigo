#pragma once

#include <string>

#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Types.h>

#include <Go/IR/GoTypes.h>

namespace mlir::go
{

enum class GoTypeId : uint8_t
{
  Invalid = 0,
  Bool,
  Int,
  Int8,
  Int16,
  Int32,
  Int64,
  Uint,
  Uint8,
  Uint16,
  Uint32,
  Uint64,
  Uintptr,
  Float32,
  Float64,
  Complex64,
  Complex128,
  Array,
  Chan,
  Func,
  Interface,
  Map,
  Pointer,
  Slice,
  String,
  Struct,
  UnsafePointer
};

GoTypeId GetGoTypeId(const mlir::Type& type);

/// Reports whether a GoIR type is or transitively contains any pointer-bearing
/// Go value (pointer, unsafe.Pointer, slice, string, map, chan, interface, or
/// function/closure). Zero-length arrays contain no pointers.
bool typeHasPointers(const mlir::Type& type);

// std::string typeInfoSymbol(const mlir::Type &type, const std::string &postfix = "_");

// uint64_t getTypeId(const mlir::Type &type);

std::string typeStr(const mlir::Type& T);

/// T spelled as Go source spells it, with packages as full import paths
/// ("time.Duration", "[]uint8", "map[string]*net/http.Request"): the type
/// names Go's own toolchain writes into DWARF.
std::string goTypeName(const mlir::Type& T);

/// A hash of a string that is the same in every compiler run (xxh3, unseeded).
/// Hashes that become symbol names or constants in the output must be stable,
/// or two builds of the same sources differ.
uint64_t stableHash(llvm::StringRef value);

/// A stable hash of a type: its printed form. Never hash a type's storage
/// pointer (getImpl, getAsOpaquePointer, hash_value(Type)) into the output:
/// the address differs between runs.
uint64_t stableTypeHash(const mlir::Type& T);

std::string formatMethodKey(
  const StringRef name,
  const mlir::TypeRange inputs,
  const mlir::TypeRange outputs);

llvm::hash_code computeMethodHash(
  const StringRef name,
  const mlir::TypeRange inputs,
  const mlir::TypeRange outputs);

inline uint64_t alignTo(uint64_t value, uint64_t alignment)
{
  return (value + alignment - 1) / alignment * alignment;
}

void stringReplaceAll(std::string& input, const std::string& substr, const std::string& str);
std::string formatPackageSymbol(const std::string& pkg, const std::string& symbol);

} // namespace mlir::go
