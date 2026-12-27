#include "../../include/Go/Util.h"

#include <mutex>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/xxhash.h>

#include <mlir/Dialect/LLVMIR/LLVMTypes.h>

namespace mlir::go
{

static bool typeHasPointersImpl(mlir::Type type, llvm::SmallDenseSet<mlir::Type, 8>& visited)
{
  while (auto named = mlir::dyn_cast<NamedType>(type))
  {
    type = named.getUnderlying();
  }

  return TypeSwitch<Type, bool>(type)
    .Case<PointerType, SliceType, StringType, MapType, ChanType, InterfaceType, FunctionType>(
      [](auto) { return true; })
    .Case(
      [&](ArrayType arr)
      {
        if (arr.getLength() == 0)
        {
          return false;
        }
        return typeHasPointersImpl(arr.getElementType(), visited);
      })
    .Case(
      [&](GoStructType structTy)
      {
        if (!visited.insert(structTy).second)
        {
          return false;
        }
        for (const auto& field : structTy.getFields())
        {
          if (typeHasPointersImpl(std::get<1>(field), visited))
          {
            return true;
          }
        }
        return false;
      })
    .Default([](Type) { return false; });
}

bool typeHasPointers(const mlir::Type& type)
{
  llvm::SmallDenseSet<mlir::Type, 8> visited;
  return typeHasPointersImpl(type, visited);
}

GoTypeId GetGoTypeId(const mlir::Type& type)
{
  return TypeSwitch<Type, GoTypeId>(type)
    .Case([](BooleanType T) { return GoTypeId::Bool; })
    .Case(
      [](IntegerType T)
      {
        if (T.isUintptr())
        {
          return GoTypeId::Uintptr;
        }

        if (auto width = T.getWidth(); width.has_value())
        {
          switch (*width)
          {
            case 8:
              return T.isSigned() ? GoTypeId::Int8 : GoTypeId::Uint8;
            case 16:
              return T.isSigned() ? GoTypeId::Int16 : GoTypeId::Uint16;
            case 32:
              return T.isSigned() ? GoTypeId::Int32 : GoTypeId::Uint32;
            case 64:
              return T.isSigned() ? GoTypeId::Int64 : GoTypeId::Uint64;
            default:
              return GoTypeId::Invalid;
          }
        }

        // This integer is not any fixed-width integer.
        return T.isSigned() ? GoTypeId::Int : GoTypeId::Uint;
      })
    .Case([](FloatType T) { return T.getWidth() == 32 ? GoTypeId::Float32 : GoTypeId::Float64; })
    .Case(
      [](ComplexType T)
      {
        return mlir::cast<FloatType>(T.getElementType()).getWidth() == 32 ? GoTypeId::Complex64
                                                                          : GoTypeId::Complex128;
      })
    .Case([](ArrayType T) { return GoTypeId::Array; })
    .Case([](ChanType T) { return GoTypeId::Chan; })
    .Case([](FunctionType T) { return GoTypeId::Func; })
    .Case([](InterfaceType T) { return GoTypeId::Interface; })
    .Case([](MapType T) { return GoTypeId::Map; })
    .Case([](PointerType T)
          { return T.getElementType().has_value() ? GoTypeId::Pointer : GoTypeId::UnsafePointer; })
    .Case([](SliceType T) { return GoTypeId::Slice; })
    .Case([](StringType T) { return GoTypeId::String; })
    .Case([](GoStructType T) { return GoTypeId::Struct; })
    .Default([](Type T) { return GoTypeId::Invalid; });
}

static void writeGoTypeName(llvm::raw_ostream& os, Type T, unsigned depth);

static void writeGoTuple(llvm::raw_ostream& os, ArrayRef<Type> types, unsigned depth)
{
  os << '(';
  llvm::interleave(
    types, os, [&](Type t) { writeGoTypeName(os, t, depth); }, ", ");
  os << ')';
}

// writeGoSignature writes a function type without "func": "(int) (bool, error)".
static void writeGoSignature(llvm::raw_ostream& os, FunctionType T, unsigned depth)
{
  writeGoTuple(os, T.getInputs(), depth);
  const auto results = T.getResults();
  if (results.size() == 1)
  {
    os << ' ';
    writeGoTypeName(os, results.front(), depth);
  }
  else if (!results.empty())
  {
    os << ' ';
    writeGoTuple(os, results, depth);
  }
}

static void writeGoTypeName(llvm::raw_ostream& os, Type T, unsigned depth)
{
  // Only an unnamed type can contain itself, through an identified struct or
  // interface; cut such a cycle off instead of recursing forever.
  if (++depth > 16)
  {
    os << "...";
    return;
  }
  if (const auto named = mlir::dyn_cast<NamedType>(T))
  {
    os << named.getName().getValue();
    return;
  }
  switch (GetGoTypeId(T))
  {
    case GoTypeId::Bool:
      os << "bool";
      return;
    case GoTypeId::Int:
      os << "int";
      return;
    case GoTypeId::Int8:
      os << "int8";
      return;
    case GoTypeId::Int16:
      os << "int16";
      return;
    case GoTypeId::Int32:
      os << "int32";
      return;
    case GoTypeId::Int64:
      os << "int64";
      return;
    case GoTypeId::Uint:
      os << "uint";
      return;
    case GoTypeId::Uint8:
      os << "uint8";
      return;
    case GoTypeId::Uint16:
      os << "uint16";
      return;
    case GoTypeId::Uint32:
      os << "uint32";
      return;
    case GoTypeId::Uint64:
      os << "uint64";
      return;
    case GoTypeId::Uintptr:
      os << "uintptr";
      return;
    case GoTypeId::Float32:
      os << "float32";
      return;
    case GoTypeId::Float64:
      os << "float64";
      return;
    case GoTypeId::Complex64:
      os << "complex64";
      return;
    case GoTypeId::Complex128:
      os << "complex128";
      return;
    case GoTypeId::String:
      os << "string";
      return;
    case GoTypeId::UnsafePointer:
      os << "unsafe.Pointer";
      return;
    case GoTypeId::Pointer:
      os << '*';
      writeGoTypeName(os, *mlir::cast<PointerType>(T).getElementType(), depth);
      return;
    case GoTypeId::Slice:
      os << "[]";
      writeGoTypeName(os, mlir::cast<SliceType>(T).getElementType(), depth);
      return;
    case GoTypeId::Array:
    {
      const auto array = mlir::cast<ArrayType>(T);
      os << '[' << array.getLength() << ']';
      writeGoTypeName(os, array.getElementType(), depth);
      return;
    }
    case GoTypeId::Map:
    {
      const auto map = mlir::cast<MapType>(T);
      os << "map[";
      writeGoTypeName(os, map.getKeyType(), depth);
      os << ']';
      writeGoTypeName(os, map.getValueType(), depth);
      return;
    }
    case GoTypeId::Chan:
    {
      const auto chan = mlir::cast<ChanType>(T);
      switch (chan.getDirection())
      {
        case ChanDirection::SendOnly:
          os << "chan<- ";
          break;
        case ChanDirection::RecvOnly:
          os << "<-chan ";
          break;
        default:
          os << "chan ";
          break;
      }
      writeGoTypeName(os, chan.getElementType(), depth);
      return;
    }
    case GoTypeId::Func:
      os << "func";
      writeGoSignature(os, mlir::cast<FunctionType>(T), depth);
      return;
    case GoTypeId::Interface:
    {
      const auto methods = mlir::cast<InterfaceType>(T).getMethods();
      if (methods.empty())
      {
        os << "interface {}";
        return;
      }
      os << "interface { ";
      llvm::interleave(
        methods,
        os,
        [&](const auto& method)
        {
          os << method.first;
          if (const auto fn = mlir::dyn_cast<FunctionType>(method.second))
          {
            writeGoSignature(os, fn, depth);
          }
          else
          {
            os << "()";
          }
        },
        "; ");
      os << " }";
      return;
    }
    case GoTypeId::Struct:
    {
      const auto fields = mlir::cast<GoStructType>(T).getFields();
      if (fields.empty())
      {
        os << "struct {}";
        return;
      }
      os << "struct { ";
      llvm::interleave(
        fields,
        os,
        [&](const auto& field)
        {
          const auto& [name, type, tags] = field;
          if (name)
          {
            os << name.getValue() << ' ';
          }
          writeGoTypeName(os, type, depth);
        },
        "; ");
      os << " }";
      return;
    }
    default:
      T.print(os);
      return;
  }
}

std::string goTypeName(const mlir::Type& T)
{
  std::string name;
  llvm::raw_string_ostream os(name);
  writeGoTypeName(os, T, 0);
  return name;
}

std::string typeStr(const mlir::Type& T)
{
  std::string typeStr;
  llvm::raw_string_ostream in(typeStr);
  T.print(in);
  return typeStr;
}

uint64_t stableHash(llvm::StringRef value)
{
  return llvm::xxh3_64bits(value);
}

uint64_t stableTypeHash(const mlir::Type& T)
{
  return stableHash(typeStr(T));
}

std::string
formatMethodKey(const StringRef name, const mlir::TypeRange inputs, const mlir::TypeRange outputs)
{
  // The method's name and signature, printed: the IDs are constants in the
  // type information and at call sites, so they must be the same every build.
  std::string key;
  llvm::raw_string_ostream os(key);
  os << name << '(';
  for (const auto& t : inputs)
  {
    t.print(os);
    os << ',';
  }
  os << ")(";
  for (const auto& t : outputs)
  {
    t.print(os);
    os << ',';
  }
  os << ')';
  return key;
}

llvm::hash_code
computeMethodHash(const StringRef name, const mlir::TypeRange inputs, const mlir::TypeRange outputs)
{
  return llvm::hash_code(static_cast<size_t>(stableHash(formatMethodKey(name, inputs, outputs))));
}

void stringReplaceAll(std::string& input, const std::string& substr, const std::string& str)
{
  for (size_t pos = input.find(substr); pos != std::string::npos; pos = input.find(substr))
  {
    input.replace(pos, substr.size(), str);
  }
}

//std::string formatPackageSymbol(std::string pkg, std::string symbol)
std::string formatPackageSymbol(const std::string& pkg, const std::string& symbol)
{
  /*
  // NOTE: Name mangling is disabled for now.
  stringReplaceAll(pkg, "/", "$");
  stringReplaceAll(symbol, ".", "@");
  return  pkg + "@" + symbol;
  */
  return pkg + "." + symbol;
}

} // namespace mlir::go
