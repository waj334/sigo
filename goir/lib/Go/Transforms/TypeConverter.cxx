#include "Go/Transforms/TypeConverter.h"

#include <mlir/Conversion/LLVMCommon/LoweringOptions.h>
#include <mlir/Dialect/Complex/IR/Complex.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>

#include "Go/Util.h"
#include <Go/IR/GoOps.h>

namespace mlir::go
{
RuntimeTypeLookUp::RuntimeTypeLookUp(mlir::ModuleOp module)
{
  assert(module->hasAttr("go.runtimeTypes"));
  auto typeMap = mlir::dyn_cast<mlir::DictionaryAttr>(module->getAttr("go.runtimeTypes"));
  for (auto entry : typeMap)
  {
    m_typeMap[entry.getName().getValue()] = mlir::dyn_cast<mlir::TypeAttr>(entry.getValue()).getValue();
  }
}

CoreTypeConverter::CoreTypeConverter(mlir::ModuleOp module)
  : TypeConverter()
  , RuntimeTypeLookUp(module)
{
  mlir::DataLayout dataLayout(module);
  const uint64_t indexTypeWidth = dataLayout.getTypeSizeInBits(IndexType::get(module.getContext()));

  // Add Go-specific type conversions. Preserve runtime/cgo.VAList until
  // LLVMTypeConverter lowers it to the target's exact C ABI va_list type.
  this->addConversion([&](NamedType T) -> mlir::Type {
    if (T.getName().getValue() == "runtime/cgo.VAList")
      return T;
    return this->convertType(baseType(T));
  });

  this->addConversion(
    [&](FunctionType T)
    {
      TypeConverter::SignatureConversion result(T.getNumInputs());
      SmallVector<Type, 1> newResults;
      if (
        failed(convertSignatureArgs(T.getInputs(), result)) ||
        failed(convertTypes(T.getResults(), newResults)))
      {
        return std::optional<Type>();
      }

      return std::optional<Type>(
        FunctionType::get(T.getContext(), result.getConvertedTypes(), newResults));
    });

  this->addConversion([&](BooleanType T) { return mlir::IntegerType::get(T.getContext(), 1); });

  this->addConversion(
    [indexTypeWidth](IntegerType T)
    {
      if (auto width = T.getWidth(); width.has_value())
      {
        return mlir::IntegerType::get(T.getContext(), *width);
      }
      return mlir::IntegerType::get(T.getContext(), indexTypeWidth);
    });

  this->addConversion(
    [&](FunctionType T)
    {
      SmallVector<Type> inputTypes;
      inputTypes.reserve(T.hasReceiver() ? T.getNumInputs() + 1 : T.getNumInputs());

      SmallVector<Type> resultTypes;
      resultTypes.reserve(T.getNumResults());

      if (T.hasReceiver())
      {
        inputTypes.push_back(this->convertType(T.getReceiver()));
      }

      for (size_t i = 0; i < T.getNumInputs(); ++i)
      {
        inputTypes.push_back(this->convertType(T.getInput(i)));
      }

      for (size_t i = 0; i < T.getNumResults(); ++i)
      {
        resultTypes.push_back(this->convertType(T.getResult(i)));
      }

      return mlir::FunctionType::get(T.getContext(), inputTypes, resultTypes);
    });

  this->ignoreType<FloatType>();
  this->ignoreType<ArrayType>();
  this->ignoreType<ChanType>();
  this->ignoreType<InterfaceType>();
  this->ignoreType<MapType>();
  this->ignoreType<SliceType>();
  this->ignoreType<StringType>();
  this->ignoreType<PointerType>();
  this->ignoreType<GoStructType>();
  this->ignoreType<LLVM::LLVMStructType>();
  this->ignoreType<ComplexType>();
  this->ignoreType<mlir::IntegerType>();

  addSourceMaterialization(
    [&](OpBuilder& builder, Type resultType, ValueRange inputs, Location loc) -> mlir::Value
    {
      if (inputs.size() != 1)
      {
        return {};
      }

      // Handle integer type mismatch between dialects.
      return UnrealizedConversionCastOp::create(builder, loc, resultType, inputs).getResult(0);
    });

  addTargetMaterialization(
    [&](OpBuilder& builder, Type resultType, ValueRange inputs, Location loc) -> mlir::Value
    {
      if (inputs.size() != 1)
      {
        return {};
      }

      // Handle integer type mismatch between dialects.
      return UnrealizedConversionCastOp::create(builder, loc, resultType, inputs).getResult(0);
    });
}

mlir::Type CoreTypeConverter::convertArray(ArrayType T) const
{
  // Convert the element type
  auto ET = this->convertType(T.getElementType());

  // Create the equivalent LLVM array type
  return ::mlir::LLVM::LLVMArrayType::get(ET, T.getLength());
}

LLVMTypeConverter::LLVMTypeConverter(mlir::ModuleOp module, const mlir::LowerToLLVMOptions& options)
  : mlir::LLVMTypeConverter(module.getContext(), options)
  , RuntimeTypeLookUp(module)
  , m_module(module)
  , m_mlirDataLayout(module)
{
  this->addConversion([&](const NamedType T) -> mlir::Type {
    if (T.getName().getValue() == "runtime/cgo.VAList")
    {
      auto tripleAttr = m_module->getAttrOfType<mlir::StringAttr>("llvm.target_triple");
      const StringRef triple = tripleAttr ? tripleAttr.getValue() : "";
      const auto i32Ty = mlir::IntegerType::get(T.getContext(), 32);
      if (triple.starts_with("xtensa"))
        return mlir::LLVM::LLVMArrayType::get(i32Ty, 3);
      if (triple.starts_with("riscv32"))
        return mlir::LLVM::LLVMPointerType::get(T.getContext());
      if (triple.starts_with("arm") || triple.starts_with("thumb"))
        return mlir::LLVM::LLVMArrayType::get(i32Ty, 1);
      return mlir::LLVM::LLVMPointerType::get(T.getContext());
    }
    return this->convertType(baseType(T));
  });

  this->addConversion(
    [&](const ArrayType T)
    {
      // Convert the element type
      const auto ET = this->convertType(T.getElementType());

      // Create the equivalent LLVM array type
      return ::mlir::LLVM::LLVMArrayType::get(ET, T.getLength());
    });

  this->addConversion(
    [&](const GoStructType type) -> std::optional<Type>
    {
      if (const auto it = this->m_typeMap.find(type); it != this->m_typeMap.end())
      {
        // Return the cached type.
        return it->second;
      }

      mlir::LLVM::LLVMStructType structType;
      if (!type.isLiteral())
      {
        std::string name;
        llvm::raw_string_ostream os(name);

        // Check if this is a CGo struct (e.g. "main._cgo_testStruct").
        // Match the CIR naming convention ("struct.<cname>") so both sides
        // lower to the same LLVM struct type.
        auto id = type.getId().str();
        auto dotPos = id.rfind('.');
        if (dotPos != std::string::npos)
        {
          auto localName = llvm::StringRef(id).substr(dotPos + 1);
          if (localName.starts_with("_cgo_"))
            os << "struct." << localName.drop_front(5);
          else
            os << "llvm_struct_" << id;
        }
        else
        {
          os << "llvm_struct_" << id;
        }

        structType = mlir::LLVM::LLVMStructType::getIdentified(type.getContext(), name);

        // Cache this struct type early for converting recursive struct types.
        this->m_typeMap[type] = structType;
      }

      // Convert the struct field types.
      SmallVector<Type> fieldTypes;
      fieldTypes.reserve(type.getNumFields());
      if (this->convertTypes(type.getFieldTypes(), fieldTypes).failed())
      {
        return std::nullopt;
      }

      if (type.isLiteral())
      {
        auto litType = mlir::LLVM::LLVMStructType::getLiteral(type.getContext(), fieldTypes);
        this->m_typeMap[type] = litType;
        return litType;
      }

      if (structType.setBody(fieldTypes, false).failed())
      {
        return std::nullopt;
      }
      return structType;
    });

  this->addConversion(
    [&](mlir::go::FunctionType T)
    {
      SmallVector<Type> inputTypes;
      inputTypes.reserve(T.hasReceiver() ? T.getNumInputs() + 1 : T.getNumInputs());

      SmallVector<Type> resultTypes;
      resultTypes.reserve(T.getNumResults());

      if (T.hasReceiver())
      {
        inputTypes.push_back(this->convertType(T.getReceiver()));
      }

      for (size_t i = 0; i < T.getNumInputs(); ++i)
      {
        inputTypes.push_back(this->convertType(T.getInput(i)));
      }

      for (size_t i = 0; i < T.getNumResults(); ++i)
      {
        resultTypes.push_back(this->convertType(T.getResult(i)));
      }

      const auto funcType = mlir::FunctionType::get(T.getContext(), inputTypes, resultTypes);
      SignatureConversion result(funcType.getNumInputs());
      return this->convertFunctionSignature(funcType, false, false, result);
    });

  this->addConversion([&](BooleanType T) { return mlir::IntegerType::get(T.getContext(), 1); });

  this->addConversion(
    [&](IntegerType T)
    {
      if (auto width = T.getWidth(); width.has_value())
      {
        return mlir::IntegerType::get(T.getContext(), *width);
      }
      return mlir::IntegerType::get(T.getContext(), this->getPointerBitwidth());
    });
  this->addConversion([&](PointerType T) { return this->convertPointer(T); });
  this->addRuntimeTypeConversion<ChanType>();
  this->addRuntimeTypeConversion<InterfaceType>();
  this->addRuntimeTypeConversion<MapType>();
  this->addRuntimeTypeConversion<SliceType>();
  this->addRuntimeTypeConversion<StringType>();

  // Index top-level module symbols and function metadata once so LowerToLLVM
  // patterns and TypeInfo generation perform O(1) lookups instead of linear
  // module.lookupSymbol / module.walk scans.
  for (mlir::Operation& op : *module.getBody())
  {
    if (auto symOp = mlir::dyn_cast<mlir::SymbolOpInterface>(&op))
    {
      m_moduleSymbols.insert(symOp.getName());
    }
    if (auto globalOp = mlir::dyn_cast<mlir::LLVM::GlobalOp>(&op))
    {
      m_llvmGlobals[globalOp.getSymName()] = globalOp;
      continue;
    }
    if (auto funcIface = mlir::dyn_cast<mlir::FunctionOpInterface>(&op))
    {
      CachedFuncMetadata meta;
      if (auto origAttr = op.getAttrOfType<mlir::TypeAttr>("originalType"))
      {
        meta.originalType = mlir::dyn_cast<mlir::go::FunctionType>(origAttr.getValue());
        meta.goFuncType = meta.originalType;
      }
      if (!meta.goFuncType)
      {
        if (auto fnTypeAttr = op.getAttrOfType<mlir::TypeAttr>("function_type"))
        {
          meta.goFuncType = mlir::dyn_cast<mlir::go::FunctionType>(fnTypeAttr.getValue());
        }
      }
      meta.promotedFrom = op.getAttrOfType<mlir::StringAttr>("promotedFrom");
      meta.methodId = op.getAttrOfType<mlir::StringAttr>("methodId");

      if (auto stdFunc = mlir::dyn_cast<mlir::func::FuncOp>(&op))
      {
        const auto fnTy = stdFunc.getFunctionType();
        meta.numResults = fnTy.getNumResults();
        SignatureConversion sigConv(fnTy.getNumInputs());
        if (auto convTy = this->convertFunctionSignature(fnTy, false, false, sigConv))
        {
          meta.llvmFuncType = mlir::dyn_cast<mlir::LLVM::LLVMFunctionType>(convTy);
        }
      }
      else if (auto llvmFunc = mlir::dyn_cast<mlir::LLVM::LLVMFuncOp>(&op))
      {
        meta.llvmFuncType = llvmFunc.getFunctionType();
        if (meta.originalType)
        {
          meta.numResults = meta.originalType.getNumResults();
        }
      }

      const llvm::StringRef name = funcIface.getName();
      m_funcMetadata[name] = meta;
      if (const auto dollarPos = name.find("$instance_"); dollarPos != llvm::StringRef::npos)
      {
        m_genericInstances[name.substr(0, dollarPos)].emplace_back(name.str(), meta);
      }
    }
  }
}

mlir::Type LLVMTypeConverter::convertPointer(PointerType T) const
{
  return mlir::LLVM::LLVMPointerType::get(T.getContext());
}
} // namespace mlir::go
