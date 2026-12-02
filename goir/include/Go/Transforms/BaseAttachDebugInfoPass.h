#pragma once

#include <filesystem>

#include <llvm/ADT/ScopeExit.h>
#include <llvm/BinaryFormat/Dwarf.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Util.h"

namespace mlir::go
{

struct BaseAttachDebugInfoPass
{
  DenseMap<Type, LLVM::DITypeAttr> m_typeMap;
  DenseMap<Type, DistinctAttr> m_idMap;
  DenseMap<Type, DictionaryAttr> m_typeDataMap;
  DenseMap<Type, LocationAttr> m_typeDeclareLocationMap;
  DenseSet<Type> m_activeTypes;

  // Number of struct types whose debug info is currently being constructed.
  unsigned m_structDepth = 0;

  // Types cached while a struct was under construction. Their debug info may
  // contain recursive self references to an enclosing struct, which are only
  // valid inside that struct's definition, so they must not outlive it.
  SmallVector<Type> m_provisionalTypes;

  void cacheType(Type type, LLVM::DITypeAttr attr)
  {
    if (m_structDepth > 0)
    {
      m_provisionalTypes.push_back(type);
    }
    m_typeMap[type] = attr;
  }

  LLVM::DITypeAttr getDITypeAttr(
    MLIRContext* context,
    Type type,
    const LLVM::DIFileAttr fileAttr,
    const uint32_t line,
    const LLVM::DIScopeAttr scopeAttr,
    const DataLayout& dataLayout,
    const RuntimeTypeLookUp& runtimeTypes,
    const StringRef name = StringRef())
  {
    if (m_typeMap.lookup(type))
    {
      return m_typeMap[type];
    }

    // Clean up name.
    std::string _name = name.str();
    stringReplaceAll(_name, ".", "_");
    stringReplaceAll(_name, "/", "_");
    stringReplaceAll(_name, "-", "_");

    LLVM::DITypeAttr result;

    const auto kind = GetGoTypeId(baseType(type));
    const unsigned size = dataLayout.getTypeSizeInBits(type);
    const unsigned align = dataLayout.getTypeABIAlignment(type);

    if (const auto namedType = mlir::dyn_cast<NamedType>(type); namedType)
    {
      std::string alias = namedType.getName().str();
      stringReplaceAll(alias, ".", "_");
      stringReplaceAll(alias, "/", "_");
      stringReplaceAll(alias, "-", "_");

      // If the underlying type already has a cached or provisional rec-self DI
      // entry (for example an enclosing GoStructType under construction), bind
      // the typedef directly to it instead of tripping the cycle guard and
      // returning DINullTypeAttr into an enclosing array or member.
      LLVM::DITypeAttr underlyingType = m_typeMap.lookup(namedType.getUnderlying());
      if (!underlyingType)
      {
        if (!m_activeTypes.insert(type).second)
        {
          return LLVM::DINullTypeAttr::get(context);
        }
        llvm::scope_exit activeGuard([&] { m_activeTypes.erase(type); });
        underlyingType = getDITypeAttr(
          context,
          namedType.getUnderlying(),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes,
          namedType.getName());
      }

      result = LLVM::DIDerivedTypeAttr::get(
        context,
        llvm::dwarf::DW_TAG_typedef,
        mlir::StringAttr::get(context, alias),
        fileAttr,
        line,
        /*scope=*/LLVM::DIScopeAttr{},
        underlyingType,
        size,
        align,
        0,
        std::nullopt,
        LLVM::DIFlags::Zero,
        LLVM::DINodeAttr());
      this->cacheType(type, result);
      return result;
    }

    if (!m_activeTypes.insert(type).second)
    {
      return LLVM::DINullTypeAttr::get(context);
    }
    llvm::scope_exit activeGuard([&] { m_activeTypes.erase(type); });

    // Create the type information based kind
    switch (kind)
    {
      case GoTypeId::Bool:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "bool", 1, llvm::dwarf::DW_ATE_boolean);
        break;
      case GoTypeId::Int:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int8:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "char", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int16:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "short", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int32:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int64:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "long long int",
          size,
          llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Uint:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned int",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint8:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned char",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint16:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned short",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint32:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned int",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint64:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned long long int",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uintptr:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "unsigned long",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Float32:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "float", size, llvm::dwarf::DW_ATE_float);
        break;
      case GoTypeId::Float64:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "double", size, llvm::dwarf::DW_ATE_float);
        break;
      case GoTypeId::Complex64:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "complex64",
          size,
          llvm::dwarf::DW_ATE_complex_float);
        break;
      case GoTypeId::Complex128:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "complex128",
          size,
          llvm::dwarf::DW_ATE_complex_float);
        break;
      case GoTypeId::Array:
      {
        const auto recId = this->getOrCreateId(type);
        const auto arrayType = go::cast<ArrayType>(type);

        auto i64 = mlir::IntegerType::get(context, 64);

        const auto countAttr =
          IntegerAttr::get(i64, arrayType.getLength());

        const auto diSubrange =
          LLVM::DISubrangeAttr::get(
            context,
            countAttr,
            nullptr,
            nullptr, // upperBound
            nullptr  // stride
          );

        const auto elemType = arrayType.getElementType();
        auto elemDIAttr = getDITypeAttr(
          context,
          elemType,
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        // LLVM's IR verifier requires DW_TAG_array_type to have a non-null
        // baseType. If a non-struct recursive cycle (e.g. `type T *[N]T`)
        // terminated at m_activeTypes with DINullTypeAttr, substitute a valid
        // sized fallback DITypeAttr.
        if (!elemDIAttr || mlir::isa<LLVM::DINullTypeAttr>(elemDIAttr))
        {
          const unsigned elemSize = dataLayout.getTypeSizeInBits(elemType);
          const unsigned elemAlign = dataLayout.getTypeABIAlignment(elemType);
          if (GetGoTypeId(baseType(elemType)) == GoTypeId::Pointer)
          {
            const auto voidBase = LLVM::DIBasicTypeAttr::get(
              context, llvm::dwarf::DW_TAG_base_type, "void", 0, llvm::dwarf::DW_ATE_unsigned);
            elemDIAttr = LLVM::DIDerivedTypeAttr::get(
              context,
              llvm::dwarf::DW_TAG_pointer_type,
              StringAttr::get(context, "void*"),
              fileAttr,
              line,
              /*scope=*/LLVM::DIScopeAttr{},
              voidBase,
              elemSize,
              elemAlign,
              0,
              std::nullopt,
              LLVM::DIFlags::Zero,
              LLVM::DINodeAttr());
          }
          else
          {
            elemDIAttr = LLVM::DIBasicTypeAttr::get(
              context,
              llvm::dwarf::DW_TAG_base_type,
              "unsigned char",
              elemSize,
              llvm::dwarf::DW_ATE_unsigned);
          }
        }

        result = mlir::LLVM::DICompositeTypeAttr::get(
          context,
          recId,
          false,
          llvm::dwarf::DW_TAG_array_type,
          StringAttr::get(context, _name),
          nullptr,
          0,
          nullptr,
          elemDIAttr,
          mlir::LLVM::DIFlags::Zero,
          size,
          align * 8,
          nullptr,
          nullptr,
          nullptr,
          nullptr,
          {diSubrange});

        break;
      }
      case GoTypeId::Chan:
        result = getDITypeAttr(
          context,
          runtimeTypes.lookupRuntimeType("chan"),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        break;
      case GoTypeId::Func:
      {
        const auto signature = go::cast<FunctionType>(type);
        SmallVector<LLVM::DITypeAttr, 10> argTypes;
        for (const auto& argType : signature.getInputs())
        {
          argTypes.push_back(
            getDITypeAttr(context, argType, fileAttr, line, scopeAttr, dataLayout, runtimeTypes));
        }
        auto diSignature = LLVM::DISubroutineTypeAttr::get(context, argTypes);
        result = LLVM::DIDerivedTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_pointer_type,
          StringAttr::get(context, ""),
          fileAttr,
          line,
          /*scope=*/LLVM::DIScopeAttr{},
          diSignature,
          size,
          align,
          0,
          std::nullopt,
          LLVM::DIFlags::Zero,
          LLVM::DINodeAttr());
        break;
      }
      case GoTypeId::Interface:
        result = getDITypeAttr(
          context,
          runtimeTypes.lookupRuntimeType("interface"),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        break;
      case GoTypeId::Map:
        result = getDITypeAttr(
          context,
          runtimeTypes.lookupRuntimeType("map"),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        break;
      case GoTypeId::Pointer:
      {
        const auto ptrType = go::cast<PointerType>(type);
        LLVM::DITypeAttr baseTypeAttr = LLVM::DINullTypeAttr::get(context);
        if (const auto elemType = ptrType.getElementType(); elemType.has_value())
        {
          baseTypeAttr = getDITypeAttr(
            context,
            *elemType,
            fileAttr,
            line,
            scopeAttr,
            dataLayout,
            runtimeTypes);
        }
        result = LLVM::DIDerivedTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_pointer_type,
          StringAttr::get(context, ""),
          fileAttr,
          line,
          /*scope=*/LLVM::DIScopeAttr{},
          baseTypeAttr,
          size,
          align,
          0,
          std::nullopt,
          LLVM::DIFlags::Zero,
          LLVM::DINodeAttr());
        break;
      }
      case GoTypeId::Slice:
        result = getDITypeAttr(
          context,
          runtimeTypes.lookupRuntimeType("slice"),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        break;
      case GoTypeId::String:
        result = getDITypeAttr(
          context,
          runtimeTypes.lookupRuntimeType("string"),
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes);
        break;
      case GoTypeId::Struct:
      {
        const auto structT = mlir::cast<GoStructType>(type);
        const auto fields = structT.getFields();
        const auto numFields = fields.size();

        // Create the element types.
        SmallVector<LLVM::DINodeAttr> elementAttrs;
        const auto recId = this->getOrCreateId(type);

        // Short-circuit the type map so that the recursive self is returned for recursive types.
        // Checkpoint m_provisionalTypes per struct frame so nested rec-self references never
        // outlive the struct definition that binds their recId.
        const size_t provisionalCheckpoint = m_provisionalTypes.size();
        ++m_structDepth;
        this->cacheType(
          type,
          mlir::cast<LLVM::DICompositeTypeAttr>(LLVM::DICompositeTypeAttr::getRecSelf(recId)));

        for (size_t i = 0; i < numFields; i++)
        {
          const auto [fieldName, fieldType, fieldTags] = fields[i];
          const uint64_t fieldsSizeInBits = dataLayout.getTypeSizeInBits(fieldType);
          const uint64_t alignmentInBits = dataLayout.getTypeABIAlignment(fieldType) * 8;
          const auto offsetInBits = structT.getFieldOffset(dataLayout, i) * 8;

          auto fieldNameAttr = fieldName;
          if (!fieldNameAttr)
          {
            fieldNameAttr = StringAttr::get(context, "?");
          }

          // Skip fields named "_".
          if (fieldNameAttr.str() != "_")
          {
            const auto elementTypeAttr = getDITypeAttr(
              context, fieldType, fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
            const auto derivedTypeAttr = LLVM::DIDerivedTypeAttr::get(
              context,
              llvm::dwarf::DW_TAG_member,
              fieldNameAttr,
              fileAttr,
              line,
              /*scope=*/LLVM::DIScopeAttr{},
              elementTypeAttr,
              fieldsSizeInBits,
              alignmentInBits,
              offsetInBits,
              std::nullopt,
              LLVM::DIFlags::Zero,
              LLVM::DINodeAttr());
            elementAttrs.push_back(derivedTypeAttr);
          }
        }

        // Align the total struct size to the maximum of the struct alignment and the largest field
        // alignment
        const uint64_t structAlignmentInBits = dataLayout.getTypeABIAlignment(structT);
        const uint64_t structSizeInBits = dataLayout.getTypeSizeInBits(structT);

        // Create the composite type.
        const auto nameAttr = StringAttr::get(context, _name);
        result = mlir::LLVM::DICompositeTypeAttr::get(
          /*context=*/context,
          /*recId=*/recId,
          /*isRecSelf=*/false,
          llvm::dwarf::DW_TAG_structure_type,
          /*name=*/nameAttr,
          /*file=*/nullptr,
          /*line=*/0,
          /*scope=*/nullptr,
          /*baseType=*/LLVM::DINullTypeAttr::get(context),
          /*flags=*/mlir::LLVM::DIFlags::Zero,
          /*sizeInBits=*/structSizeInBits,
          /*alignInBits=*/structAlignmentInBits,
          /*dataLocation=*/nullptr,
          /*rank=*/nullptr,
          /*allocated=*/nullptr,
          /*associated=*/nullptr,
          /*elements*/ elementAttrs);

        // Once this struct is complete, forget everything cached while it was being built.
        // Those entries may hold rec-self references that are unbound outside of this struct.
        --m_structDepth;
        for (size_t i = provisionalCheckpoint; i < m_provisionalTypes.size(); ++i)
        {
          m_typeMap.erase(m_provisionalTypes[i]);
        }
        m_provisionalTypes.truncate(provisionalCheckpoint);
      }
      break;
      case GoTypeId::UnsafePointer:
      {
        const auto base = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "void", 0, llvm::dwarf::DW_ATE_unsigned);
        result = LLVM::DIDerivedTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_pointer_type,
          StringAttr::get(context, "void*"),
          fileAttr,
          line,
          /*scope=*/LLVM::DIScopeAttr{},
          base,
          size,
          align,
          0,
          std::nullopt,
          LLVM::DIFlags::Zero,
          LLVM::DINodeAttr());
      }
      break;
      default:
        return {};
    }

    this->cacheType(type, result);
    return result;
  }

  DistinctAttr getOrCreateId(Type type)
  {
    auto result = this->m_idMap[type];
    if (!result)
    {
      result = DistinctAttr::create(TypeAttr::get(type));
      m_idMap[type] = result;
    }
    return result;
  }
};

} // namespace mlir::go