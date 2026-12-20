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
    if (const auto untypedT = mlir::dyn_cast<UntypedType>(type))
    {
      if (untypedT.getBasicKind().getValue() == UntypedBasicKind::Integer)
      {
        type = mlir::go::IntegerType::get(context, mlir::go::IntegerType::Signed, 64);
      }
      else
      {
        type = untypedT.getDefaultType();
      }
    }

    if (m_typeMap.lookup(type))
    {
      return m_typeMap[type];
    }

    // Types are named as Go spells them ("time.Duration", "[]uint8"), as
    // Go's own toolchain names them in DWARF.
    const std::string _name = name.str();

    LLVM::DITypeAttr result;

    const auto kind = GetGoTypeId(baseType(type));
    const unsigned size = dataLayout.getTypeSizeInBits(type);
    const unsigned align = dataLayout.getTypeABIAlignment(type);

    if (const auto namedType = mlir::dyn_cast<NamedType>(type); namedType)
    {
      const std::string alias = namedType.getName().str();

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

    // Cut off a type that contains itself. A pointer needs no guard: a cycle
    // through one also passes through a named type or a struct, which ends it
    // with a recursive self reference, so guarding the pointer too would only
    // turn the pointee of a *T inside T into void.
    const bool guarded = kind != GoTypeId::Pointer;
    if (guarded && !m_activeTypes.insert(type).second)
    {
      return LLVM::DINullTypeAttr::get(context);
    }
    llvm::scope_exit activeGuard(
      [&]
      {
        if (guarded)
        {
          m_activeTypes.erase(type);
        }
      });

    // Create the type information based kind
    switch (kind)
    {
      case GoTypeId::Bool:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "bool", size, llvm::dwarf::DW_ATE_boolean);
        break;
      case GoTypeId::Int:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int8:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int8", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int16:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int16", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int32:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "int32", size, llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Int64:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "int64",
          size,
          llvm::dwarf::DW_ATE_signed);
        break;
      case GoTypeId::Uint:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uint",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint8:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uint8",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint16:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uint16",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint32:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uint32",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uint64:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uint64",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Uintptr:
        result = LLVM::DIBasicTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_base_type,
          "uintptr",
          size,
          llvm::dwarf::DW_ATE_unsigned);
        break;
      case GoTypeId::Float32:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "float32", size, llvm::dwarf::DW_ATE_float);
        break;
      case GoTypeId::Float64:
        result = LLVM::DIBasicTypeAttr::get(
          context, llvm::dwarf::DW_TAG_base_type, "float64", size, llvm::dwarf::DW_ATE_float);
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
          /*identifier=*/nullptr,
          /*discriminator=*/nullptr,
          {diSubrange});

        break;
      }
      case GoTypeId::Chan:
        result = getRuntimeLayoutDITypeAttr(
          context, type, "chan", fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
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
        result = getRuntimeLayoutDITypeAttr(
          context, type, "interface", fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
        break;
      case GoTypeId::Map:
        result = getRuntimeLayoutDITypeAttr(
          context, type, "map", fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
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
        // array is a pointer to the elements, so a debugger knows their type.
        result = getRuntimeLayoutDITypeAttr(
          context,
          type,
          "slice",
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes,
          { "array", go::cast<SliceType>(type).getElementType() });
        break;
      case GoTypeId::String:
        result = getRuntimeLayoutDITypeAttr(
          context,
          type,
          "string",
          fileAttr,
          line,
          scopeAttr,
          dataLayout,
          runtimeTypes,
          { "array", mlir::go::IntegerType::get(context, mlir::go::IntegerType::Unsigned, 8) });
        break;
      case GoTypeId::Struct:
        if (!_name.empty())
        {
          // A named type's struct: its typedef carries the name.
          result = getStructDITypeAttr(
            context,
            mlir::cast<GoStructType>(type),
            type,
            _name,
            fileAttr,
            line,
            scopeAttr,
            dataLayout,
            runtimeTypes);
        }
        else
        {
          result = getNamedStructDITypeAttr(
            context,
            mlir::cast<GoStructType>(type),
            type,
            fileAttr,
            line,
            scopeAttr,
            dataLayout,
            runtimeTypes);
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

  // A field of a runtime struct whose debug type is a pointer to elemType
  // instead of the field's own (unsafe.Pointer): a slice's or string's array.
  struct PointerFieldOverride
  {
    StringRef field;
    Type elemType;
  };

  // getRuntimeLayoutDITypeAttr describes type, which the runtime represents as
  // runtime._<kind>, as a struct with that layout named after type
  // ("[]uint8", "map[string]int", "error"'s "interface { Error() string }").
  LLVM::DITypeAttr getRuntimeLayoutDITypeAttr(
    MLIRContext* context,
    Type type,
    StringRef kind,
    const LLVM::DIFileAttr fileAttr,
    const uint32_t line,
    const LLVM::DIScopeAttr scopeAttr,
    const DataLayout& dataLayout,
    const RuntimeTypeLookUp& runtimeTypes,
    PointerFieldOverride pointerField = {})
  {
    const auto layout = mlir::dyn_cast<GoStructType>(baseType(runtimeTypes.lookupRuntimeType(kind)));
    if (!layout)
    {
      return {};
    }
    return getNamedStructDITypeAttr(
      context, layout, type, fileAttr, line, scopeAttr, dataLayout, runtimeTypes, pointerField);
  }

  // getNamedStructDITypeAttr is getStructDITypeAttr behind a typedef with the
  // same name, key's Go spelling: debuggers in C mode show a struct's type as
  // "struct []uint8" but a typedef's as "[]uint8", as Go's named types show.
  LLVM::DITypeAttr getNamedStructDITypeAttr(
    MLIRContext* context,
    GoStructType structT,
    Type key,
    const LLVM::DIFileAttr fileAttr,
    const uint32_t line,
    const LLVM::DIScopeAttr scopeAttr,
    const DataLayout& dataLayout,
    const RuntimeTypeLookUp& runtimeTypes,
    PointerFieldOverride pointerField = {})
  {
    const std::string name = goTypeName(key);
    const auto structAttr = getStructDITypeAttr(
      context,
      structT,
      key,
      name,
      fileAttr,
      line,
      scopeAttr,
      dataLayout,
      runtimeTypes,
      pointerField);
    return LLVM::DIDerivedTypeAttr::get(
      context,
      llvm::dwarf::DW_TAG_typedef,
      StringAttr::get(context, name),
      fileAttr,
      line,
      /*scope=*/LLVM::DIScopeAttr{},
      structAttr,
      dataLayout.getTypeSizeInBits(structT),
      dataLayout.getTypeABIAlignment(structT) * 8,
      0,
      std::nullopt,
      LLVM::DIFlags::Zero,
      LLVM::DINodeAttr());
  }

  // getStructDITypeAttr describes structT's fields as a struct named name.
  // key is the type the description is cached under: structT itself, or the
  // Go type a runtime struct represents.
  LLVM::DITypeAttr getStructDITypeAttr(
    MLIRContext* context,
    GoStructType structT,
    Type key,
    const std::string& name,
    const LLVM::DIFileAttr fileAttr,
    const uint32_t line,
    const LLVM::DIScopeAttr scopeAttr,
    const DataLayout& dataLayout,
    const RuntimeTypeLookUp& runtimeTypes,
    PointerFieldOverride pointerField = {})
  {
    const auto fields = structT.getFields();
    const auto numFields = fields.size();

    // Create the element types.
    SmallVector<LLVM::DINodeAttr> elementAttrs;
    const auto recId = this->getOrCreateId(key);

    // Short-circuit the type map so that the recursive self is returned for recursive types.
    // Checkpoint m_provisionalTypes per struct frame so nested rec-self references never
    // outlive the struct definition that binds their recId.
    const size_t provisionalCheckpoint = m_provisionalTypes.size();
    ++m_structDepth;
    this->cacheType(
      key, mlir::cast<LLVM::DICompositeTypeAttr>(LLVM::DICompositeTypeAttr::getRecSelf(recId)));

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
      if (fieldNameAttr.str() == "_")
      {
        continue;
      }

      LLVM::DITypeAttr elementTypeAttr;
      if (pointerField.elemType && fieldNameAttr.getValue() == pointerField.field)
      {
        auto elemDIAttr = getDITypeAttr(
          context, pointerField.elemType, fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
        if (!elemDIAttr)
        {
          elemDIAttr = LLVM::DINullTypeAttr::get(context);
        }
        elementTypeAttr = LLVM::DIDerivedTypeAttr::get(
          context,
          llvm::dwarf::DW_TAG_pointer_type,
          StringAttr::get(context, ""),
          fileAttr,
          line,
          /*scope=*/LLVM::DIScopeAttr{},
          elemDIAttr,
          fieldsSizeInBits,
          alignmentInBits,
          0,
          std::nullopt,
          LLVM::DIFlags::Zero,
          LLVM::DINodeAttr());
      }
      else
      {
        elementTypeAttr =
          getDITypeAttr(context, fieldType, fileAttr, line, scopeAttr, dataLayout, runtimeTypes);
      }
      elementAttrs.push_back(LLVM::DIDerivedTypeAttr::get(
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
        LLVM::DINodeAttr()));
    }

    // Align the total struct size to the maximum of the struct alignment and the largest field
    // alignment
    const uint64_t structAlignmentInBits = dataLayout.getTypeABIAlignment(structT);
    const uint64_t structSizeInBits = dataLayout.getTypeSizeInBits(structT);

    // Create the composite type.
    const auto result = mlir::LLVM::DICompositeTypeAttr::get(
      /*context=*/context,
      /*recId=*/recId,
      /*isRecSelf=*/false,
      llvm::dwarf::DW_TAG_structure_type,
      /*name=*/StringAttr::get(context, name),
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
      /*identifier=*/nullptr,
      /*discriminator=*/nullptr,
      /*elements=*/elementAttrs);

    // Once this struct is complete, forget everything cached while it was being built.
    // Those entries may hold rec-self references that are unbound outside of this struct.
    --m_structDepth;
    for (size_t i = provisionalCheckpoint; i < m_provisionalTypes.size(); ++i)
    {
      m_typeMap.erase(m_provisionalTypes[i]);
    }
    m_provisionalTypes.truncate(provisionalCheckpoint);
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

  static LLVM::DITypeAttr getConstDITypeAttr(MLIRContext* context, LLVM::DITypeAttr baseType)
  {
    if (!baseType)
    {
      return {};
    }
    if (const auto derived = mlir::dyn_cast<LLVM::DIDerivedTypeAttr>(baseType))
    {
      if (derived.getTag() == llvm::dwarf::DW_TAG_const_type)
      {
        return baseType;
      }
    }
    return LLVM::DIDerivedTypeAttr::get(
      context,
      llvm::dwarf::DW_TAG_const_type,
      StringAttr(),
      LLVM::DIFileAttr(),
      0,
      LLVM::DIScopeAttr(),
      baseType,
      0,
      0,
      0,
      std::nullopt,
      LLVM::DIFlags::Zero,
      LLVM::DINodeAttr());
  }

  static LLVM::DIScopeAttr resolveLexicalScope(
    const mlir::go::ScopeAttr scopeAttr,
    LLVM::DIScopeAttr rootScope,
    const LLVM::DIFileAttr diFile)
  {
    if (!scopeAttr)
    {
      return rootScope;
    }
    LLVM::DIScopeAttr parent = rootScope;
    if (const auto parentScopeAttr = scopeAttr.getParent())
    {
      parent = resolveLexicalScope(parentScopeAttr, rootScope, diFile);
    }
    if (const auto start = mlir::dyn_cast_or_null<mlir::FileLineColLoc>(scopeAttr.getStart()))
    {
      const auto startPath = std::filesystem::path(start.getFilename().str());
      const auto blockFile = LLVM::DIFileAttr::get(
        rootScope.getContext(),
        startPath.filename().generic_string(),
        startPath.parent_path().generic_string());
      return LLVM::DILexicalBlockAttr::get(parent, blockFile, start.getLine(), start.getColumn());
    }
    return parent;
  }

  static LLVM::DIExpressionAttr buildConstantDIExpression(
    MLIRContext* context,
    Type goType,
    Attribute valueAttr,
    const DataLayout& dataLayout,
    bool forceUnsigned = false)
  {
    if (!valueAttr)
    {
      return {};
    }

    Type underlying = baseType(goType);
    if (const auto untypedT = mlir::dyn_cast<UntypedType>(underlying))
    {
      if (untypedT.getBasicKind().getValue() == UntypedBasicKind::Integer)
      {
        underlying = mlir::go::IntegerType::get(
          context,
          forceUnsigned ? mlir::go::IntegerType::Unsigned : mlir::go::IntegerType::Signed,
          64);
      }
      else
      {
        underlying = untypedT.getDefaultType();
      }
    }

    auto makeConstExpr = [&](unsigned dwarfOp, uint64_t rawVal) -> LLVM::DIExpressionAttr
    {
      SmallVector<LLVM::DIExpressionElemAttr, 2> ops{
        LLVM::DIExpressionElemAttr::get(context, dwarfOp, ArrayRef<uint64_t>{ rawVal }),
        LLVM::DIExpressionElemAttr::get(
          context, llvm::dwarf::DW_OP_stack_value, ArrayRef<uint64_t>{})
      };
      return LLVM::DIExpressionAttr::get(context, ops);
    };

    if (const auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(valueAttr))
    {
      if (mlir::isa<BooleanType>(underlying))
      {
        const uint64_t bval = intAttr.getValue().isZero() ? 0 : 1;
        return makeConstExpr(llvm::dwarf::DW_OP_constu, bval);
      }

      unsigned bitWidth = 64;
      bool isSignedInt = false;
      if (const auto goIntT = mlir::dyn_cast<mlir::go::IntegerType>(underlying))
      {
        bitWidth = goIntT.getWidth().value_or(dataLayout.getTypeSizeInBits(goIntT));
        isSignedInt = goIntT.isSigned() && !forceUnsigned;
      }
      else if (mlir::isa<PointerType>(underlying))
      {
        bitWidth = dataLayout.getTypeSizeInBits(underlying);
        isSignedInt = false;
      }

      if (bitWidth == 0 || bitWidth > 64)
      {
        return {};
      }

      llvm::APInt apVal = intAttr.getValue();
      if (isSignedInt)
      {
        apVal = apVal.sextOrTrunc(bitWidth);
        return makeConstExpr(
          llvm::dwarf::DW_OP_consts, static_cast<uint64_t>(apVal.getSExtValue()));
      }
      apVal = apVal.zextOrTrunc(bitWidth);
      return makeConstExpr(llvm::dwarf::DW_OP_constu, apVal.getZExtValue());
    }

    if (const auto floatAttr = mlir::dyn_cast<mlir::FloatAttr>(valueAttr))
    {
      llvm::APFloat apf = floatAttr.getValue();
      bool losesInfo = false;
      if (underlying.isF32())
      {
        apf.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      }
      else
      {
        apf.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      }
      return makeConstExpr(llvm::dwarf::DW_OP_constu, apf.bitcastToAPInt().getZExtValue());
    }

    if (const auto complexAttr = mlir::dyn_cast<mlir::go::ComplexNumberAttr>(valueAttr))
    {
      if (const auto complexT = mlir::dyn_cast<mlir::ComplexType>(underlying))
      {
        if (complexT.getElementType().isF32())
        {
          llvm::APFloat realF = complexAttr.getReal().getValue();
          llvm::APFloat imagF = complexAttr.getImag().getValue();
          bool losesInfo = false;
          realF.convert(
            llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
          imagF.convert(
            llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
          const uint64_t realBits = realF.bitcastToAPInt().getZExtValue() & 0xFFFFFFFFULL;
          const uint64_t imagBits = imagF.bitcastToAPInt().getZExtValue() & 0xFFFFFFFFULL;
          return makeConstExpr(llvm::dwarf::DW_OP_constu, (imagBits << 32) | realBits);
        }
      }
    }

    return {};
  }

  static mlir::Attribute normalizeConstantAttrForType(
    MLIRContext* context,
    mlir::Attribute attr,
    mlir::Type type,
    const DataLayout& dataLayout)
  {
    if (!attr)
    {
      return {};
    }
    if (const auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr))
    {
      const Type underlying = baseType(type);
      if (mlir::isa<BooleanType>(underlying))
      {
        return mlir::BoolAttr::get(context, !intAttr.getValue().isZero());
      }
      if (const auto goIntT = mlir::dyn_cast<mlir::go::IntegerType>(underlying))
      {
        const unsigned width = goIntT.getWidth().has_value()
          ? *goIntT.getWidth()
          : static_cast<unsigned>(dataLayout.getTypeSizeInBits(goIntT));
        auto apVal = goIntT.isSigned() ? intAttr.getValue().sextOrTrunc(width)
                                       : intAttr.getValue().zextOrTrunc(width);
        return mlir::IntegerAttr::get(mlir::IntegerType::get(context, width), apVal);
      }
      if (mlir::isa<PointerType>(underlying))
      {
        const unsigned width = static_cast<unsigned>(dataLayout.getTypeSizeInBits(underlying));
        auto apVal = intAttr.getValue().zextOrTrunc(width);
        return mlir::IntegerAttr::get(mlir::IntegerType::get(context, width), apVal);
      }
    }
    return attr;
  }

  /// Looks up the go.constant_global a constant refers to, by name; null
  /// when there is none.
  using GlobalConstantLookup = llvm::function_ref<GlobalConstantOp(llvm::StringRef)>;

  static mlir::Attribute foldConstantValue(
    GlobalConstantLookup lookupGlobalConstant,
    Value value,
    const DataLayout& dataLayout,
    llvm::SmallPtrSetImpl<Operation*>& activeGlobals)
  {
    if (!value)
    {
      return {};
    }
    Operation* defOp = value.getDefiningOp();
    if (!defOp)
    {
      return {};
    }
    auto* context = value.getContext();

    if (auto constOp = mlir::dyn_cast<ConstantOp>(defOp))
    {
      if (constOp.getValue())
      {
        return normalizeConstantAttrForType(context, *constOp.getValue(), constOp.getType(), dataLayout);
      }
      if (const auto sym = constOp.getSymRef())
      {
        if (auto refOp = lookupGlobalConstant(*sym))
        {
          if (!activeGlobals.insert(refOp.getOperation()).second)
          {
            return {};
          }
          mlir::Attribute folded;
          if (refOp.getValue())
          {
            folded = *refOp.getValue();
          }
          else if (!refOp.getBody().empty())
          {
            if (auto yieldOp = mlir::dyn_cast<YieldOp>(refOp.getBody().front().getTerminator()))
            {
              folded = foldConstantValue(lookupGlobalConstant, yieldOp.getOperand(), dataLayout, activeGlobals);
            }
          }
          activeGlobals.erase(refOp.getOperation());
          return normalizeConstantAttrForType(context, folded, constOp.getType(), dataLayout);
        }
        return {};
      }
      if (!constOp.getBody().empty())
      {
        if (auto yieldOp = mlir::dyn_cast<YieldOp>(constOp.getBody().front().getTerminator()))
        {
          const auto folded =
            foldConstantValue(lookupGlobalConstant, yieldOp.getOperand(), dataLayout, activeGlobals);
          return normalizeConstantAttrForType(context, folded, constOp.getType(), dataLayout);
        }
      }
      return {};
    }

    if (auto intToPtrOp = mlir::dyn_cast<IntToPtrOp>(defOp))
    {
      const auto folded =
        foldConstantValue(lookupGlobalConstant, intToPtrOp.getValue(), dataLayout, activeGlobals);
      return normalizeConstantAttrForType(context, folded, intToPtrOp.getType(), dataLayout);
    }

    SmallVector<Attribute, 4> operandAttrs;
    operandAttrs.reserve(defOp->getNumOperands());
    for (Value operand : defOp->getOperands())
    {
      operandAttrs.push_back(foldConstantValue(lookupGlobalConstant, operand, dataLayout, activeGlobals));
    }

    SmallVector<OpFoldResult, 4> foldResults;
    if (succeeded(defOp->fold(operandAttrs, foldResults)) && !foldResults.empty())
    {
      const auto folded = mlir::dyn_cast_or_null<mlir::Attribute>(foldResults.front());
      return normalizeConstantAttrForType(context, folded, value.getType(), dataLayout);
    }
    return {};
  }

  static mlir::Attribute foldConstantValue(
    GlobalConstantLookup lookupGlobalConstant,
    Value value,
    const DataLayout& dataLayout)
  {
    llvm::SmallPtrSet<Operation*, 8> activeGlobals;
    return foldConstantValue(lookupGlobalConstant, value, dataLayout, activeGlobals);
  }
};

} // namespace mlir::go