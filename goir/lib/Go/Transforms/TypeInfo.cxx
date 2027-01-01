#include "Go/Transforms/TypeInfo.h"
#include "Go/Transforms/Util.h"

#include <algorithm>

#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/CommandLine.h>

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>

#include "Go/Util.h"

constexpr int64_t constSizeIndex = 0;
constexpr int64_t constDataIndex = 1;
constexpr int64_t constNameIndex = 2;
constexpr int64_t constNameLenIndex = 3;
constexpr int64_t constKindIndex = 4;
constexpr int64_t constFlagsIndex = 5;
constexpr uint8_t constTypeFlagDirectIface = 1 << 0;
constexpr uint8_t constTypeFlagNonEmptyIface = 1 << 1;

namespace mlir::go
{
static llvm::SmallDenseMap<mlir::Type, uint64_t> s_generatedTypeInfoMap =
  llvm::SmallDenseMap<mlir::Type, uint64_t>();
static uint64_t s_typeInfoCounter = 0;

// Note: No mutex needed here. createTypeInfo and its callers (dialect
// conversion patterns) run single-threaded within the MLIR pass manager.
uint64_t getTypeId(const mlir::Type& type)
{
  const auto it = s_generatedTypeInfoMap.find(type);
  if (it == s_generatedTypeInfoMap.end())
  {
    const auto result = s_typeInfoCounter++;
    s_generatedTypeInfoMap[type] = result;
    return result;
  }
  return it->getSecond();
}

std::string typeInfoSymbol(const mlir::Type& type, const std::string& prefix)
{
  const auto id = getTypeId(type);
  std::string symbol = "type";
  if (!prefix.empty())
  {
    symbol += "_" + prefix;
  }
  symbol += "_" + std::to_string(id);
  return symbol;
}

::mlir::LLVM::GlobalOp createUninitializedGlobal(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const mlir::go::LLVMTypeConverter& converter,
  mlir::Type type,
  const std::string& symbol,
  const mlir::Location& loc)
{
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto globalOp = ::mlir::LLVM::GlobalOp::create(
    builder, loc, type, true, mlir::LLVM::Linkage::External, symbol, Attribute());
  converter.registerLLVMGlobal(symbol, globalOp);
  return globalOp;
}

::mlir::LLVM::GlobalOp createGlobal(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const mlir::go::LLVMTypeConverter& converter,
  mlir::Type type,
  const std::string& symbol,
  const mlir::Location& loc,
  const std::function<void(OpBuilder&)>& fn)
{
  mlir::LLVM::GlobalOp globalOp = converter.lookupLLVMGlobal(symbol);
  if (!globalOp)
  {
    // Create the global struct.
    globalOp = createUninitializedGlobal(builder, module, converter, type, symbol, loc);
  }

  // If this global was already initialized (e.g. via a recursive type reference), return it.
  if (globalOp.getInitializerBlock() && !globalOp.getInitializerBlock()->empty())
  {
    return globalOp;
  }

  // Create the initializer block.
  mlir::OpBuilder::InsertionGuard guard(builder);
  auto initBlock = builder.createBlock(&globalOp.getInitializerRegion());
  builder.setInsertionPointToStart(initBlock);

  // Call the lambda.
  fn(builder);

  return globalOp;
}

// createCStringAddress returns the address of a constant holding value's
// bytes, which every use of the same bytes shares.
Value createCStringAddress(
  mlir::OpBuilder& builder,
  ModuleOp module,
  const mlir::go::LLVMTypeConverter& converter,
  StringRef value,
  const mlir::Location& loc)
{
  Value cstrValue;
  const auto strHash = stableHash(value);
  std::string cstrName = "cstr_" + std::to_string(strHash);
  if (auto cstrGlobalOp = converter.lookupLLVMGlobal(cstrName))
  {
    // Get the address of the existing C string.
    cstrValue = mlir::LLVM::AddressOfOp::create(builder, loc, cstrGlobalOp);
  }
  else
  {
    // Create a new global C char string to hold the string data.
    cstrValue =
      mlir::LLVM::createGlobalString(loc, builder, cstrName, value, mlir::LLVM::Linkage::External);
    if (auto created = mlir::dyn_cast<mlir::LLVM::GlobalOp>(module.getBody()->front()))
    {
      if (created.getSymName() == cstrName)
      {
        converter.registerLLVMGlobal(cstrName, created);
      }
    }
  }
  return cstrValue;
}

Value createGoStringValue(
  mlir::OpBuilder& builder,
  ModuleOp module,
  const mlir::go::LLVMTypeConverter& converter,
  StringRef value,
  const mlir::Location& loc)
{
  const auto gostrType = converter.convertType(converter.lookupRuntimeType("string"));
  Value cstrValue = createCStringAddress(builder, module, converter, value, loc);

  // Create the Go string value.
  Value gostrValue = mlir::LLVM::ZeroOp::create(builder, loc, gostrType);

  // Insert the C string address into the Go string struct value.
  gostrValue =
    mlir::LLVM::InsertValueOp::create(builder, loc, gostrValue, cstrValue, ArrayRef<int64_t>{ 0 });

  // Insert the string length value into the Go string struct value return the resulting Go string
  // value.
  Value lengthValue =
    mlir::LLVM::ConstantOp::create(builder, loc, builder.getI32Type(), value.size());
  return mlir::LLVM::InsertValueOp::create(
    builder, loc, gostrValue, lengthValue, ArrayRef<int64_t>{ 1 });
}

Value createSliceValue(
  mlir::OpBuilder& builder,
  ModuleOp module,
  const mlir::go::LLVMTypeConverter& converter,
  StringRef name,
  Type elementType,
  size_t length,
  const std::function<SmallVector<Value>(OpBuilder&)>& valueGeneratorFn,
  const mlir::Location& loc,
  mlir::LLVM::GlobalOp* outArrGlobal = nullptr)
{
  // Type data never grows its lists, so they are runtime._list values: a
  // pointer and a length, without a slice's capacity.
  const auto goSliceType = converter.convertType(converter.lookupRuntimeType("list"));
  const std::string arrSymbol = "slice_arr_" + name.str() + "_" +
    std::to_string(stableTypeHash(elementType));

  // Create the global array value.
  const auto arrayType = mlir::LLVM::LLVMArrayType::get(elementType, length);
  const auto arrGlobalOp = createGlobal(
    builder,
    module,
    converter,
    arrayType,
    arrSymbol,
    loc,
    [&](OpBuilder& builder)
    {
      const auto values = valueGeneratorFn(builder);
      Value arrValue = mlir::LLVM::ZeroOp::create(builder, loc, arrayType);
      for (size_t i = 0; i < length; i++)
      {
        arrValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, arrValue, values[i], ArrayRef<int64_t>{ static_cast<int64_t>(i) });
      }
      mlir::LLVM::ReturnOp::create(builder, loc, arrValue);
    });
  if (outArrGlobal)
    *outArrGlobal = arrGlobalOp;

  // Create the Go slice value.
  Value goSliceValue = mlir::LLVM::ZeroOp::create(builder, loc, goSliceType);

  // Insert the address of the backing array for the slice.
  Value arrValue = mlir::LLVM::AddressOfOp::create(builder, loc, arrGlobalOp);
  goSliceValue =
    mlir::LLVM::InsertValueOp::create(builder, loc, goSliceValue, arrValue, ArrayRef<int64_t>{ 0 });

  // Insert the length.
  Value lengthValue = mlir::LLVM::ConstantOp::create(builder, loc, builder.getI32Type(), length);
  goSliceValue = mlir::LLVM::InsertValueOp::create(
    builder, loc, goSliceValue, lengthValue, ArrayRef<int64_t>{ 1 });
  return goSliceValue;
}

mlir::LLVM::GlobalOp createSignatureDataGlobal(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const mlir::Location& loc,
  const mlir::go::FunctionType type,
  const mlir::go::LLVMTypeConverter& converter)
{
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());

  // Create the chan type data.
  const auto symbol = typeInfoSymbol(type, "signature");
  if (auto globalOp = converter.lookupLLVMGlobal(symbol))
  {
    return globalOp;
  }

  const auto dataType = converter.convertType(converter.lookupRuntimeType("signatureTypeData"));
  return createGlobal(
    builder,
    module,
    converter,
    dataType,
    symbol,
    loc,
    [&](OpBuilder& builder)
    {
      // Create func data value.
      Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, dataType);

      // Insert the receiver type data if present.
      if (const auto receiverType = type.getReceiver())
      {
        auto receiverTypeDataGlobalOp =
          createTypeInfo(builder, module, loc, receiverType, converter);
        Value receiverTypeDataValue =
          mlir::LLVM::AddressOfOp::create(builder, loc, receiverTypeDataGlobalOp);
        dataValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, dataValue, receiverTypeDataValue, ArrayRef<int64_t>{ 0 });
      }

      const uint64_t numInputs = type.getNumInputs();
      auto inputGeneratorFn = [&](OpBuilder& builder)
      {
        SmallVector<Value> inputTypeDataValues;
        inputTypeDataValues.reserve(numInputs);
        for (size_t i = 0; i < type.getNumInputs(); i++)
        {
          // Create the type info for the input type.
          auto inputTypeInfoGlobalOp =
            createTypeInfo(builder, module, loc, type.getInput(i), converter);

          // Get the address of the input type info.
          Value inputTypeInfoValue =
            mlir::LLVM::AddressOfOp::create(builder, loc, inputTypeInfoGlobalOp);
          inputTypeDataValues.push_back(inputTypeInfoValue);
        }
        return inputTypeDataValues;
      };

      // Insert the slice value for the inputs type data.
      Value inputsSliceValue = createSliceValue(
        builder, module, converter, symbol + "_inputs", ptrType, numInputs, inputGeneratorFn, loc);
      dataValue = mlir::LLVM::InsertValueOp::create(
        builder, loc, dataValue, inputsSliceValue, ArrayRef<int64_t>{ 1 });

      auto resultGeneratorFn = [&](OpBuilder& builder)
      {
        SmallVector<Value> resultTypeDataValues;
        resultTypeDataValues.reserve(type.getNumResults());
        for (size_t i = 0; i < type.getNumResults(); i++)
        {
          // Create the type info for the result type.
          auto resultTypeInfoGlobalOp =
            createTypeInfo(builder, module, loc, type.getResult(i), converter);

          // Get the address of the result type info.
          Value resultTypeInfoValue =
            mlir::LLVM::AddressOfOp::create(builder, loc, resultTypeInfoGlobalOp);
          resultTypeDataValues.push_back(resultTypeInfoValue);
        }
        return resultTypeDataValues;
      };

      // Insert the slice value for the results type data.
      Value resultsSliceValue = createSliceValue(
        builder,
        module,
        converter,
        symbol + "_results",
        ptrType,
        type.getNumResults(),
        resultGeneratorFn,
        loc);
      dataValue = mlir::LLVM::InsertValueOp::create(
        builder, loc, dataValue, resultsSliceValue, ArrayRef<int64_t>{ 2 });

      // Yield the function type data.
      mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
    });
}

mlir::LLVM::GlobalOp createTypeInfo(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const mlir::Location& loc,
  const mlir::Type T,
  const mlir::go::LLVMTypeConverter& converter)
{
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  const auto i8Type = builder.getI8Type();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto infoType = converter.convertType(converter.lookupRuntimeType("type"));
  const auto uintptrType = builder.getIntegerType(converter.getPointerBitwidth());

  // Look up type info in module first.
  const auto infoSymbol = typeInfoSymbol(T);
  if (auto globalOp = converter.lookupLLVMGlobal(infoSymbol))
  {
    return globalOp;
  }

  // Create the global for this type earlier to prevent infinite recursion when generating type
  // information for types.
  createUninitializedGlobal(builder, module, converter, infoType, infoSymbol, loc);

  // Generate the type information.
  StringRef typeName;
  auto dataGlobalOp =
    TypeSwitch<Type, ::mlir::LLVM::GlobalOp>(T)
      .Case<ArrayType>(
        [&](ArrayType type)
        {
          // Create the element type data.
          auto elementTypeDataGlobalOp =
            createTypeInfo(builder, module, loc, type.getElementType(), converter);

          // Create the array type data.
          const auto symbol = typeInfoSymbol(type, "array");
          const auto arrayTypeDataType =
            converter.convertType(converter.lookupRuntimeType("arrayTypeData"));
          return createGlobal(
            builder,
            module,
            converter,
            arrayTypeDataType,
            symbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Create the array type data value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, arrayTypeDataType);

              // Insert the length value.
              Value lengthValue = mlir::LLVM::ConstantOp::create(
                builder, loc, uintptrType, type.getLength());
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, lengthValue, ArrayRef<int64_t>{ 0 });

              // Insert the element type data pointer value.
              Value elementTypeDataValue =
                mlir::LLVM::AddressOfOp::create(builder, loc, elementTypeDataGlobalOp);
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, elementTypeDataValue, ArrayRef<int64_t>{ 1 });

              // Yield the array type data value.
              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
        })
      .Case<ChanType>(
        [&](ChanType type)
        {
          // Create the element type data.
          auto elementTypeDataGlobalOp =
            createTypeInfo(builder, module, loc, type.getElementType(), converter);

          // Create the chan type data.
          const auto symbol = typeInfoSymbol(type, "chan");
          const auto chanTypeDataType =
            converter.convertType(converter.lookupRuntimeType("channelTypeData"));
          return createGlobal(
            builder,
            module,
            converter,
            chanTypeDataType,
            symbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Create the chan type data value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, chanTypeDataType);

              // Insert the element type data value.
              Value elementTypeDataValue =
                mlir::LLVM::AddressOfOp::create(builder, loc, elementTypeDataGlobalOp);
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, elementTypeDataValue, ArrayRef<int64_t>{ 0 });

              // Insert the direction value.
              Value directionVal = mlir::LLVM::ConstantOp::create(
                builder, loc, builder.getI8Type(), static_cast<uint64_t>(type.getDirection()));
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, directionVal, ArrayRef<int64_t>{ 1 });

              // Yield the chan type data value.
              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
        })
      .Case([&](mlir::go::FunctionType type)
            { return createSignatureDataGlobal(builder, module, loc, type, converter); })
      .Case<InterfaceType>(
        [&](InterfaceType type)
        {
          const auto methods = type.getMethods();
          const auto symbol = typeInfoSymbol(type, "interface");
          const auto interfaceDataType =
            converter.convertType(converter.lookupRuntimeType("interfaceData"));
          const auto interfaceMethodDataType =
            converter.convertType(converter.lookupRuntimeType("interfaceMethodData"));

          // Assign dense 16-bit IDs, pre-create signature globals, and sort
          // ascending by (id, name) using the canonical interface slot ordering.
          const auto sortedMethods = getSortedInterfaceMethods(type, converter);
          SmallVector<mlir::LLVM::GlobalOp> sigGlobals;
          sigGlobals.reserve(sortedMethods.size());
          for (const auto& m : sortedMethods)
          {
            sigGlobals.push_back(
              createSignatureDataGlobal(builder, module, loc, m.signature, converter));
          }

          auto ifaceGlobal = createGlobal(
            builder,
            module,
            converter,
            interfaceDataType,
            symbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Create the interface data value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, interfaceDataType);

              if (!sortedMethods.empty())
              {
                mlir::LLVM::GlobalOp methodsArrGlobal;
                Value interfaceMethodsDataSliceValue = createSliceValue(
                  builder,
                  module,
                  converter,
                  symbol + "_interface_methods",
                  interfaceMethodDataType,
                  sortedMethods.size(),
                  [&](OpBuilder& builder)
                  {
                    SmallVector<Value> values;
                    values.reserve(sortedMethods.size());
                    for (size_t i = 0; i < sortedMethods.size(); ++i)
                    {
                      const auto& m = sortedMethods[i];
                      Value entry = mlir::LLVM::ZeroOp::create(builder, loc, interfaceMethodDataType);

                      // Field 0: dense uint16 method id.
                      Value methodIdValue = mlir::LLVM::ConstantOp::create(
                        builder, loc, builder.getI16Type(), builder.getI16IntegerAttr(m.id));
                      entry = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entry, methodIdValue, ArrayRef<int64_t>{ 0 });

                      // Field 1: signature *_signatureTypeData.
                      Value methodSignatureDataValue =
                        mlir::LLVM::AddressOfOp::create(builder, loc, sigGlobals[i]);
                      entry = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entry, methodSignatureDataValue, ArrayRef<int64_t>{ 1 });

                      // Field 2: name string.
                      Value methodNameStrValue =
                        createGoStringValue(builder, module, converter, m.name, loc);
                      entry = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entry, methodNameStrValue, ArrayRef<int64_t>{ 2 });

                      values.push_back(entry);
                    }
                    return values;
                  },
                  loc,
                  &methodsArrGlobal);
                if (methodsArrGlobal)
                {
                  methodsArrGlobal->setAttr(
                    kInterfaceMethodsRecordAttrName, builder.getUnitAttr());
                }
                dataValue = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dataValue, interfaceMethodsDataSliceValue, ArrayRef<int64_t>{ 0 });
              }

              // Yield the interface data value.
              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
          ifaceGlobal->setAttr(kInterfaceDataAttrName, builder.getUnitAttr());
          return ifaceGlobal;
        })
      .Case<NamedType>(
        [&](NamedType type)
        {
          typeName = type.getName().getValue();
          const auto namedTypeDataSymbol = typeInfoSymbol(T, typeName.str());
          const auto underlyingType = type.getUnderlying();
          const auto methodSymbols = type.getMethods();

          // Create the type data for the named type's underlying type.
          auto underlyingTypeDataGlobalOp =
            createTypeInfo(builder, module, loc, underlyingType, converter);

          const auto methodDispatchType =
            converter.convertType(converter.lookupRuntimeType("methodDispatch"));
          const auto methodMetaType =
            converter.convertType(converter.lookupRuntimeType("methodMeta"));

          const bool isDirectScalar = isDirectIfaceScalar(type, converter.getPointerBitwidth());

          // Collect all surviving methods, assign dense 16-bit IDs, pre-create
          // signature globals and value-receiver thunks, and sort ascending by id.
          struct NamedMethodEntry
          {
            uint16_t id;
            bool hasPointerReceiver;
            std::string methodName;
            std::string funcPtrSymbol;
            std::string directFuncPtrSymbol;
            mlir::LLVM::GlobalOp sigGlobal;
          };
          bool hasAnyDirectThunk = false;
          SmallVector<NamedMethodEntry> entries;
          entries.reserve(methodSymbols.size());
          for (const auto& methodSymbol : methodSymbols)
          {
            const auto funcSymbol = cast<mlir::FlatSymbolRefAttr>(methodSymbol);

            const CachedFuncMetadata* funcMeta =
              converter.lookupFuncMetadata(funcSymbol.getValue());

            // For generic type instances, the method symbol references the uninstantiated
            // generic name, but the compiled function has an $instance_N suffix.
            // Search for the matching instance by checking receiver type.
            std::string resolvedFuncSymbol = funcSymbol.getValue().str();
            if (!funcMeta)
            {
              if (const auto* instances = converter.lookupGenericInstances(funcSymbol.getValue()))
              {
                for (const auto& [instanceSymbol, candidateMeta] : *instances)
                {
                  if (auto candidateFnT = candidateMeta.originalType)
                  {
                    if (candidateFnT.hasReceiver())
                    {
                      auto recvType = candidateFnT.getReceiver();
                      if (auto ptrT = dyn_cast<PointerType>(recvType))
                        if (ptrT.getElementType().has_value())
                          recvType = *ptrT.getElementType();
                      if (recvType == type)
                      {
                        funcMeta = &candidateMeta;
                        resolvedFuncSymbol = instanceSymbol;
                        break;
                      }
                    }
                  }
                }
              }
            }

            // Note: It is possible for some method functions to be dropped if there is no usage of
            // them. Do not generate information for these.
            if (!funcMeta)
            {
              continue;
            }

            mlir::go::FunctionType fnT = funcMeta->goFuncType;
            assert(fnT && "function type is unknown");

            // Compute the dense ID for the type method. Prefer promotedFrom > methodId > suffix.
            StringRef methodName;
            if (funcMeta->promotedFrom)
            {
              methodName = funcMeta->promotedFrom.getValue();
            }
            else if (funcMeta->methodId)
            {
              methodName = funcMeta->methodId.getValue();
            }
            else
            {
              methodName = funcSymbol.getValue();
              methodName = methodName.substr(methodName.find_last_of(".") + 1);
            }
            const uint16_t methodID =
              converter.getOrAssignMethodID(methodName, fnT.getInputs(), fnT.getResults());

            auto signatureTypeDataGlobalOp = createSignatureDataGlobal(
              builder, module, loc, fnT.clone(fnT.getInputs(), fnT.getResults()), converter);
            const bool hasPointerReceiver =
              fnT.hasReceiver() && mlir::go::isa<mlir::go::PointerType>(fnT.getReceiver());

            std::string funcPtrSymbolStr = resolvedFuncSymbol;
            std::string directFuncPtrSymbolStr;

            const bool hasValueReceiver = !funcMeta->promotedFrom &&
              fnT.hasReceiver() && !mlir::go::isa<mlir::go::PointerType>(fnT.getReceiver());
            const bool needsPromotedNilCheck =
              static_cast<bool>(funcMeta->promotedFrom) && !hasPointerReceiver &&
              !isFreestanding(module);

            auto emitPanicMemCheck = [&](OpBuilder& b, Location thunkLoc, Value recvPtr)
            {
              if (isFreestanding(module))
                return;

              const std::string panicMemSym = "runtime.panicmem";
              const auto voidType = mlir::LLVM::LLVMVoidType::get(b.getContext());
              const auto panicFnType = mlir::LLVM::LLVMFunctionType::get(voidType, {});
              if (!converter.hasSymbol(panicMemSym))
              {
                OpBuilder::InsertionGuard modGuard(b);
                b.setInsertionPointToStart(module.getBody());
                mlir::LLVM::LLVMFuncOp::create(
                  b, b.getUnknownLoc(), panicMemSym, panicFnType, mlir::LLVM::Linkage::External);
                converter.registerSymbol(panicMemSym);
              }

              Region* parentRegion = b.getInsertionBlock()->getParent();
              Block* panicBlock = b.createBlock(parentRegion);
              Block* okBlock = b.createBlock(parentRegion);
              b.setInsertionPointToEnd(&parentRegion->front());

              Value nullPtr = mlir::LLVM::ZeroOp::create(b, thunkLoc, ptrType);
              Value isNull = mlir::LLVM::ICmpOp::create(
                b, thunkLoc, mlir::LLVM::ICmpPredicate::eq, recvPtr, nullPtr);
              mlir::LLVM::CondBrOp::create(b, thunkLoc, isNull, panicBlock, okBlock);

              b.setInsertionPointToStart(panicBlock);
              auto panicCall = mlir::LLVM::CallOp::create(
                b,
                thunkLoc,
                panicFnType,
                FlatSymbolRefAttr::get(b.getContext(), panicMemSym),
                ValueRange{});
              panicCall.getProperties().operandSegmentSizes = { { 0, 0 } };
              panicCall.getProperties().op_bundle_sizes = b.getDenseI32ArrayAttr({});
              mlir::LLVM::UnreachableOp::create(b, thunkLoc);

              b.setInsertionPointToStart(okBlock);
            };

            if (hasValueReceiver)
            {
              const std::string wrapperName = "__iface_thunk." + resolvedFuncSymbol;

              // Only create the wrapper if it doesn't already exist.
              if (!converter.hasSymbol(wrapperName))
              {
                const mlir::LLVM::LLVMFunctionType llvmFuncType = funcMeta->llvmFuncType;

                if (llvmFuncType && llvmFuncType.getNumParams() > 0)
                {
                  const auto receiverLLVMType = llvmFuncType.getParams()[0];

                  SmallVector<mlir::Type> wrapperParams;
                  wrapperParams.push_back(ptrType);
                  for (size_t i = 1; i < llvmFuncType.getNumParams(); i++)
                    wrapperParams.push_back(llvmFuncType.getParams()[i]);

                  auto wrapperFnType =
                    mlir::LLVM::LLVMFunctionType::get(llvmFuncType.getReturnType(), wrapperParams);

                  // Create the wrapper function. Use an unknown location so the
                  // synthetic thunk never inherits a caller op's DIScopeAttr.
                  mlir::OpBuilder::InsertionGuard wrapperGuard(builder);
                  builder.setInsertionPointToEnd(module.getBody());
                  const mlir::Location thunkLoc = builder.getUnknownLoc();

                  auto wrapperOp =
                    mlir::LLVM::LLVMFuncOp::create(builder, thunkLoc, wrapperName, wrapperFnType);
                  wrapperOp.setLinkage(mlir::LLVM::Linkage::Private);
                  converter.registerSymbol(wrapperName);

                  auto* entry = wrapperOp.addEntryBlock(builder);
                  builder.setInsertionPointToStart(entry);

                  Value recvPtr = entry->getArgument(0);
                  emitPanicMemCheck(builder, thunkLoc, recvPtr);
                  Value loadedRecv =
                    mlir::LLVM::LoadOp::create(builder, thunkLoc, receiverLLVMType, recvPtr);

                  SmallVector<Value> callArgs;
                  callArgs.push_back(loadedRecv);
                  for (size_t i = 1; i < entry->getNumArguments(); i++)
                    callArgs.push_back(entry->getArgument(i));

                  auto callOp = mlir::LLVM::CallOp::create(
                    builder,
                    thunkLoc,
                    llvmFuncType,
                    FlatSymbolRefAttr::get(builder.getContext(), resolvedFuncSymbol),
                    callArgs);
                  callOp.setTailCallKind(mlir::LLVM::tailcallkind::TailCallKind::Tail);
                  callOp.getProperties().operandSegmentSizes = {
                    { static_cast<int32_t>(callArgs.size()), 0 }
                  };
                  callOp.getProperties().op_bundle_sizes = builder.getDenseI32ArrayAttr({});

                  if (mlir::isa<mlir::LLVM::LLVMVoidType>(llvmFuncType.getReturnType()))
                  {
                    mlir::LLVM::ReturnOp::create(builder, thunkLoc, ValueRange{});
                  }
                  else
                  {
                    mlir::LLVM::ReturnOp::create(builder, thunkLoc, callOp->getResults());
                  }

                  funcPtrSymbolStr = wrapperName;
                }
              }
              else
              {
                funcPtrSymbolStr = wrapperName;
              }

              // For direct-in-word scalar types (e.g. `type ErrCode int`), non-pointer
              // interface values carry the scalar directly in the receiver word rather
              // than a pointer to memory. Emit a zero-frame direct-unboxing tail-call
              // thunk (no nil-check, no load) for the value-type dispatch table.
              if (isDirectScalar)
              {
                const std::string directWrapperName = "__iface_direct_thunk." + resolvedFuncSymbol;
                if (!converter.hasSymbol(directWrapperName))
                {
                  const mlir::LLVM::LLVMFunctionType llvmFuncType = funcMeta->llvmFuncType;
                  if (llvmFuncType && llvmFuncType.getNumParams() > 0)
                  {
                    const auto receiverLLVMType = llvmFuncType.getParams()[0];

                    SmallVector<mlir::Type> wrapperParams;
                    wrapperParams.push_back(ptrType);
                    for (size_t i = 1; i < llvmFuncType.getNumParams(); i++)
                      wrapperParams.push_back(llvmFuncType.getParams()[i]);

                    auto wrapperFnType = mlir::LLVM::LLVMFunctionType::get(
                      llvmFuncType.getReturnType(), wrapperParams);

                    mlir::OpBuilder::InsertionGuard wrapperGuard(builder);
                    builder.setInsertionPointToEnd(module.getBody());
                    const mlir::Location thunkLoc = builder.getUnknownLoc();

                    auto wrapperOp = mlir::LLVM::LLVMFuncOp::create(
                      builder, thunkLoc, directWrapperName, wrapperFnType);
                    wrapperOp.setLinkage(mlir::LLVM::Linkage::Private);
                    converter.registerSymbol(directWrapperName);

                    auto* entry = wrapperOp.addEntryBlock(builder);
                    builder.setInsertionPointToStart(entry);

                    Value rawWord = entry->getArgument(0);
                    Value unpackedRecv;
                    if (mlir::isa<mlir::IntegerType>(receiverLLVMType))
                    {
                      unpackedRecv =
                        mlir::LLVM::PtrToIntOp::create(builder, thunkLoc, receiverLLVMType, rawWord);
                    }
                    else if (auto floatT = mlir::dyn_cast<mlir::FloatType>(receiverLLVMType))
                    {
                      const auto intSameWidth = builder.getIntegerType(floatT.getWidth());
                      Value bits =
                        mlir::LLVM::PtrToIntOp::create(builder, thunkLoc, intSameWidth, rawWord);
                      unpackedRecv =
                        mlir::LLVM::BitcastOp::create(builder, thunkLoc, floatT, bits);
                    }
                    else
                    {
                      unpackedRecv =
                        mlir::LLVM::LoadOp::create(builder, thunkLoc, receiverLLVMType, rawWord);
                    }

                    SmallVector<Value> callArgs;
                    callArgs.push_back(unpackedRecv);
                    for (size_t i = 1; i < entry->getNumArguments(); i++)
                      callArgs.push_back(entry->getArgument(i));

                    auto callOp = mlir::LLVM::CallOp::create(
                      builder,
                      thunkLoc,
                      llvmFuncType,
                      FlatSymbolRefAttr::get(builder.getContext(), resolvedFuncSymbol),
                      callArgs);
                    callOp.setTailCallKind(mlir::LLVM::tailcallkind::TailCallKind::Tail);
                    callOp.getProperties().operandSegmentSizes = {
                      { static_cast<int32_t>(callArgs.size()), 0 }
                    };
                    callOp.getProperties().op_bundle_sizes = builder.getDenseI32ArrayAttr({});

                    if (mlir::isa<mlir::LLVM::LLVMVoidType>(llvmFuncType.getReturnType()))
                    {
                      mlir::LLVM::ReturnOp::create(builder, thunkLoc, ValueRange{});
                    }
                    else
                    {
                      mlir::LLVM::ReturnOp::create(builder, thunkLoc, callOp->getResults());
                    }

                    directFuncPtrSymbolStr = directWrapperName;
                    hasAnyDirectThunk = true;
                  }
                }
                else
                {
                  directFuncPtrSymbolStr = directWrapperName;
                  hasAnyDirectThunk = true;
                }
              }
            }
            else if (needsPromotedNilCheck)
            {
              // Promoted value-receiver method trampoline takes *Outer directly;
              // guard against (*Outer)(nil) via a zero-frame tail-call thunk so
              // O(1) itab slot dispatch stays pure.
              const std::string wrapperName = "__iface_ptr_nilcheck." + resolvedFuncSymbol;
              if (!converter.hasSymbol(wrapperName))
              {
                const mlir::LLVM::LLVMFunctionType llvmFuncType = funcMeta->llvmFuncType;
                if (llvmFuncType && llvmFuncType.getNumParams() > 0)
                {
                  mlir::OpBuilder::InsertionGuard wrapperGuard(builder);
                  builder.setInsertionPointToEnd(module.getBody());
                  const mlir::Location thunkLoc = builder.getUnknownLoc();

                  auto wrapperOp =
                    mlir::LLVM::LLVMFuncOp::create(builder, thunkLoc, wrapperName, llvmFuncType);
                  wrapperOp.setLinkage(mlir::LLVM::Linkage::Private);
                  converter.registerSymbol(wrapperName);

                  auto* entry = wrapperOp.addEntryBlock(builder);
                  builder.setInsertionPointToStart(entry);

                  emitPanicMemCheck(builder, thunkLoc, entry->getArgument(0));

                  SmallVector<Value> callArgs(entry->getArguments().begin(), entry->getArguments().end());
                  auto callOp = mlir::LLVM::CallOp::create(
                    builder,
                    thunkLoc,
                    llvmFuncType,
                    FlatSymbolRefAttr::get(builder.getContext(), resolvedFuncSymbol),
                    callArgs);
                  callOp.setTailCallKind(mlir::LLVM::tailcallkind::TailCallKind::Tail);
                  callOp.getProperties().operandSegmentSizes = {
                    { static_cast<int32_t>(callArgs.size()), 0 }
                  };
                  callOp.getProperties().op_bundle_sizes = builder.getDenseI32ArrayAttr({});

                  if (mlir::isa<mlir::LLVM::LLVMVoidType>(llvmFuncType.getReturnType()))
                  {
                    mlir::LLVM::ReturnOp::create(builder, thunkLoc, ValueRange{});
                  }
                  else
                  {
                    mlir::LLVM::ReturnOp::create(builder, thunkLoc, callOp->getResults());
                  }

                  funcPtrSymbolStr = wrapperName;
                }
              }
              else
              {
                funcPtrSymbolStr = wrapperName;
              }
            }

            entries.push_back(NamedMethodEntry{
              methodID,
              hasPointerReceiver,
              methodName.str(),
              std::move(funcPtrSymbolStr),
              std::move(directFuncPtrSymbolStr),
              signatureTypeDataGlobalOp,
            });
          }

          std::sort(
            entries.begin(),
            entries.end(),
            [](const NamedMethodEntry& a, const NamedMethodEntry& b)
            { return a.id < b.id || (a.id == b.id && a.methodName < b.methodName); });

          const auto namedTypeDataType =
            converter.convertType(converter.lookupRuntimeType("namedTypeData"));
          auto namedGlobal = createGlobal(
            builder,
            module,
            converter,
            namedTypeDataType,
            namedTypeDataSymbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Create the data value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, namedTypeDataType);

              // Field 0: underlyingType *_type.
              Value underlyingTypeDataValue =
                mlir::LLVM::AddressOfOp::create(builder, loc, underlyingTypeDataGlobalOp);
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, underlyingTypeDataValue, ArrayRef<int64_t>{ 0 });

              if (!entries.empty())
              {
                // Emit hot contiguous sorted [M x %_methodDispatch] array.
                const auto dispatchArrayType =
                  mlir::LLVM::LLVMArrayType::get(methodDispatchType, entries.size());
                const std::string dispatchArrSymbol = "slice_arr_" + namedTypeDataSymbol +
                  "_dispatch_" + std::to_string(stableTypeHash(methodDispatchType));
                auto dispatchArrGlobalOp = createGlobal(
                  builder,
                  module,
                  converter,
                  dispatchArrayType,
                  dispatchArrSymbol,
                  loc,
                  [&](OpBuilder& builder)
                  {
                    Value arrValue = mlir::LLVM::ZeroOp::create(builder, loc, dispatchArrayType);
                    for (size_t i = 0; i < entries.size(); ++i)
                    {
                      const auto& e = entries[i];
                      Value entryVal = mlir::LLVM::ZeroOp::create(builder, loc, methodDispatchType);

                      // Field 0: dense uint16 id.
                      Value idVal = mlir::LLVM::ConstantOp::create(
                        builder, loc, builder.getI16Type(), builder.getI16IntegerAttr(e.id));
                      entryVal = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entryVal, idVal, ArrayRef<int64_t>{ 0 });

                      // Field 1: uint16 flags (bit 0 = pointerReceiver).
                      Value flagsVal = mlir::LLVM::ConstantOp::create(
                        builder,
                        loc,
                        builder.getI16Type(),
                        builder.getI16IntegerAttr(e.hasPointerReceiver ? 1 : 0));
                      entryVal = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entryVal, flagsVal, ArrayRef<int64_t>{ 1 });

                      // Field 2: funcPtr unsafe.Pointer.
                      Value funcPtrVal = mlir::LLVM::AddressOfOp::create(
                        builder,
                        loc,
                        ptrType,
                        FlatSymbolRefAttr::get(builder.getContext(), e.funcPtrSymbol));
                      entryVal = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entryVal, funcPtrVal, ArrayRef<int64_t>{ 2 });

                      arrValue = mlir::LLVM::InsertValueOp::create(
                        builder, loc, arrValue, entryVal, ArrayRef<int64_t>{ static_cast<int64_t>(i) });
                    }
                    mlir::LLVM::ReturnOp::create(builder, loc, arrValue);
                  });

                SmallVector<StringRef> methodNames;
                methodNames.reserve(entries.size());
                for (const auto& e : entries)
                  methodNames.push_back(e.methodName);
                dispatchArrGlobalOp->setAttr(
                  kMethodRecordAttrName, builder.getStrArrayAttr(methodNames));

                // Field 1: dispatchList _list { ptr, len }.
                const auto goListType = mlir::cast<mlir::LLVM::LLVMStructType>(
                  converter.convertType(converter.lookupRuntimeType("list")));
                Value dispatchListVal = mlir::LLVM::ZeroOp::create(builder, loc, goListType);
                Value dispatchArrAddr =
                  mlir::LLVM::AddressOfOp::create(builder, loc, dispatchArrGlobalOp);
                dispatchListVal = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dispatchListVal, dispatchArrAddr, ArrayRef<int64_t>{ 0 });
                Value lenVal = mlir::LLVM::ConstantOp::create(
                  builder,
                  loc,
                  goListType.getBody()[1],
                  builder.getIntegerAttr(goListType.getBody()[1], static_cast<int64_t>(entries.size())));
                dispatchListVal = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dispatchListVal, lenVal, ArrayRef<int64_t>{ 1 });
                dataValue = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dataValue, dispatchListVal, ArrayRef<int64_t>{ 1 });

                // Emit cold parallel [M x %_methodMeta] array.
                const auto metaArrayType =
                  mlir::LLVM::LLVMArrayType::get(methodMetaType, entries.size());
                const std::string metaArrSymbol = "slice_arr_" + namedTypeDataSymbol + "_meta_" +
                  std::to_string(stableTypeHash(methodMetaType));
                auto metaArrGlobalOp = createGlobal(
                  builder,
                  module,
                  converter,
                  metaArrayType,
                  metaArrSymbol,
                  loc,
                  [&](OpBuilder& builder)
                  {
                    Value arrValue = mlir::LLVM::ZeroOp::create(builder, loc, metaArrayType);
                    for (size_t i = 0; i < entries.size(); ++i)
                    {
                      const auto& e = entries[i];
                      Value entryVal = mlir::LLVM::ZeroOp::create(builder, loc, methodMetaType);

                      // Field 0: sig *_signatureTypeData.
                      Value sigVal = mlir::LLVM::AddressOfOp::create(builder, loc, e.sigGlobal);
                      entryVal = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entryVal, sigVal, ArrayRef<int64_t>{ 0 });

                      // Field 1: name string.
                      Value nameVal =
                        createGoStringValue(builder, module, converter, e.methodName, loc);
                      entryVal = mlir::LLVM::InsertValueOp::create(
                        builder, loc, entryVal, nameVal, ArrayRef<int64_t>{ 1 });

                      arrValue = mlir::LLVM::InsertValueOp::create(
                        builder, loc, arrValue, entryVal, ArrayRef<int64_t>{ static_cast<int64_t>(i) });
                    }
                    mlir::LLVM::ReturnOp::create(builder, loc, arrValue);
                  });

                // Field 2: metaData unsafe.Pointer.
                Value metaArrAddr = mlir::LLVM::AddressOfOp::create(builder, loc, metaArrGlobalOp);
                dataValue = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dataValue, metaArrAddr, ArrayRef<int64_t>{ 2 });

                // Field 3: directDispatchData unsafe.Pointer (only emitted for direct-in-word
                // scalar named types with value-receiver methods).
                if (isDirectScalar && hasAnyDirectThunk)
                {
                  const std::string directDispatchArrSymbol = "slice_arr_" + namedTypeDataSymbol +
                    "_direct_dispatch_" + std::to_string(stableTypeHash(methodDispatchType));
                  auto directDispatchArrGlobalOp = createGlobal(
                    builder,
                    module,
                    converter,
                    dispatchArrayType,
                    directDispatchArrSymbol,
                    loc,
                    [&](OpBuilder& builder)
                    {
                      Value arrValue = mlir::LLVM::ZeroOp::create(builder, loc, dispatchArrayType);
                      for (size_t i = 0; i < entries.size(); ++i)
                      {
                        const auto& e = entries[i];
                        Value entryVal = mlir::LLVM::ZeroOp::create(builder, loc, methodDispatchType);

                        Value idVal = mlir::LLVM::ConstantOp::create(
                          builder, loc, builder.getI16Type(), builder.getI16IntegerAttr(e.id));
                        entryVal = mlir::LLVM::InsertValueOp::create(
                          builder, loc, entryVal, idVal, ArrayRef<int64_t>{ 0 });

                        Value flagsVal = mlir::LLVM::ConstantOp::create(
                          builder,
                          loc,
                          builder.getI16Type(),
                          builder.getI16IntegerAttr(e.hasPointerReceiver ? 1 : 0));
                        entryVal = mlir::LLVM::InsertValueOp::create(
                          builder, loc, entryVal, flagsVal, ArrayRef<int64_t>{ 1 });

                        if (!e.directFuncPtrSymbol.empty())
                        {
                          Value funcPtrVal = mlir::LLVM::AddressOfOp::create(
                            builder,
                            loc,
                            ptrType,
                            FlatSymbolRefAttr::get(builder.getContext(), e.directFuncPtrSymbol));
                          entryVal = mlir::LLVM::InsertValueOp::create(
                            builder, loc, entryVal, funcPtrVal, ArrayRef<int64_t>{ 2 });
                        }

                        arrValue = mlir::LLVM::InsertValueOp::create(
                          builder,
                          loc,
                          arrValue,
                          entryVal,
                          ArrayRef<int64_t>{ static_cast<int64_t>(i) });
                      }
                      mlir::LLVM::ReturnOp::create(builder, loc, arrValue);
                    });

                  directDispatchArrGlobalOp->setAttr(
                    kMethodRecordAttrName, builder.getStrArrayAttr(methodNames));

                  Value directDispatchAddr =
                    mlir::LLVM::AddressOfOp::create(builder, loc, directDispatchArrGlobalOp);
                  dataValue = mlir::LLVM::InsertValueOp::create(
                    builder, loc, dataValue, directDispatchAddr, ArrayRef<int64_t>{ 3 });
                }
              }

              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
          namedGlobal->setAttr(kNamedTypeDataAttrName, builder.getUnitAttr());
          return namedGlobal;
        })
      .Case<MapType>(
        [&](MapType type)
        {
          // Create the key type data.
          auto keyTypeDataGlobalOp =
            createTypeInfo(builder, module, loc, type.getKeyType(), converter);

          // Create the element type data.
          auto elementTypeDataGlobalOp =
            createTypeInfo(builder, module, loc, type.getValueType(), converter);

          // Create the map type data.
          const auto symbol = typeInfoSymbol(type, "map");
          const auto mapTypeDataType =
            converter.convertType(converter.lookupRuntimeType("mapTypeData"));
          return createGlobal(
            builder,
            module,
            converter,
            mapTypeDataType,
            symbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Create the map type date value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, mapTypeDataType);

              // Insert the key type data pointer value.
              Value keyTypeDataValue =
                mlir::LLVM::AddressOfOp::create(builder, loc, keyTypeDataGlobalOp);
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, keyTypeDataValue, ArrayRef<int64_t>{ 0 });

              // Insert the element type data pointer value.
              Value elementTypeDataValue =
                mlir::LLVM::AddressOfOp::create(builder, loc, elementTypeDataGlobalOp);
              dataValue = mlir::LLVM::InsertValueOp::create(
                builder, loc, dataValue, elementTypeDataValue, ArrayRef<int64_t>{ 1 });

              // Yield the map data value.
              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
        })
      .Case<GoStructType>(
        [&](GoStructType type)
        {
          const auto fields = type.getFields();
          const auto symbol = typeInfoSymbol(type, "struct");
          const auto structTypeDataType =
            converter.convertType(converter.lookupRuntimeType("structTypeData"));
          const auto structFieldDataType =
            converter.convertType(converter.lookupRuntimeType("structFieldData"));

          // Pre-create type info globals for each field's type (outside the
          // initializer callbacks to avoid ordering issues).
          const auto& dataLayout = converter.getMLIRDataLayout();
          SmallVector<mlir::LLVM::GlobalOp> fieldTypeInfoGlobals;
          SmallVector<uint64_t> fieldOffsets;
          fieldTypeInfoGlobals.reserve(fields.size());
          fieldOffsets.reserve(fields.size());
          for (size_t i = 0; i < fields.size(); i++)
          {
            auto [name, fieldType, tags] = fields[i];
            fieldTypeInfoGlobals.push_back(
              createTypeInfo(builder, module, loc, fieldType, converter));
            fieldOffsets.push_back(type.getFieldOffset(dataLayout, i));
          }

          // The front end encodes a field's tag as an optional \x01 (embedded),
          // an optional \x02<package>\x02 (unexported) and the struct tag. All
          // of a struct's unexported fields share its package, so the package
          // is stored once, in the struct, and each field's record holds one
          // string: its name, followed by \x00 and what remains of the tag
          // when anything does. A field from another package keeps its
          // \x02<package>\x02.
          StringRef structPkgPath;
          SmallVector<std::string> fieldNames;
          fieldNames.reserve(fields.size());
          for (const auto& field : fields)
          {
            StringRef tag = std::get<2>(field) ? std::get<2>(field).getValue() : StringRef();
            tag.consume_front("\x01");
            if (tag.starts_with("\x02"))
            {
              const StringRef pkgPath = tag.drop_front().take_until([](char c) { return c == 2; });
              if (structPkgPath.empty())
                structPkgPath = pkgPath;
            }
          }
          for (const auto& field : fields)
          {
            const StringAttr nameAttr = std::get<0>(field);
            std::string fieldName = nameAttr ? nameAttr.getValue().str() : std::string();
            StringRef tag = std::get<2>(field) ? std::get<2>(field).getValue() : StringRef();
            std::string rest;
            if (tag.consume_front("\x01"))
              rest += '\x01';
            if (tag.starts_with("\x02"))
            {
              const StringRef pkgPath = tag.drop_front().take_until([](char c) { return c == 2; });
              const StringRef encoded = tag.take_front(pkgPath.size() + 2);
              if (pkgPath != structPkgPath)
                rest += encoded.str();
              tag = tag.drop_front(encoded.size());
            }
            rest += tag.str();
            if (!rest.empty())
            {
              fieldName += '\0';
              fieldName += rest;
            }
            fieldNames.push_back(std::move(fieldName));
          }

          SmallVector<bool> blankFields;
          blankFields.reserve(fields.size());
          for (const auto& field : fields)
          {
            const StringAttr nameAttr = std::get<0>(field);
            blankFields.push_back(nameAttr && nameAttr.getValue() == "_");
          }

          auto structGlobal = createGlobal(
            builder,
            module,
            converter,
            structTypeDataType,
            symbol,
            loc,
            [&](OpBuilder& builder)
            {
              // Build the _structTypeData value.
              Value dataValue = mlir::LLVM::ZeroOp::create(builder, loc, structTypeDataType);

              if (!fields.empty())
              {
                // Create slice of _structFieldData values.
                mlir::LLVM::GlobalOp fieldsArrGlobal;
                Value fieldsSlice = createSliceValue(
                  builder,
                  module,
                  converter,
                  symbol + "_fields",
                  structFieldDataType,
                  fields.size(),
                  [&](OpBuilder& builder)
                  {
                    SmallVector<Value> values;
                    values.reserve(fields.size());
                    for (size_t i = 0; i < fields.size(); i++)
                    {

                      // Build a _structFieldData struct value inline.
                      Value fieldValue =
                        mlir::LLVM::ZeroOp::create(builder, loc, structFieldDataType);

                      // Insert dataType pointer (index 0).
                      Value typePtr =
                        mlir::LLVM::AddressOfOp::create(builder, loc, fieldTypeInfoGlobals[i]);
                      fieldValue = mlir::LLVM::InsertValueOp::create(
                        builder, loc, fieldValue, typePtr, ArrayRef<int64_t>{ 0 });

                      // Insert offset uintptr (index 1).
                      Value offsetValue =
                        mlir::LLVM::ConstantOp::create(builder, loc, uintptrType, fieldOffsets[i]);
                      fieldValue = mlir::LLVM::InsertValueOp::create(
                        builder, loc, fieldValue, offsetValue, ArrayRef<int64_t>{ 1 });

                      // Insert the name string, with the tag (index 2).
                      if (!fieldNames[i].empty())
                      {
                        Value nameValue =
                          createGoStringValue(builder, module, converter, fieldNames[i], loc);
                        fieldValue = mlir::LLVM::InsertValueOp::create(
                          builder, loc, fieldValue, nameValue, ArrayRef<int64_t>{ 2 });
                      }

                      values.push_back(fieldValue);
                    }
                    return values;
                  },
                  loc,
                  &fieldsArrGlobal);
                if (fieldsArrGlobal)
                {
                  fieldsArrGlobal->setAttr(
                    kStructFieldsBlankAttrName, builder.getDenseBoolArrayAttr(blankFields));
                }
                dataValue = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dataValue, fieldsSlice, ArrayRef<int64_t>{ 0 });
              }

              // Insert the package of the unexported fields (index 1).
              if (!structPkgPath.empty())
              {
                Value pkgPathValue =
                  createGoStringValue(builder, module, converter, structPkgPath, loc);
                dataValue = mlir::LLVM::InsertValueOp::create(
                  builder, loc, dataValue, pkgPathValue, ArrayRef<int64_t>{ 1 });
              }

              // Yield the struct type data value.
              mlir::LLVM::ReturnOp::create(builder, loc, dataValue);
            });
          structGlobal->setAttr(kStructTypeDataAttrName, builder.getUnitAttr());
          return structGlobal;
        })
      .Case<SliceType>(
        [&](SliceType type)
        { return createTypeInfo(builder, module, loc, type.getElementType(), converter); })
      .Case<PointerType>(
        [&](PointerType type)
        {
          if (type.getElementType())
          {
            return createTypeInfo(builder, module, loc, *type.getElementType(), converter);
          }
          return mlir::LLVM::GlobalOp();
        })
      .Default([&](Type) { return ::mlir::LLVM::GlobalOp(); });

  // Emit the type information in the module as a global.
  return createGlobal(
    builder,
    module,
    converter,
    infoType,
    infoSymbol,
    loc,
    [&](OpBuilder& builder)
    {
      // Create the initializer value for the resulting global.
      Value typeValue = mlir::LLVM::ZeroOp::create(builder, loc, infoType);

      // Insert the type kind value.
      const GoTypeId kind = GetGoTypeId(baseType(T));
      Value kindValue =
        mlir::LLVM::ConstantOp::create(builder, loc, i8Type, static_cast<uint64_t>(kind));
      typeValue = mlir::LLVM::InsertValueOp::create(
        builder, loc, typeValue, kindValue, ArrayRef<int64_t>{ constKindIndex });

      // Insert the type flags value (bit 0 = FlagDirectIface, bit 1 = FlagNonEmptyIface).
      uint8_t typeFlags = 0;
      if (isDirectIface(T, converter.getPointerBitwidth()))
      {
        typeFlags |= constTypeFlagDirectIface;
      }
      if (isNonEmptyInterface(T))
      {
        typeFlags |= constTypeFlagNonEmptyIface;
      }
      if (typeFlags != 0)
      {
        Value flagsValue =
          mlir::LLVM::ConstantOp::create(builder, loc, i8Type, static_cast<uint64_t>(typeFlags));
        typeValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, typeValue, flagsValue, ArrayRef<int64_t>{ constFlagsIndex });
      }

      // Insert the type size value.
      const auto& dataLayout = converter.getMLIRDataLayout();
      const auto typeSize = dataLayout.getTypeSize(T);
      Value sizeValue =
        mlir::LLVM::ConstantOp::create(builder, loc, uintptrType, static_cast<uint64_t>(typeSize));
      typeValue = mlir::LLVM::InsertValueOp::create(
        builder, loc, typeValue, sizeValue, ArrayRef<int64_t>{ constSizeIndex });

      if (dataGlobalOp)
      {
        // Insert the address to the respective type data.
        Value dataValue = mlir::LLVM::AddressOfOp::create(builder, loc, dataGlobalOp);
        typeValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, typeValue, dataValue, ArrayRef<int64_t>{ constDataIndex });
      }

      // The name is a pointer to its bytes and a 16-bit length, which keeps
      // the header to four words.
      if (!typeName.empty())
      {
        if (typeName.size() > 0xFFFF)
        {
          module.emitError() << "type name longer than 65535 bytes: " << typeName.take_front(64)
                             << "...";
        }
        Value nameValue = createCStringAddress(builder, module, converter, typeName, loc);
        typeValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, typeValue, nameValue, ArrayRef<int64_t>{ constNameIndex });
        Value nameLenValue = mlir::LLVM::ConstantOp::create(
          builder, loc, builder.getI16Type(), static_cast<uint64_t>(typeName.size() & 0xFFFF));
        typeValue = mlir::LLVM::InsertValueOp::create(
          builder, loc, typeValue, nameLenValue, ArrayRef<int64_t>{ constNameLenIndex });
      }

      // Yield the type data value.
      mlir::LLVM::ReturnOp::create(builder, loc, typeValue);
    });
}

llvm::SmallVector<SortedInterfaceMethod> getSortedInterfaceMethods(
  mlir::go::InterfaceType ifaceType,
  const mlir::go::LLVMTypeConverter& converter)
{
  const auto methods = ifaceType.getMethods();
  llvm::SmallVector<SortedInterfaceMethod> sorted;
  sorted.reserve(methods.size());
  for (const auto& [name, sigType] : methods)
  {
    const auto func = mlir::cast<FunctionType>(sigType);
    const uint16_t id = converter.getOrAssignMethodID(name, func.getInputs(), func.getResults());
    sorted.push_back(SortedInterfaceMethod{ id, name, func });
  }
  std::sort(
    sorted.begin(),
    sorted.end(),
    [](const SortedInterfaceMethod& a, const SortedInterfaceMethod& b)
    { return a.id < b.id || (a.id == b.id && a.name < b.name); });
  return sorted;
}

std::pair<size_t, uint16_t> getInterfaceMethodSlot(
  mlir::go::InterfaceType ifaceType,
  llvm::StringRef callee,
  const mlir::go::LLVMTypeConverter& converter)
{
  const auto sorted = getSortedInterfaceMethods(ifaceType, converter);
  for (size_t i = 0; i < sorted.size(); ++i)
  {
    if (sorted[i].name == callee)
    {
      return { i, sorted[i].id };
    }
  }
  llvm_unreachable("callee method not found in interface type");
}

static std::string getOrCreateNoNilValThunk(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const std::string& resolvedFuncSymbol,
  const CachedFuncMetadata& funcMeta,
  const mlir::go::LLVMTypeConverter& converter)
{
  const std::string wrapperName = "__iface_val_thunk." + resolvedFuncSymbol;
  if (converter.hasSymbol(wrapperName))
  {
    return wrapperName;
  }

  const mlir::LLVM::LLVMFunctionType llvmFuncType = funcMeta.llvmFuncType;
  if (!llvmFuncType || llvmFuncType.getNumParams() == 0)
  {
    return resolvedFuncSymbol;
  }

  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto receiverLLVMType = llvmFuncType.getParams()[0];
  SmallVector<mlir::Type> wrapperParams;
  wrapperParams.push_back(ptrType);
  for (size_t i = 1; i < llvmFuncType.getNumParams(); i++)
    wrapperParams.push_back(llvmFuncType.getParams()[i]);

  auto wrapperFnType =
    mlir::LLVM::LLVMFunctionType::get(llvmFuncType.getReturnType(), wrapperParams);

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(module.getBody());
  const mlir::Location thunkLoc = builder.getUnknownLoc();

  auto wrapperOp = mlir::LLVM::LLVMFuncOp::create(builder, thunkLoc, wrapperName, wrapperFnType);
  wrapperOp.setLinkage(mlir::LLVM::Linkage::Private);
  converter.registerSymbol(wrapperName);

  auto* entry = wrapperOp.addEntryBlock(builder);
  builder.setInsertionPointToStart(entry);

  // Non-pointer boxed concrete receiver is guaranteed non-nil: load and tail-call directly.
  Value loadedRecv =
    mlir::LLVM::LoadOp::create(builder, thunkLoc, receiverLLVMType, entry->getArgument(0));
  SmallVector<Value> callArgs;
  callArgs.push_back(loadedRecv);
  for (size_t i = 1; i < entry->getNumArguments(); i++)
    callArgs.push_back(entry->getArgument(i));

  auto callOp = mlir::LLVM::CallOp::create(
    builder,
    thunkLoc,
    llvmFuncType,
    FlatSymbolRefAttr::get(builder.getContext(), resolvedFuncSymbol),
    callArgs);
  callOp.setTailCallKind(mlir::LLVM::tailcallkind::TailCallKind::Tail);
  callOp.getProperties().operandSegmentSizes = {
    { static_cast<int32_t>(callArgs.size()), 0 }
  };
  callOp.getProperties().op_bundle_sizes = builder.getDenseI32ArrayAttr({});

  if (mlir::isa<mlir::LLVM::LLVMVoidType>(llvmFuncType.getReturnType()))
  {
    mlir::LLVM::ReturnOp::create(builder, thunkLoc, ValueRange{});
  }
  else
  {
    mlir::LLVM::ReturnOp::create(builder, thunkLoc, callOp->getResults());
  }

  return wrapperName;
}

mlir::LLVM::GlobalOp createStaticItab(
  mlir::OpBuilder& builder,
  mlir::ModuleOp module,
  const mlir::Location& loc,
  mlir::Type concreteType,
  mlir::Type interfaceType,
  const mlir::go::LLVMTypeConverter& converter)
{
  const std::string itabSymbol =
    "__itab." + typeInfoSymbol(concreteType) + "." + typeInfoSymbol(interfaceType);
  if (auto existing = converter.lookupLLVMGlobal(itabSymbol))
  {
    return existing;
  }

  // Ensure both interface and concrete type descriptors (and all thunks for
  // concreteType's named base type) exist before constructing the itab.
  auto interTypeGlobal = createTypeInfo(builder, module, loc, interfaceType, converter);
  auto concreteTypeGlobal = createTypeInfo(builder, module, loc, concreteType, converter);

  const auto ifaceT = mlir::go::cast<InterfaceType>(interfaceType);
  const auto sortedMethods = getSortedInterfaceMethods(ifaceT, converter);
  const size_t numMethods = sortedMethods.size();

  // Map methodID -> thunk/method symbol for concreteType.
  bool isPtr = false;
  mlir::Type elemT = concreteType;
  if (auto ptrT = mlir::dyn_cast<PointerType>(concreteType))
  {
    isPtr = true;
    if (ptrT.getElementType().has_value())
    {
      elemT = *ptrT.getElementType();
    }
  }
  const bool isDirectScalar = !isPtr && isDirectIfaceScalar(elemT, converter.getPointerBitwidth());

  llvm::DenseMap<uint16_t, std::string> methodMap;
  if (auto namedT = mlir::dyn_cast<NamedType>(elemT))
  {
    for (const auto& methodSymbol : namedT.getMethods())
    {
      const auto funcSymbol = cast<mlir::FlatSymbolRefAttr>(methodSymbol);
      const CachedFuncMetadata* funcMeta = converter.lookupFuncMetadata(funcSymbol.getValue());
      std::string resolvedFuncSymbol = funcSymbol.getValue().str();
      if (!funcMeta)
      {
        if (const auto* instances = converter.lookupGenericInstances(funcSymbol.getValue()))
        {
          for (const auto& [instanceSymbol, candidateMeta] : *instances)
          {
            if (auto candidateFnT = candidateMeta.originalType)
            {
              if (candidateFnT.hasReceiver())
              {
                auto recvType = candidateFnT.getReceiver();
                if (auto ptrT = dyn_cast<PointerType>(recvType))
                  if (ptrT.getElementType().has_value())
                    recvType = *ptrT.getElementType();
                if (recvType == namedT)
                {
                  funcMeta = &candidateMeta;
                  resolvedFuncSymbol = instanceSymbol;
                  break;
                }
              }
            }
          }
        }
      }
      if (!funcMeta)
      {
        continue;
      }

      mlir::go::FunctionType fnT = funcMeta->goFuncType;
      StringRef methodName;
      if (funcMeta->promotedFrom)
        methodName = funcMeta->promotedFrom.getValue();
      else if (funcMeta->methodId)
        methodName = funcMeta->methodId.getValue();
      else
      {
        methodName = funcSymbol.getValue();
        methodName = methodName.substr(methodName.find_last_of('.') + 1);
      }
      const uint16_t methodID =
        converter.getOrAssignMethodID(methodName, fnT.getInputs(), fnT.getResults());

      const bool hasPointerReceiver =
        fnT.hasReceiver() && mlir::go::isa<mlir::go::PointerType>(fnT.getReceiver());
      const bool isPromoted = static_cast<bool>(funcMeta->promotedFrom);

      std::string slotSym;
      if (hasPointerReceiver)
      {
        // Pointer-receiver method (or promoted pointer-receiver trampoline):
        // call directly with no thunk and no nil check.
        slotSym = resolvedFuncSymbol;
      }
      else if (isPromoted)
      {
        // Promoted value-receiver trampoline already takes *Outer.
        if (isPtr && !isFreestanding(module))
          slotSym = "__iface_ptr_nilcheck." + resolvedFuncSymbol;
        else
          slotSym = resolvedFuncSymbol;
      }
      else
      {
        // Direct value-receiver method: select optimal thunk for concreteType.
        if (isPtr)
          slotSym = "__iface_thunk." + resolvedFuncSymbol;
        else if (isDirectScalar)
          slotSym = "__iface_direct_thunk." + resolvedFuncSymbol;
        else
          slotSym = getOrCreateNoNilValThunk(builder, module, resolvedFuncSymbol, *funcMeta, converter);
      }

      methodMap[methodID] = std::move(slotSym);
    }
  }

  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto funArrType = mlir::LLVM::LLVMArrayType::get(ptrType, numMethods);
  const auto itabStructType =
    mlir::LLVM::LLVMStructType::getLiteral(builder.getContext(), { ptrType, ptrType, funArrType });

  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  const mlir::Location globalLoc = builder.getUnknownLoc();

  auto itabGlobalOp = mlir::LLVM::GlobalOp::create(
    builder,
    globalLoc,
    itabStructType,
    /*isConstant=*/true,
    mlir::LLVM::Linkage::Internal,
    itabSymbol,
    Attribute());
  converter.registerLLVMGlobal(itabSymbol, itabGlobalOp);

  {
    mlir::OpBuilder::InsertionGuard initGuard(builder);
    auto* initBlock = builder.createBlock(&itabGlobalOp.getInitializerRegion());
    builder.setInsertionPointToStart(initBlock);

    Value itabVal = mlir::LLVM::ZeroOp::create(builder, globalLoc, itabStructType);
    Value interAddr = mlir::LLVM::AddressOfOp::create(builder, globalLoc, interTypeGlobal);
    itabVal = mlir::LLVM::InsertValueOp::create(
      builder, globalLoc, itabVal, interAddr, ArrayRef<int64_t>{ 0 });
    Value concreteAddr = mlir::LLVM::AddressOfOp::create(builder, globalLoc, concreteTypeGlobal);
    itabVal = mlir::LLVM::InsertValueOp::create(
      builder, globalLoc, itabVal, concreteAddr, ArrayRef<int64_t>{ 1 });

    Value funArr = mlir::LLVM::ZeroOp::create(builder, globalLoc, funArrType);
    for (size_t i = 0; i < numMethods; ++i)
    {
      auto it = methodMap.find(sortedMethods[i].id);
      if (it != methodMap.end() && !it->second.empty())
      {
        Value fnAddr = mlir::LLVM::AddressOfOp::create(
          builder, globalLoc, ptrType, FlatSymbolRefAttr::get(builder.getContext(), it->second));
        funArr = mlir::LLVM::InsertValueOp::create(
          builder, globalLoc, funArr, fnAddr, ArrayRef<int64_t>{ static_cast<int64_t>(i) });
      }
    }
    itabVal = mlir::LLVM::InsertValueOp::create(
      builder, globalLoc, itabVal, funArr, ArrayRef<int64_t>{ 2 });
    mlir::LLVM::ReturnOp::create(builder, globalLoc, itabVal);
  }

  SmallVector<StringRef> methodNames;
  SmallVector<int32_t> methodIDs;
  methodNames.reserve(numMethods);
  methodIDs.reserve(numMethods);
  for (const auto& m : sortedMethods)
  {
    methodNames.push_back(m.name);
    methodIDs.push_back(static_cast<int32_t>(m.id));
  }
  itabGlobalOp->setAttr(kItabRecordAttrName, builder.getStrArrayAttr(methodNames));
  itabGlobalOp->setAttr(kItabMethodIDsAttrName, builder.getDenseI32ArrayAttr(methodIDs));

  converter.registerStaticItab(itabGlobalOp);
  return itabGlobalOp;
}
} // namespace mlir::go
