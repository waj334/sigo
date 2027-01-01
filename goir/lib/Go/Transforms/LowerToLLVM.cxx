
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/BinaryFormat/Dwarf.h>

#include <mlir/Conversion/LLVMCommon/Pattern.h>
#include <mlir/Dialect/DLTI/DLTI.h>
#include <mlir/Dialect/DLTI/Traits.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeInfo.h"
#include "Go/Transforms/Util.h"
#include "Go/Util.h"

namespace mlir::go
{

static inline const mlir::go::LLVMTypeConverter& goConverter(const mlir::LLVMTypeConverter* tc)
{
  return static_cast<const mlir::go::LLVMTypeConverter&>(*tc);
}

// typeContainsPointers conservatively reports whether values of Go type `ty`
// may contain GC-traced pointers. Only pure scalars and arrays/structs composed
// solely of pure scalars return false; all pointer-bearing, interface, slice,
// string, map, chan, function, and unknown types return true.
static bool typeContainsPointers(mlir::Type ty)
{
  if (!ty)
  {
    return true;
  }

  ty = mlir::go::baseType(ty);

  if (mlir::isa<
        mlir::go::IntegerType,
        mlir::go::BooleanType,
        mlir::FloatType,
        mlir::ComplexType,
        mlir::IntegerType,
        mlir::IndexType>(ty))
  {
    return false;
  }

  if (const auto arrTy = mlir::dyn_cast<mlir::go::ArrayType>(ty))
  {
    if (arrTy.getLength() == 0)
    {
      return false;
    }
    return typeContainsPointers(arrTy.getElementType());
  }

  if (const auto structTy = mlir::dyn_cast<mlir::go::GoStructType>(ty))
  {
    for (const mlir::Type fieldTy : structTy.getFieldTypes())
    {
      if (typeContainsPointers(fieldTy))
      {
        return true;
      }
    }
    return false;
  }

  return true;
}

static bool isZeroGlobalInitializer(GlobalOp op)
{
  if (op.getRegion().empty())
  {
    return false;
  }
  Block& block = op.getRegion().front();
  if (block.empty())
  {
    return false;
  }
  Operation* term = block.getTerminator();
  if (!term || term->getNumOperands() != 1)
  {
    return false;
  }
  Operation* def = term->getOperand(0).getDefiningOp();
  if (!def)
  {
    return false;
  }
  if (mlir::isa<go::ZeroOp, mlir::LLVM::ZeroOp>(def))
  {
    return true;
  }
  if (auto c = mlir::dyn_cast<go::ConstantOp>(def))
  {
    if (!c.getValue().has_value())
    {
      return false;
    }
    const Attribute attr = *c.getValue();
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr))
    {
      return intAttr.getValue().isZero();
    }
    if (auto floatAttr = mlir::dyn_cast<mlir::FloatAttr>(attr))
    {
      return floatAttr.getValue().isPosZero();
    }
    if (auto boolAttr = mlir::dyn_cast<mlir::BoolAttr>(attr))
    {
      return !boolAttr.getValue();
    }
  }
  return false;
}

mlir::Value convert(
  mlir::OpBuilder& builder,
  const mlir::DataLayout& layout,
  const mlir::LLVMTypeConverter* converter,
  const mlir::Value X,
  const mlir::Type fromType,
  const mlir::Type toType,
  const mlir::Location loc)
{
  const mlir::Type convertedTo = converter->convertType(toType);
  const mlir::Value result =
    mlir::TypeSwitch<mlir::Type, mlir::Value>(mlir::go::baseType(fromType))
      .Case(
        [&](mlir::go::IntegerType from) -> mlir::Value
        {
          const intptr_t fromWidth = layout.getTypeSizeInBits(from);
          return mlir::TypeSwitch<mlir::Type, mlir::Value>(mlir::go::baseType(toType))
            .Case(
              [&](mlir::go::IntegerType to) -> mlir::Value
              {
                const intptr_t toWidth = layout.getTypeSizeInBits(to);
                if (fromWidth == toWidth)
                {
                  // No change
                  return X;
                }

                if (fromWidth > toWidth)
                {
                  // Truncate the additional bits.
                  return mlir::LLVM::TruncOp::create(builder, loc, convertedTo, X);
                }

                if (from.getSignedness() == mlir::go::IntegerType::Signed)
                {
                  // Perform a signed-extend to preserve the sign bit. It doesn't
                  // matter when converting to an unsigned integer.
                  return mlir::LLVM::SExtOp::create(builder, loc, convertedTo, X);
                }

                // Otherwise, perform a zero extend to keep the value
                // non-negative. It doesn't matter when converting to a signed
                // integer type.
                return mlir::LLVM::ZExtOp::create(builder, loc, convertedTo, X);
              })
            .Default([&](mlir::Type) { return mlir::Value(); });
        })
      .Default([&](mlir::Type) { return mlir::Value(); });

  assert(result && "impossible conversion");
  return result;
}

// convertIndex converts a Go integer index/length/capacity to the target
// platform's signed int type. When narrowing from a wider type (e.g. int64 or
// uint64 to 32-bit int), values outside [0, MaxInt] are clamped to -1 so
// runtime bounds checks panic instead of wrapping into range.
static mlir::Value convertIndex(
  mlir::OpBuilder& builder,
  const mlir::DataLayout& layout,
  const mlir::LLVMTypeConverter* converter,
  const mlir::Value X,
  const mlir::Type fromType,
  const mlir::Type toType,
  const mlir::Location loc)
{
  const auto fromInt = mlir::dyn_cast<mlir::go::IntegerType>(mlir::go::baseType(fromType));
  const auto toInt = mlir::dyn_cast<mlir::go::IntegerType>(mlir::go::baseType(toType));
  if (fromInt && toInt)
  {
    const mlir::Type convertedFrom = X.getType();
    const mlir::Type convertedTo = converter->convertType(toType);
    const unsigned fromWidth = mlir::cast<mlir::IntegerType>(convertedFrom).getWidth();
    const unsigned toWidth = mlir::cast<mlir::IntegerType>(convertedTo).getWidth();
    if (fromWidth > toWidth)
    {
      const llvm::APInt maxSigned = llvm::APInt::getSignedMaxValue(toWidth).zext(fromWidth);
      const mlir::Value maxVal = mlir::LLVM::ConstantOp::create(
        builder, loc, convertedFrom, builder.getIntegerAttr(convertedFrom, maxSigned));
      const mlir::Value outOfRange =
        mlir::LLVM::ICmpOp::create(builder, loc, mlir::LLVM::ICmpPredicate::ugt, X, maxVal);
      const mlir::Value truncated = mlir::LLVM::TruncOp::create(builder, loc, convertedTo, X);
      const mlir::Value negOne = mlir::LLVM::ConstantOp::create(
        builder, loc, convertedTo, builder.getIntegerAttr(convertedTo, -1));
      return mlir::LLVM::SelectOp::create(builder, loc, outOfRange, negOne, truncated);
    }
  }
  return convert(builder, layout, converter, X, fromType, toType, loc);
}

mlir::Type lookUpRuntimeType(mlir::ModuleOp module, mlir::StringRef name)
{
  auto moduleOp = module.getOperation();
  assert(
    moduleOp->hasAttr("go.runtimeTypes") &&
    "module MUST have the go.runtimeTypes dictionary attribute");
  const auto typeMap = ::mlir::dyn_cast<mlir::DictionaryAttr>(moduleOp->getAttr("go.runtimeTypes"));
  const auto result = typeMap.getAs<::mlir::TypeAttr>(name);
  if (!result)
  {
    return {};
  }
  return result.getValue();
}

// Returns the size in bytes of a Go element type as a uintptr constant. Slice
// runtime helpers take this instead of a type descriptor, so slice operations
// never require runtime type information.
static Value createElementSize(
  mlir::OpBuilder& builder,
  const mlir::Location location,
  const mlir::LLVMTypeConverter* typeConverter,
  const mlir::Type elementType)
{
  const auto& dataLayout = goConverter(typeConverter).getMLIRDataLayout();
  const auto size = dataLayout.getTypeSize(elementType).getFixedValue();
  const auto intPtrType = mlir::IntegerType::get(
    builder.getContext(), typeConverter->getPointerBitwidth());
  return mlir::LLVM::ConstantOp::create(builder, location, intPtrType, size);
}

static mlir::SmallVector<Value> createRuntimeCall(
  mlir::PatternRewriter& rewriter,
  const mlir::Location location,
  const std::string& funcName,
  const mlir::LLVMTypeConverter* typeConverter,
  const mlir::ValueRange& args,
  const mlir::NamedAttrList& attrs = mlir::NamedAttrList())
{
  // Format the fully qualified function name
  const std::string qualifiedFuncName = formatPackageSymbol("runtime", funcName);
  const auto callee = FlatSymbolRefAttr::get(rewriter.getContext(), qualifiedFuncName);
  SmallVector<Value, 4> resultValues;

  const auto& goConv = goConverter(typeConverter);
  mlir::LLVM::LLVMFunctionType funcType;
  size_t numResults = 0;

  if (const auto* meta = goConv.lookupFuncMetadata(qualifiedFuncName); meta && meta->llvmFuncType)
  {
    funcType = meta->llvmFuncType;
    numResults = meta->numResults;
  }
  else
  {
    // Fallback if a runtime symbol was introduced outside initial indexing.
    auto module = goConv.getModule();
    auto funcOp =
      mlir::dyn_cast<mlir::FunctionOpInterface>(module.lookupSymbol(qualifiedFuncName));
    if (mlir::isa<mlir::func::FuncOp>(funcOp))
    {
      const auto _funcType = mlir::dyn_cast<mlir::FunctionType>(funcOp.getFunctionType());
      numResults = _funcType.getNumResults();

      mlir::TypeConverter::SignatureConversion result(_funcType.getNumInputs());
      const auto convertedType =
        typeConverter->convertFunctionSignature(_funcType, false, false, result);
      funcType = mlir::dyn_cast<mlir::LLVM::LLVMFunctionType>(convertedType);
    }
    else
    {
      funcType = mlir::dyn_cast<mlir::LLVM::LLVMFunctionType>(funcOp.getFunctionType());
      const auto originalFuncType = mlir::dyn_cast<mlir::go::FunctionType>(
        funcOp->getAttrOfType<mlir::TypeAttr>("originalType").getValue());
      numResults = originalFuncType.getNumResults();
    }
    CachedFuncMetadata newMeta;
    newMeta.llvmFuncType = funcType;
    newMeta.numResults = numResults;
    goConv.registerFuncMetadata(qualifiedFuncName, newMeta);
  }

  // Create the call.
  auto callOp = mlir::LLVM::CallOp::create(rewriter, location, funcType, callee, args);
  callOp.getProperties().operandSegmentSizes = { { static_cast<int32_t>(args.size()), 0 } };
  callOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
  for (const auto& attr : attrs)
  {
    callOp->setAttr(attr.getName(), attr.getValue());
  }

  // Handle the call results.
  if (numResults < 2)
  {
    // Return directly
    resultValues.append(callOp.result_begin(), callOp.result_end());
  }
  else
  {
    // Unpack result struct
    resultValues.reserve(numResults);
    for (unsigned i = 0; i < numResults; ++i)
    {
      resultValues.push_back(
        mlir::LLVM::ExtractValueOp::create(
          rewriter,
          callOp.getLoc(),
          callOp->getResult(0),
          ArrayRef<int64_t>{ static_cast<int64_t>(i) }));
    }
  }
  return resultValues;
}

static mlir::Value emitReturnAddress(
  mlir::OpBuilder& builder,
  const mlir::go::LLVMTypeConverter& goConv,
  mlir::Location loc,
  mlir::Type uintptrType)
{
  auto module = goConv.getModule();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto i32Type = mlir::IntegerType::get(builder.getContext(), 32);
  const auto intrFnType = mlir::LLVM::LLVMFunctionType::get(ptrType, { i32Type });
  if (!goConv.hasSymbol("llvm.returnaddress.p0"))
  {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    mlir::LLVM::LLVMFuncOp::create(
      builder, builder.getUnknownLoc(), "llvm.returnaddress.p0", intrFnType, mlir::LLVM::Linkage::External);
    goConv.registerSymbol("llvm.returnaddress.p0");
  }
  mlir::Value zero = mlir::LLVM::ConstantOp::create(builder, loc, i32Type, 0);
  auto callOp = mlir::LLVM::CallOp::create(
    builder,
    loc,
    intrFnType,
    mlir::FlatSymbolRefAttr::get(builder.getContext(), "llvm.returnaddress.p0"),
    mlir::ValueRange{ zero });
  callOp.getProperties().operandSegmentSizes = { { 1, 0 } };
  callOp.getProperties().op_bundle_sizes = builder.getDenseI32ArrayAttr({});
  return mlir::LLVM::PtrToIntOp::create(builder, loc, uintptrType, callOp.getResult());
}

// Locate or create the defer stack
Value locateOrCreateDeferStack(
  Operation* op,
  const mlir::LLVMTypeConverter* typeConverter,
  ConversionPatternRewriter& rewriter)
{
  const auto voidPtrType = rewriter.getType<mlir::LLVM::LLVMPointerType>();

  // Check if the defer stack already exists in the parent function
  auto parentFunc = op->getParentOfType<LLVM::LLVMFuncOp>();
  const auto loc = parentFunc->getLoc();
  for (Block& block : parentFunc.getBody().getBlocks())
  {
    for (Operation& innerOp : block.getOperations())
    {
      if (innerOp.hasAttrOfType<UnitAttr>("deferStack"))
      {
        return innerOp.getResult(0);
      }
    }
  }

  OpBuilder::InsertionGuard guard(rewriter);
  Block& entryBlock = *parentFunc.getBody().begin();

  auto newEntryBlock = rewriter.createBlock(&entryBlock);

  for (const auto& arg : entryBlock.getArguments())
  {
    newEntryBlock->addArgument(arg.getType(), arg.getLoc());
  }

  Value deferStackValue =
    createRuntimeCall(rewriter, loc, "deferStackCreate", typeConverter, {})[0];
  const auto deferStackType = deferStackValue.getType();

  Value sizeValue =
    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), rewriter.getI32IntegerAttr(1));
  Value deferStackPtr =
    LLVM::AllocaOp::create(rewriter, loc, voidPtrType, deferStackType, sizeValue);

  deferStackPtr.getDefiningOp()->setAttr("deferStack", rewriter.getUnitAttr());

  // Initialize the defer stack.
  LLVM::StoreOp::create(rewriter, loc, deferStackValue, deferStackPtr);
  mlir::Value envPtr = mlir::LLVM::GEPOp::create(
    rewriter,
    loc,
    voidPtrType,
    deferStackType,
    deferStackPtr,
    mlir::SmallVector<mlir::LLVM::GEPArg>{ 0, 2 });
  mlir::Value setjmpResult = mlir::LLVM::CallOp::create(
                               rewriter,
                               loc,
                               mlir::SmallVector<mlir::Type>{ rewriter.getI32Type() },
                               rewriter.getStringAttr("setjmp"),
                               mlir::SmallVector<mlir::Value>{ envPtr })
                               .getResult();
  mlir::Value result = createRuntimeCall(
    rewriter, loc, "deferInit", typeConverter, { setjmpResult, deferStackPtr })[0];

  mlir::Block* recoverBlock;
  {
    OpBuilder::InsertionGuard guard2(rewriter);
    recoverBlock = rewriter.createBlock(&parentFunc.getBody(), parentFunc.getFunctionBody().end());

    if (const auto returnType = parentFunc.getFunctionType().getReturnType();
        !mlir::isa<mlir::LLVM::LLVMVoidType>(returnType))
    {
      // Return the zero value of the current function's result type.
      mlir::Value zeroValue = mlir::LLVM::ZeroOp::create(rewriter, loc, returnType);
      mlir::LLVM::ReturnOp::create(rewriter, loc, zeroValue);
    }
    else
    {
      mlir::LLVM::ReturnOp::create(rewriter, loc, mlir::Value());
    }
  }

  // Insert a conditional branch after the init defer call to branch to the normal block if not
  // panicking or to the recover block upon recovering from a panic.
  rewriter.setInsertionPointAfter(result.getDefiningOp());
  mlir::LLVM::CondBrOp::create(
    rewriter, loc, result, recoverBlock, &entryBlock, newEntryBlock->getArguments());

  return deferStackPtr;
}

namespace transforms::LLVM
{
struct AddressOfOpLowering : ConvertOpToLLVMPattern<AddressOfOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    AddressOfOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(
      op, this->getPtrType(), adaptor.getSymbol());
    return success();
  }
};

struct NilPointerCheckOpLowering : ConvertOpToLLVMPattern<NilPointerCheckOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(
    NilPointerCheckOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    mlir::Value checkPtr = adaptor.getAddr();
    if (!mlir::isa<mlir::LLVM::LLVMPointerType>(checkPtr.getType()))
    {
      // Lowered interface struct { ptr value, ptr valueT }: nil iff valueT == null.
      checkPtr = mlir::LLVM::ExtractValueOp::create(rewriter, loc, checkPtr, ArrayRef<int64_t>{ 1 });
    }

    // The offset of the guarded access, or all ones when it isn't known.
    const auto intPtrType =
      mlir::IntegerType::get(rewriter.getContext(), this->getTypeConverter()->getPointerBitwidth());
    const mlir::APInt offset = op.getOffset()
      ? mlir::APInt(intPtrType.getWidth(), *op.getOffset())
      : mlir::APInt::getAllOnes(intPtrType.getWidth());
    const mlir::Value offsetValue = mlir::LLVM::ConstantOp::create(
      rewriter, loc, intPtrType, rewriter.getIntegerAttr(intPtrType, offset));

    // runtime.nilcheck decides how to check, and is always inlined: at -O0 the
    // call costs nothing over checking here, and a runtime whose nilcheck is
    // empty leaves no code behind.
    mlir::NamedAttrList attrs;
    attrs.set("always_inline", rewriter.getUnitAttr());
    createRuntimeCall(
      rewriter, loc, "nilcheck", this->getTypeConverter(), { checkPtr, offsetValue }, attrs);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AddStrOpLowering : ConvertOpToLLVMPattern<AddStrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(AddStrOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    auto runtimeCallResults = createRuntimeCall(
      rewriter,
      loc,
      "stringConcat",
      this->getTypeConverter(),
      { adaptor.getLhs(), adaptor.getRhs() });
    rewriter.replaceOp(op, runtimeCallResults);
    return success();
  }
};

/// isOverwrittenBeforeUse reports whether a stack slot's first use is a store
/// of a whole value into it, in the same block with no call in between, as for
/// a copy made to take an address or `x := expr`. Zeroing it first would be a
/// dead store, and -O0 keeps every one. A call is a barrier only to stay on
/// the safe side: nothing can hold the slot's address before its first use.
static bool isOverwrittenBeforeUse(AllocaOp op)
{
  Operation* first = nullptr;
  for (Operation* user : op->getUsers())
  {
    if (user->getBlock() != op->getBlock())
      return false;
    if (!first || user->isBeforeInBlock(first))
      first = user;
  }
  auto store = dyn_cast_or_null<StoreOp>(first);
  if (!store || store.getAddr() != op.getResult() || store.getValue() == op.getResult() ||
      store.getValue().getType() != op.getElement())
    return false;
  for (Operation* it = op->getNextNode(); it && it != first; it = it->getNextNode())
    if (isa<CallOpInterface>(it) || it->getNumRegions() > 0)
      return false;
  return true;
}

class AllocaOpLowering : public ConvertOpToLLVMPattern<AllocaOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(AllocaOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    const Location loc = op.getLoc();
    auto elementType = this->getTypeConverter()->convertType(adaptor.getElement());
    auto parentFunc = op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
    Value allocValue;

    if (adaptor.getHeap().has_value() && *adaptor.getHeap())
    {
      auto wordType =
        mlir::IntegerType::get(rewriter.getContext(), getTypeConverter()->getPointerBitwidth());

      // Get the size of the element type
      const auto allocationSize = dataLayout.getTypeSize(elementType);
      const auto numElements = adaptor.getNumElements();

      // Check for integer overflow: allocationSize * numElements
      // Use the runtime to handle overflow checking and allocation
      Value elementSizeValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, wordType, allocationSize);
      Value numElementsValue = mlir::LLVM::ConstantOp::create(rewriter, loc, wordType, numElements);

      // Multiply with overflow check by calling runtime helper
      Value sizeValue =
        mlir::LLVM::MulOp::create(rewriter, loc, wordType, elementSizeValue, numElementsValue);

      NamedAttrList attrs;
      for (const auto attr : adaptor.getAttributes())
      {
        attrs.append(attr.getName(), attr.getValue());
      }

      // Create the runtime call to allocate memory on the heap
      const char* allocFn =
        typeContainsPointers(adaptor.getElement()) ? "alloc" : "allocNoscan";
      const auto runtimeCallResults =
        createRuntimeCall(rewriter, loc, allocFn, this->getTypeConverter(), { sizeValue }, attrs);

      // Replace the original operation.
      rewriter.replaceOp(op, runtimeCallResults);
      allocValue = runtimeCallResults[0];
    }
    else
    {
      const auto funcLoc = parentFunc.getLoc();
      const auto numElements = adaptor.getNumElements();

      // Hoist the stack alloca into the function entry block so it is always a
      // static stack allocation (avoiding dynamic allocas inside loops/branches
      // and ARM hasReservedCallFrame backend errors).
      {
        mlir::OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&parentFunc.getBody().front());

        Value sizeValue = mlir::LLVM::ConstantOp::create(
                            rewriter, funcLoc, rewriter.getI64Type(), numElements)
                            ->getResult(0);
        allocValue = mlir::LLVM::AllocaOp::create(
          rewriter,
          funcLoc,
          mlir::LLVM::LLVMPointerType::get(rewriter.getContext()),
          elementType,
          sizeValue);
      }

      auto newOp = allocValue.getDefiningOp();
      for (const auto attr : adaptor.getAttributes())
      {
        if (!newOp->hasAttr(attr.getName()))
        {
          newOp->setAttr(attr.getName(), attr.getValue());
        }
      }

      // Zero-initialize at the original allocation point so loop-local
      // variables are properly reset on every iteration. Use memset for large
      // or multi-element allocations to avoid LLVM SelectionDAG blowups.
      // A slot the function prologue stores into before the body reads it
      // (parameters, the receiver, captured variables; "prologueInit") is
      // skipped: a zeroing store there, with the variable's line, would be
      // where LLVM places prologue_end, before the real store, so a debugger
      // stopping on the function would read garbage.
      if (const auto elemSize = dataLayout.getTypeSize(elementType).getFixedValue();
          elemSize > 0 && numElements > 0 && !op->hasAttr("prologueInit") &&
          !isOverwrittenBeforeUse(op))
      {
        const uint64_t totalSize = elemSize * static_cast<uint64_t>(numElements);
        if (numElements == 1 && totalSize <= 64)
        {
          Value zeroValue = mlir::LLVM::ZeroOp::create(rewriter, loc, elementType);
          mlir::LLVM::StoreOp::create(rewriter, loc, zeroValue, allocValue);
        }
        else
        {
          auto intPtrT = this->getIntPtrType();
          Value zeroByte = mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI8Type(), 0);
          Value totalBytes = mlir::LLVM::ConstantOp::create(
            rewriter, loc, intPtrT, rewriter.getIntegerAttr(intPtrT, static_cast<int64_t>(totalSize)));
          mlir::LLVM::MemsetOp::create(
            rewriter,
            loc,
            allocValue,
            zeroByte,
            totalBytes,
            /*isVolatile=*/false,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr);
        }
      }

      rewriter.replaceOp(op, allocValue);
    }

    // Create debug information if set on the operation.
    if (
      const auto fusedLoc =
        loc->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DILocalVariableAttr>>())
    {
      if (adaptor.getHeap().has_value() && *adaptor.getHeap())
      {
        // A heap variable is declared through a stack slot holding its
        // address (DW_OP_fbreg N, DW_OP_deref), as clang does for variables
        // behind a pointer. Declaring the runtime.alloc result itself gives an
        // indirect DBG_VALUE in a register, which at -O0 (no LiveDebugValues)
        // ends at the first block boundary: the variable reads as optimized
        // out in loops and after branches. Optimized builds promote the slot
        // to a dbg.value of the address, which LiveDebugValues carries.
        auto ptrType = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
        Value slot;
        {
          mlir::OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(&parentFunc.getBody().front());
          const auto funcLoc = parentFunc.getLoc();
          Value one = mlir::LLVM::ConstantOp::create(
            rewriter, funcLoc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
          slot = mlir::LLVM::AllocaOp::create(rewriter, funcLoc, ptrType, ptrType, one);
          // Null until the allocation runs, so a debugger reads nothing
          // rather than a stale address. The store has no line, so it is
          // never where LLVM places prologue_end.
          Value null = mlir::LLVM::ZeroOp::create(rewriter, funcLoc, ptrType);
          mlir::LLVM::StoreOp::create(
            rewriter, mlir::UnknownLoc::get(rewriter.getContext()), null, slot);
        }
        mlir::LLVM::StoreOp::create(rewriter, loc, allocValue, slot);
        const auto deref = mlir::LLVM::DIExpressionAttr::get(
          rewriter.getContext(),
          ArrayRef<mlir::LLVM::DIExpressionElemAttr>{ mlir::LLVM::DIExpressionElemAttr::get(
            rewriter.getContext(), llvm::dwarf::DW_OP_deref, ArrayRef<uint64_t>{}) });
        mlir::LLVM::DbgDeclareOp::create(
          rewriter, loc, slot, fusedLoc.getMetadata(), deref);
      }
      else
      {
        mlir::LLVM::DbgDeclareOp::create(
          rewriter, loc, allocValue, fusedLoc.getMetadata(), mlir::LLVM::DIExpressionAttr());
      }
    }

    // return success.
    return success();
  }
};

struct AtomicAddIOpLowering : ConvertOpToLLVMPattern<AtomicAddIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    AtomicAddIOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto resultType = adaptor.getRhs().getType();

    mlir::Value oldValue = mlir::LLVM::AtomicRMWOp::create(
      rewriter,
      loc,
      mlir::LLVM::AtomicBinOp::add,
      adaptor.getAddr(),
      adaptor.getRhs(),
      mlir::LLVM::AtomicOrdering::acq_rel);

    // NOTE: LLVM's AtomicRMW will yield the old value BEFORE the addition while Go's
    // atomic.AddxInt
    //       API expects the new value to be returned.

    // Add the delta to the old value.
    mlir::Value newValue =
      mlir::LLVM::AddOp::create(rewriter, loc, resultType, oldValue, adaptor.getRhs());

    // Use the new value as the result.
    rewriter.replaceOp(op, newValue);
    return success();
  }
};

struct AtomicCompareAndSwapIOpLowering : ConvertOpToLLVMPattern<AtomicCompareAndSwapIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    AtomicCompareAndSwapIOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();

    auto cmpxchg = mlir::LLVM::AtomicCmpXchgOp::create(
      rewriter,
      loc,
      adaptor.getAddr(),
      adaptor.getOld(),
      adaptor.getValue(),
      mlir::LLVM::AtomicOrdering::seq_cst,
      mlir::LLVM::AtomicOrdering::seq_cst);

    // Extract the OK value from the result pair of the cmpxchg op
    Value ok =
      mlir::LLVM::ExtractValueOp::create(rewriter, op.getLoc(), cmpxchg, ArrayRef<int64_t>{ 1 });

    rewriter.replaceOp(op, ok);
    return success();
  }
};

struct AtomicSwapIOpLowering : ConvertOpToLLVMPattern<AtomicSwapIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    AtomicSwapIOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::AtomicRMWOp>(
      op,
      mlir::LLVM::AtomicBinOp::xchg,
      adaptor.getAddr(),
      adaptor.getRhs(),
      mlir::LLVM::AtomicOrdering::acq_rel);
    return success();
  }
};

struct BitcastOpLowering : ConvertOpToLLVMPattern<BitcastOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    BitcastOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto inputType = op.getValue().getType();
    const auto resultType = op.getType();

    const auto convertedInputType = this->getTypeConverter()->convertType(inputType);
    const auto convertedResultType = this->getTypeConverter()->convertType(resultType);
    Value inputValue = adaptor.getValue();

    if (
      mlir::go::baseType(inputType) == mlir::go::baseType(resultType) ||
      convertedInputType == convertedResultType)
    {
      // This is likely a type assertion.
      rewriter.replaceOp(op, inputValue);
      return success();
    }

    // Handle CGo dialect-boundary bitcasts. The result type may be a CIR type
    // that passed through the GoIR type converter unconverted. Look through
    // materialization casts to find the actual target LLVM type.
    if (convertedInputType != convertedResultType)
    {
      auto effectiveResultType = convertedResultType;
      if (!isa<mlir::LLVM::LLVMStructType>(effectiveResultType))
      {
        for (auto* user : op.getResult().getUsers())
        {
          if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user))
          {
            if (cast.getNumResults() == 1)
            {
              effectiveResultType = cast.getResult(0).getType();
              break;
            }
          }
        }
      }

      // Both sides are structurally-equivalent LLVM aggregate types (e.g.
      // identified vs literal struct, or two distinct named structs with
      // identical underlying layouts). Rebuild element-wise when LLVM types
      // differ so LLVM IR type verification succeeds.
      std::function<bool(Type, Type)> isStructurallyCompatible = [&](Type a, Type b) -> bool
      {
        if (a == b)
        {
          return true;
        }
        if (auto sa = dyn_cast<mlir::LLVM::LLVMStructType>(a))
        {
          auto sb = dyn_cast<mlir::LLVM::LLVMStructType>(b);
          if (!sb || sa.getBody().size() != sb.getBody().size())
          {
            return false;
          }
          for (size_t i = 0; i < sa.getBody().size(); ++i)
          {
            if (!isStructurallyCompatible(sa.getBody()[i], sb.getBody()[i]))
            {
              return false;
            }
          }
          return true;
        }
        if (auto aa = dyn_cast<mlir::LLVM::LLVMArrayType>(a))
        {
          auto ab = dyn_cast<mlir::LLVM::LLVMArrayType>(b);
          if (!ab || aa.getNumElements() != ab.getNumElements())
          {
            return false;
          }
          return isStructurallyCompatible(aa.getElementType(), ab.getElementType());
        }
        return false;
      };

      const auto loc = op.getLoc();
      std::function<Value(Value, Type)> rebuildAggregate = [&](Value src, Type dstType) -> Value
      {
        if (src.getType() == dstType)
        {
          return src;
        }
        if (auto dstStruct = dyn_cast<mlir::LLVM::LLVMStructType>(dstType))
        {
          Value dst = mlir::LLVM::UndefOp::create(rewriter, loc, dstStruct);
          const auto dstBody = dstStruct.getBody();
          for (size_t i = 0; i < dstBody.size(); ++i)
          {
            const int64_t idx = static_cast<int64_t>(i);
            Value elem = mlir::LLVM::ExtractValueOp::create(rewriter, loc, src, idx);
            elem = rebuildAggregate(elem, dstBody[i]);
            dst = mlir::LLVM::InsertValueOp::create(rewriter, loc, dst, elem, idx);
          }
          return dst;
        }
        if (auto dstArr = dyn_cast<mlir::LLVM::LLVMArrayType>(dstType))
        {
          Value dst = mlir::LLVM::UndefOp::create(rewriter, loc, dstArr);
          const Type elemDstType = dstArr.getElementType();
          for (unsigned i = 0; i < dstArr.getNumElements(); ++i)
          {
            const int64_t idx = static_cast<int64_t>(i);
            Value elem = mlir::LLVM::ExtractValueOp::create(rewriter, loc, src, idx);
            elem = rebuildAggregate(elem, elemDstType);
            dst = mlir::LLVM::InsertValueOp::create(rewriter, loc, dst, elem, idx);
          }
          return dst;
        }
        return src;
      };

      if (isStructurallyCompatible(convertedInputType, effectiveResultType))
      {
        if (convertedInputType == effectiveResultType)
        {
          rewriter.replaceOp(op, inputValue);
        }
        else if (convertedResultType == effectiveResultType)
        {
          rewriter.replaceOp(op, rebuildAggregate(inputValue, effectiveResultType));
        }
        else
        {
          // CGo dialect-boundary cast where convertedResultType was unconverted.
          rewriter.replaceOp(op, inputValue);
        }
        return success();
      }
    }

    return mlir::TypeSwitch<Type, LogicalResult>(mlir::go::baseType(inputType))
      .Case<ChanType, InterfaceType, MapType, SliceType, StringType>(
        [&](auto t) -> LogicalResult
        {
          if (mlir::go::isa<GoStructType>(resultType))
          {
            rewriter.replaceOp(op, inputValue);
            return success();
          }
          return failure();
        })
      .Case(
        [&](FunctionType) -> LogicalResult
        {
          if (mlir::go::isa<PointerType>(resultType))
          {
            rewriter.replaceOp(op, inputValue);
            return success();
          }
          return failure();
        })
      .Case(
        [&](PointerType)
        {
          if (mlir::go::isa<FunctionType>(resultType))
          {
            rewriter.replaceOp(op, inputValue);
            return success();
          }

          if (mlir::go::isa<PointerType>(resultType))
          {
            rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(op, convertedResultType, inputValue);
            return success();
          }
          return failure();
        })
      .Default(
        [&](Type) -> LogicalResult
        {
          // This bitcast is not valid in the Go dialect.
          return failure();
        });
  }
};

struct BuiltInCallOpLowering : ConvertOpToLLVMPattern<BuiltInCallOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    BuiltInCallOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();
    const auto loc = op.getLoc();
    const auto callee = op.getCallee();
    const ValueRange operands = adaptor.getOperands();
    const auto intType =
      mlir::IntegerType::get(this->getContext(), this->getTypeConverter()->getPointerBitwidth());
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(this->getContext());
    const auto boolType = mlir::IntegerType::get(this->getContext(), 1);
    const auto& dataLayout = goConv.getMLIRDataLayout();

    SmallVector<Type> resultTypes;
    if (failed(this->getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
    {
      return failure();
    }

    if (callee == "append")
    {
      const auto sliceGoType = go::cast<SliceType>(op.getOperand(0).getType());
      const auto elementGoType = sliceGoType.getElementType();
      const Value elemSizeValue =
        createElementSize(rewriter, loc, this->getTypeConverter(), elementGoType);
      const bool hasPtrs = typeContainsPointers(elementGoType);

      if (operands.size() == 1)
      {
        rewriter.replaceOp(op, { operands[0] });
      }
      else if (operands.size() == 2 && op.getOperand(1).getType() == op.getOperand(0).getType())
      {
        // Ellipsis form: append(base, incoming...)
        const char* appendFn = hasPtrs ? "sliceAppend" : "sliceAppendNoscan";
        const auto runtimeCallResults = createRuntimeCall(
          rewriter,
          loc,
          appendFn,
          this->getTypeConverter(),
          { operands[0], operands[1], elemSizeValue });
        rewriter.replaceOp(op, runtimeCallResults);
      }
      else
      {
        // Direct-element form: append(base, e0, ..., e_{K-1}).
        // Inline capacity check + inbounds store on the hot path; call
        // runtime.sliceGrow / sliceGrowNoscan only on capacity overflow.
        const size_t kCount = operands.size() - 1;
        const auto elemLLVMType = this->getTypeConverter()->convertType(elementGoType);
        const uint64_t elemSize = dataLayout.getTypeSize(elemLLVMType).getFixedValue();
        const Value base = operands[0];
        const Value baseLen =
          mlir::LLVM::ExtractValueOp::create(rewriter, loc, base, ArrayRef<int64_t>{ 1 });
        const Value baseCap =
          mlir::LLVM::ExtractValueOp::create(rewriter, loc, base, ArrayRef<int64_t>{ 2 });
        const Value kConst = mlir::LLVM::ConstantOp::create(
          rewriter, loc, intType, rewriter.getIntegerAttr(intType, static_cast<int64_t>(kCount)));
        const Value newLen = mlir::LLVM::AddOp::create(rewriter, loc, baseLen, kConst);

        Value needGrow;
        if (kCount == 1)
        {
          needGrow = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::uge, baseLen, baseCap);
        }
        else
        {
          const Value avail = mlir::LLVM::SubOp::create(rewriter, loc, baseCap, baseLen);
          needGrow = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::ult, avail, kConst);
        }

        const Value fastSlice =
          mlir::LLVM::InsertValueOp::create(rewriter, loc, base, newLen, ArrayRef<int64_t>{ 1 });

        Block* entryBlock = rewriter.getBlock();
        Block* storeBlock = rewriter.splitBlock(op->getBlock(), op->getIterator());
        storeBlock->addArgument(base.getType(), loc);
        Block* growBlock = rewriter.createBlock(storeBlock);

        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToEnd(entryBlock);
          auto condBr = mlir::LLVM::CondBrOp::create(
            rewriter,
            loc,
            needGrow,
            ValueRange{},
            ValueRange{ fastSlice },
            rewriter.getDenseI32ArrayAttr({ 1, 2000 }),
            mlir::LLVM::LoopAnnotationAttr(),
            growBlock,
            storeBlock);
          (void)condBr;
        }
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(growBlock);
          const char* growFn = hasPtrs ? "sliceGrow" : "sliceGrowNoscan";
          auto grown = createRuntimeCall(
            rewriter,
            loc,
            growFn,
            this->getTypeConverter(),
            { base, newLen, elemSizeValue });
          mlir::LLVM::BrOp::create(rewriter, loc, ValueRange{ grown[0] }, storeBlock);
        }

        rewriter.setInsertionPoint(op);
        const Value resSlice = storeBlock->getArgument(0);
        const Value dstBase =
          mlir::LLVM::ExtractValueOp::create(rewriter, loc, resSlice, ArrayRef<int64_t>{ 0 });
        const bool noGC = isFreestanding(op) || module->hasAttr("go.no_gc");
        const bool isSinglePtr =
          mlir::go::isa<mlir::go::PointerType>(mlir::go::baseType(elementGoType));
        const uint64_t elemAlign = dataLayout.getTypeABIAlignment(elemLLVMType);

        Value tmpSlot;
        if (elemSize > 0 && hasPtrs && !noGC && !isSinglePtr)
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(&op->getParentRegion()->front());
          const Value oneI64 = mlir::LLVM::ConstantOp::create(
            rewriter, loc, rewriter.getI64Type(), 1);
          tmpSlot = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, elemLLVMType, oneI64);
        }

        for (size_t j = 0; j < kCount; ++j)
        {
          if (elemSize == 0)
            continue;
          Value idx = baseLen;
          if (j > 0)
          {
            const Value jConst = mlir::LLVM::ConstantOp::create(
              rewriter, loc, intType, rewriter.getIntegerAttr(intType, static_cast<int64_t>(j)));
            idx = mlir::LLVM::AddOp::create(rewriter, loc, baseLen, jConst);
          }
          const Value slotPtr = mlir::LLVM::GEPOp::create(
            rewriter,
            loc,
            ptrType,
            elemLLVMType,
            dstBase,
            SmallVector<mlir::LLVM::GEPArg>{ idx },
            mlir::LLVM::GEPNoWrapFlags::inbounds);
          const Value elemVal = operands[1 + j];

          if (!hasPtrs || noGC)
          {
            mlir::LLVM::StoreOp::create(rewriter, loc, elemVal, slotPtr, elemAlign);
          }
          else if (isSinglePtr)
          {
            const Value valInt = mlir::LLVM::PtrToIntOp::create(rewriter, loc, intType, elemVal);
            createRuntimeCall(
              rewriter, loc, "gcWriteBarrier", this->getTypeConverter(), { slotPtr, valInt });
          }
          else
          {
            mlir::LLVM::StoreOp::create(rewriter, loc, elemVal, tmpSlot, elemAlign);
            createRuntimeCall(
              rewriter,
              loc,
              "gcWriteBarrierCopy",
              this->getTypeConverter(),
              { slotPtr, tmpSlot, elemSizeValue });
          }
        }

        rewriter.replaceOp(op, { resSlice });
      }
    }
    else if (callee == "cap")
    {
      const auto inputType = mlir::go::baseType(op.getOperandTypes()[0]);
      llvm::TypeSwitch<Type>(inputType)
        .Case(
          [&](ArrayType type)
          { rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, intType, type.getLength()); })
        .Case(
          [&](ChanType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "channelCap", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](SliceType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "sliceCap", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          });
    }
    else if (callee == "clear")
    {
      const auto inputType = mlir::go::baseType(op.getOperandTypes()[0]);
      llvm::TypeSwitch<Type>(inputType)
        .Case(
          [&](MapType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "mapClear", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](SliceType type)
          {
            const Value elemSizeValue = createElementSize(
              rewriter, loc, this->getTypeConverter(), type.getElementType());
            const auto runtimeCallResults = createRuntimeCall(
              rewriter,
              loc,
              "sliceClear",
              this->getTypeConverter(),
              { operands[0], elemSizeValue });
            rewriter.replaceOp(op, runtimeCallResults);
          });
    }
    else if (callee == "close")
    {
      createRuntimeCall(rewriter, loc, "channelClose", this->getTypeConverter(), { operands[0] });
      rewriter.eraseOp(op);
    }
    else if (callee == "copy")
    {
      const auto srcType = mlir::go::baseType(op.getOperandTypes()[1]);
      llvm::TypeSwitch<Type>(srcType)
        .Case(
          [&](SliceType type)
          {
            const Value elemSizeValue = createElementSize(
              rewriter, loc, this->getTypeConverter(), type.getElementType());
            const auto runtimeCallResults = createRuntimeCall(
              rewriter,
              loc,
              "sliceCopy",
              this->getTypeConverter(),
              { operands[0], operands[1], elemSizeValue });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](StringType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter,
              loc,
              "sliceCopyString",
              this->getTypeConverter(),
              { operands[0], operands[1] });
            rewriter.replaceOp(op, runtimeCallResults);
          });
    }
    else if (callee == "delete")
    {
      // Store the key value on the stack.
      Value sizeValue = mlir::LLVM::ConstantOp::create(rewriter, loc, this->getIntPtrType(), 1);
      Value keyValue =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, operands[1].getType(), sizeValue);

      // Only store if key type is non-zero-sized
      if (const auto size = dataLayout.getTypeSize(operands[1].getType()).getFixedValue(); size > 0)
      {
        mlir::LLVM::StoreOp::create(rewriter, loc, operands[1], keyValue);
      }

      createRuntimeCall(
        rewriter, loc, "mapDelete", this->getTypeConverter(), { operands[0], keyValue });
      rewriter.eraseOp(op);
    }
    else if (callee == "len")
    {
      const auto inputType = mlir::go::baseType(op.getOperandTypes()[0]);
      llvm::TypeSwitch<Type>(inputType)
        .Case(
          [&](ArrayType type)
          { rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, intType, type.getLength()); })
        .Case(
          [&](ChanType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "channelLen", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](MapType type)
          {
            const auto runtimeCallResults =
              createRuntimeCall(rewriter, loc, "mapLen", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](SliceType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "sliceLen", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](StringType type)
          {
            const auto runtimeCallResults = createRuntimeCall(
              rewriter, loc, "stringLen", this->getTypeConverter(), { operands[0] });
            rewriter.replaceOp(op, runtimeCallResults);
          });
    }
    else if (callee == "make")
    {
      const auto resultType = op.getResultTypes()[0];
      TypeSwitch<Type>(resultType)
        .Case(
          [&](ChanType chanType)
          {
            SmallVector<Value> args;
            args.reserve(2);
            const auto chanTypeInfo = createTypeInfo(
              rewriter, module, loc, chanType, goConverter(this->getTypeConverter()));
            const Value chanTypeInfoValue =
              mlir::LLVM::AddressOfOp::create(rewriter, loc, chanTypeInfo);
            args.push_back(chanTypeInfoValue);

            if (op.getNumOperands() == 0)
            {
              const Value capacityValue = mlir::LLVM::ConstantOp::create(rewriter, loc, intType, 0);
              args.push_back(capacityValue);
            }
            else
            {
              const auto goIntType =
                mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);
              const Value capacityValue = convertIndex(
                rewriter,
                dataLayout,
                this->getTypeConverter(),
                operands[0],
                op.getOperand(0).getType(),
                goIntType,
                loc);
              args.push_back(capacityValue);
            }

            const auto runtimeCallResults =
              createRuntimeCall(rewriter, loc, "channelMake", this->getTypeConverter(), args);
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](MapType mapType)
          {
            SmallVector<Value> args;
            args.reserve(3);
            auto keyTypeInfoGlobalOp = createTypeInfo(
              rewriter, module, loc, mapType.getKeyType(), goConverter(this->getTypeConverter()));
            Value keyTypeInfoValue =
              mlir::LLVM::AddressOfOp::create(rewriter, loc, keyTypeInfoGlobalOp);
            args.push_back(keyTypeInfoValue);

            auto elementTypeInfoGlobalOp = createTypeInfo(
              rewriter, module, loc, mapType.getValueType(), goConverter(this->getTypeConverter()));
            Value elementTypeInfoValue =
              mlir::LLVM::AddressOfOp::create(rewriter, loc, elementTypeInfoGlobalOp);
            args.push_back(elementTypeInfoValue);

            if (op.getNumOperands() == 0)
            {
              Value capacityValue = mlir::LLVM::ConstantOp::create(rewriter, loc, intType, 0);
              args.push_back(capacityValue);
            }
            else
            {
              const auto goIntType =
                mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);
              const Value capacityValue = convertIndex(
                rewriter,
                dataLayout,
                this->getTypeConverter(),
                operands[0],
                op.getOperand(0).getType(),
                goIntType,
                loc);
              args.push_back(capacityValue);
            }

            const auto runtimeCallResults =
              createRuntimeCall(rewriter, loc, "mapMake", this->getTypeConverter(), args);
            rewriter.replaceOp(op, runtimeCallResults);
          })
        .Case(
          [&](SliceType sliceType)
          {
            SmallVector<Value> args;
            args.reserve(3);
            args.push_back(createElementSize(
              rewriter, loc, this->getTypeConverter(), sliceType.getElementType()));

            const auto goIntType =
              mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);
            const Value lengthValue = convertIndex(
              rewriter,
              dataLayout,
              this->getTypeConverter(),
              operands[0],
              op.getOperand(0).getType(),
              goIntType,
              loc);
            args.push_back(lengthValue);

            if (op.getNumOperands() == 1)
            {
              args.push_back(lengthValue);
            }
            else
            {
              const Value capacityValue = convertIndex(
                rewriter,
                dataLayout,
                this->getTypeConverter(),
                operands[1],
                op.getOperand(1).getType(),
                goIntType,
                loc);
              args.push_back(capacityValue);
            }

            const char* makeFn =
              typeContainsPointers(sliceType.getElementType()) ? "sliceMake" : "sliceMakeNoscan";
            const auto runtimeCallResults =
              createRuntimeCall(rewriter, loc, makeFn, this->getTypeConverter(), args);
            rewriter.replaceOp(op, runtimeCallResults);
          });
    }
    else if (callee == "max" || callee == "min")
    {
      const auto originalOperandType = mlir::go::baseType(op.getOperand(0).getType());

      Value current = operands[0];
      for (size_t i = 1; i < operands.size(); ++i)
      {
        const Value xValue = current;
        const Value yValue = operands[i];

        const Value cond =
          TypeSwitch<Type, Value>(originalOperandType)
            .Case(
              [&](mlir::go::IntegerType) -> Value
              {
                mlir::LLVM::ICmpPredicate predicate;
                if (callee == "max")
                {
                  predicate = isUnsigned(originalOperandType) ? mlir::LLVM::ICmpPredicate::ugt
                                                              : mlir::LLVM::ICmpPredicate::sgt;
                }
                else
                {
                  predicate = isUnsigned(originalOperandType) ? mlir::LLVM::ICmpPredicate::ult
                                                              : mlir::LLVM::ICmpPredicate::slt;
                }
                return mlir::LLVM::ICmpOp::create(
                  rewriter, loc, boolType, predicate, xValue, yValue);
              })
            .Case(
              [&](FloatType) -> Value
              {
                return mlir::LLVM::FCmpOp::create(
                  rewriter,
                  loc,
                  boolType,
                  callee == "max" ? mlir::LLVM::FCmpPredicate::ogt : mlir::LLVM::FCmpPredicate::olt,
                  xValue,
                  yValue);
              })
            .Case(
              [&](StringType) -> Value
              {
                const Value cmp = createRuntimeCall(
                  rewriter, loc, "stringCmp", this->getTypeConverter(), { xValue, yValue })[0];
                const Value zero = mlir::LLVM::ConstantOp::create(
                  rewriter, loc, cmp.getType(), rewriter.getIntegerAttr(cmp.getType(), 0));
                const auto predicate =
                  callee == "max" ? mlir::LLVM::ICmpPredicate::sgt : mlir::LLVM::ICmpPredicate::slt;
                return mlir::LLVM::ICmpOp::create(rewriter, loc, boolType, predicate, cmp, zero);
              });

        current = mlir::LLVM::SelectOp::create(rewriter, loc, cond, xValue, yValue);
      }

      rewriter.replaceOp(op, { current });
    }
    else if (callee == "new")
    {
      // This case should be handled by the heap escape pass.
      assert(false && "unreachable");
    }
    else if (callee == "panic")
    {
      createRuntimeCall(rewriter, loc, "_panic", this->getTypeConverter(), { operands[0] });
      rewriter.eraseOp(op);
    }
    else if (callee == "print" || callee == "println")
    {
      const bool isPrintln = (callee == "println");
      const auto tc = this->getTypeConverter();
      const auto i64Ty = rewriter.getI64Type();
      const auto uintptrTy = mlir::IntegerType::get(this->getContext(), tc->getPointerBitwidth());

      for (size_t i = 0; i < operands.size(); ++i)
      {
        if (isPrintln && i > 0)
        {
          createRuntimeCall(rewriter, loc, "printSpace", tc, {});
        }

        const mlir::Type origType = mlir::go::baseType(op.getOperand(i).getType());
        mlir::Value val = operands[i];

        if (mlir::go::isa<mlir::go::BooleanType>(origType))
        {
          createRuntimeCall(rewriter, loc, "printBool", tc, { val });
        }
        else if (mlir::go::isa<mlir::go::IntegerType>(origType))
        {
          const auto srcIntTy = mlir::cast<mlir::IntegerType>(val.getType());
          const bool unsig = mlir::go::isUnsigned(origType);
          mlir::Value arg64 = val;
          if (srcIntTy.getWidth() < 64)
          {
            arg64 = unsig
                      ? Value(mlir::LLVM::ZExtOp::create(rewriter, loc, i64Ty, val))
                      : Value(mlir::LLVM::SExtOp::create(rewriter, loc, i64Ty, val));
          }
          createRuntimeCall(rewriter, loc, unsig ? "printUint64" : "printInt64", tc, { arg64 });
        }
        else if (mlir::isa<mlir::Float32Type>(origType))
        {
          createRuntimeCall(rewriter, loc, "printFloat32", tc, { val });
        }
        else if (mlir::isa<mlir::Float64Type>(origType))
        {
          createRuntimeCall(rewriter, loc, "printFloat64", tc, { val });
        }
        else if (auto cplxTy = mlir::dyn_cast<mlir::ComplexType>(origType))
        {
          const bool is64 = mlir::isa<mlir::Float32Type>(cplxTy.getElementType());
          createRuntimeCall(rewriter, loc, is64 ? "printComplex64" : "printComplex128", tc, { val });
        }
        else if (mlir::go::isa<mlir::go::StringType>(origType))
        {
          createRuntimeCall(rewriter, loc, "printString", tc, { val });
        }
        else if (mlir::go::isa<mlir::go::SliceType>(origType))
        {
          createRuntimeCall(rewriter, loc, "printSliceHeader", tc, { val });
        }
        else if (mlir::go::isa<mlir::go::PointerType>(origType))
        {
          const Value p = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, val);
          createRuntimeCall(rewriter, loc, "printHexPtr", tc, { p });
        }
        else if (mlir::go::isa<mlir::go::MapType>(origType))
        {
          const Value stPtr =
            mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 0 });
          const Value p = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, stPtr);
          createRuntimeCall(rewriter, loc, "printHexPtr", tc, { p });
        }
        else if (mlir::go::isa<mlir::go::ChanType>(origType))
        {
          const Value stPtr =
            mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 2 });
          const Value p = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, stPtr);
          createRuntimeCall(rewriter, loc, "printHexPtr", tc, { p });
        }
        else if (mlir::go::isa<mlir::go::FunctionType>(origType))
        {
          mlir::Value fnPtr = val;
          if (mlir::isa<mlir::LLVM::LLVMStructType>(fnPtr.getType()))
          {
            fnPtr = mlir::LLVM::ExtractValueOp::create(rewriter, loc, fnPtr, ArrayRef<int64_t>{ 0 });
          }
          const Value p = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, fnPtr);
          createRuntimeCall(rewriter, loc, "printHexPtr", tc, { p });
        }
        else if (auto structTy = mlir::go::dyn_cast<mlir::go::GoStructType>(origType))
        {
          // Go function values are lowered as runtime._func ({ ptr fn, ptr args, int }).
          if (structTy.getNumFields() > 0 && mlir::go::isa<mlir::go::PointerType>(structTy.getFieldType(0)))
          {
            const Value fnPtr =
              mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 0 });
            const Value p = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, fnPtr);
            createRuntimeCall(rewriter, loc, "printHexPtr", tc, { p });
          }
        }
        else if (mlir::go::isa<mlir::go::InterfaceType>(origType))
        {
          if (!isNonEmptyInterface(op.getOperand(i).getType()))
          {
            createRuntimeCall(rewriter, loc, "printAny", tc, { val });
          }
          else
          {
            const Value dataPtr =
              mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 0 });
            const Value itabPtr =
              mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 1 });
            const Value tInt = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, itabPtr);
            const Value dInt = mlir::LLVM::PtrToIntOp::create(rewriter, loc, uintptrTy, dataPtr);
            createRuntimeCall(rewriter, loc, "printIfaceTuple", tc, { tInt, dInt });
          }
        }
      }

      if (isPrintln)
      {
        createRuntimeCall(rewriter, loc, "printNL", tc, {});
      }
      rewriter.eraseOp(op);
    }
    else if (callee == "recover")
    {
      const auto uintptrType =
        mlir::IntegerType::get(this->getContext(), this->getTypeConverter()->getPointerBitwidth());
      const Value callerPC = emitReturnAddress(rewriter, goConv, loc, uintptrType);
      const auto runtimeCallResults =
        createRuntimeCall(rewriter, loc, "_recover", this->getTypeConverter(), { callerPC });
      for (size_t i = 0; i < runtimeCallResults.size(); ++i)
      {
        rewriter.replaceAllUsesWith(op.getResult(i), runtimeCallResults[i]);
      }
    }
    else if (callee == "unsafe.Add")
    {
      const auto originalOffsetType = op.getOperand(1).getType();
      const auto expectedOffsetType =
        mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Uintptr);
      const mlir::Value offsetValue = convert(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        operands[1],
        originalOffsetType,
        expectedOffsetType,
        loc);
      Value addrValue =
        mlir::LLVM::PtrToIntOp::create(rewriter, loc, this->getIntPtrType(), operands[0]);
      addrValue = mlir::LLVM::AddOp::create(rewriter, loc, addrValue, offsetValue);
      rewriter.replaceOpWithNewOp<mlir::LLVM::IntToPtrOp>(op, ptrType, addrValue);
    }
    else if (callee == "unsafe.Alignof")
    {
      const auto inputType = operands[0].getType();
      const auto value = dataLayout.getTypeABIAlignment(inputType);
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, resultTypes[0], value);
    }
    else if (callee == "unsafe.Offsetof")
    {
      const auto structType = mlir::go::dyn_cast<GoStructType>(op.getOperand(0).getType());
      int64_t idx = 0;
      if (auto constOp = operands[1].getDefiningOp<mlir::LLVM::ConstantOp>())
      {
        if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constOp.getValue()))
        {
          idx = intAttr.getInt();
        }
      }
      const auto value = structType.getFieldOffset(dataLayout, idx);
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, resultTypes[0], value);
    }
    else if (callee == "unsafe.Sizeof")
    {
      const auto inputType = operands[0].getType();
      const auto value = dataLayout.getTypeSize(inputType);
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, resultTypes[0], value);
    }
    else if (callee == "unsafe.Slice")
    {
      const auto originalLenType = op.getOperand(1).getType();
      const auto expectedLenType =
        mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);
      const mlir::Value lenValue = convertIndex(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        operands[1],
        originalLenType,
        expectedLenType,
        loc);
      uint64_t elemSize = 0;
      if (auto ptrGoType = mlir::dyn_cast<PointerType>(mlir::go::baseType(op.getOperand(0).getType()));
          ptrGoType && ptrGoType.getElementType().has_value())
      {
        const auto elemLLVMType =
          this->getTypeConverter()->convertType(*ptrGoType.getElementType());
        elemSize = dataLayout.getTypeSize(elemLLVMType);
      }
      const mlir::Value elemSizeVal =
        mlir::LLVM::ConstantOp::create(rewriter, loc, this->getIntPtrType(), elemSize);
      const auto runtimeCallResults = createRuntimeCall(
        rewriter, loc, "slice", this->getTypeConverter(), { operands[0], lenValue, elemSizeVal });
      rewriter.replaceOp(op, runtimeCallResults);
    }
    else if (callee == "unsafe.SliceData")
    {
      const auto runtimeCallResults =
        createRuntimeCall(rewriter, loc, "sliceData", this->getTypeConverter(), { operands[0] });
      rewriter.replaceOp(op, runtimeCallResults);
    }
    else if (callee == "unsafe.String")
    {
      const auto originalIndexType = op.getOperand(1).getType();
      const auto expectedIndexType =
        mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);

      const mlir::Value indexValue = convertIndex(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        operands[1],
        originalIndexType,
        expectedIndexType,
        loc);

      const auto runtimeCallResults = createRuntimeCall(
        rewriter, loc, "stringFromPointer", this->getTypeConverter(), { operands[0], indexValue });
      rewriter.replaceOp(op, runtimeCallResults);
    }
    else if (callee == "unsafe.StringData")
    {
      const auto runtimeCallResults =
        createRuntimeCall(rewriter, loc, "stringData", this->getTypeConverter(), { operands[0] });
      rewriter.replaceOp(op, runtimeCallResults);
    }
    else
    {
      return failure();
    }
    return success();
  }
};

struct CallIndirectOpLowering : public ConvertOpToLLVMPattern<CallIndirectOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    CallIndirectOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    SmallVector<Type, 1> convertedResultTypes;
    if (failed(typeConverter->convertTypes(op.getResultTypes(), convertedResultTypes)))
    {
      return failure();
    }

    mlir::SmallVector<mlir::Type, 1> resultTypes;
    if (convertedResultTypes.size() > 1)
    {
      resultTypes.push_back(
        mlir::LLVM::LLVMStructType::getLiteral(this->getContext(), convertedResultTypes));
    }
    else
    {
      resultTypes = convertedResultTypes;
    }

    SmallVector<Value> operands;
    operands.reserve(op.getNumOperands());

    operands.push_back(adaptor.getCallee());
    llvm::append_range(operands, adaptor.getCalleeOperands());

    auto callOp = mlir::LLVM::CallOp::create(rewriter, op.getLoc(), resultTypes, operands);
    callOp.getProperties().operandSegmentSizes = { { static_cast<int32_t>(operands.size()), 0 } };
    callOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
    const auto callResult = callOp.getResult();

    if (convertedResultTypes.size() > 1)
    {
      // Extract result values from result pack.
      mlir::SmallVector<mlir::Value, 4> results;
      for (int64_t i = 0; i < static_cast<int64_t>(convertedResultTypes.size()); i++)
      {
        const auto extractResultType = convertedResultTypes[i];
        const mlir::Value result = mlir::LLVM::ExtractValueOp::create(
          rewriter, op.getLoc(), extractResultType, callResult, i);
        results.push_back(result);
      }

      // Replace the original operation uses with the extracted result values.
      rewriter.replaceOp(op, results);
    }
    else
    {
      rewriter.replaceOp(op, callOp);
    }

    return success();
  }
};

struct ChangeInterfaceOpLowering : ConvertOpToLLVMPattern<ChangeInterfaceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ChangeInterfaceOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const mlir::Type srcType = op.getValue().getType();
    const mlir::Type dstType = op.getType();
    const bool srcNonEmpty = isNonEmptyInterface(srcType);
    const bool dstNonEmpty = isNonEmptyInterface(dstType);

    if ((!srcNonEmpty && !dstNonEmpty) || srcType == dstType)
    {
      rewriter.replaceOp(op, adaptor.getValue());
      return success();
    }

    if (srcNonEmpty && !dstNonEmpty)
    {
      // Non-empty interface {value, *_itab} -> empty interface {value, *_type}.
      auto results = createRuntimeCall(
        rewriter, loc, "ifaceToEface", this->getTypeConverter(), { adaptor.getValue() });
      rewriter.replaceOp(op, results);
      return success();
    }

    const auto& goConv = goConverter(this->getTypeConverter());
    const auto module = goConv.getModule();
    auto interGlobal = createTypeInfo(rewriter, module, loc, dstType, goConv);
    const Value interPtr = mlir::LLVM::AddressOfOp::create(rewriter, loc, interGlobal);

    const std::string helper = srcNonEmpty ? "ifaceToIface" : "efaceToIface";
    auto results = createRuntimeCall(
      rewriter, loc, helper, this->getTypeConverter(), { adaptor.getValue(), interPtr });
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ChanOfStateOpLowering : ConvertOpToLLVMPattern<ChanOfStateOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ChanOfStateOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    const auto chanType = mlir::go::cast<ChanType>(mlir::go::baseType(op.getType()));
    const auto resultT =
      mlir::dyn_cast<mlir::LLVM::LLVMStructType>(this->getTypeConverter()->convertType(op.getType()));
    if (!resultT || resultT.getBody().size() != 3)
    {
      return op->emitOpError("expected a {capacity, chanType, state} channel struct");
    }

    const auto intT = resultT.getBody()[0];
    const Value capVal = mlir::LLVM::ConstantOp::create(
      rewriter, loc, intT, rewriter.getIntegerAttr(intT, op.getCapacity()));

    const auto chanTypeInfo = createTypeInfo(
      rewriter, module, loc, chanType, goConverter(this->getTypeConverter()));
    const Value chanTypeAddr =
      mlir::LLVM::AddressOfOp::create(rewriter, loc, chanTypeInfo);

    Value result = mlir::LLVM::UndefOp::create(rewriter, loc, resultT);
    result = mlir::LLVM::InsertValueOp::create(
      rewriter, loc, result, capVal, ArrayRef<int64_t>{ 0 });
    result = mlir::LLVM::InsertValueOp::create(
      rewriter, loc, result, chanTypeAddr, ArrayRef<int64_t>{ 1 });
    result = mlir::LLVM::InsertValueOp::create(
      rewriter, loc, result, adaptor.getState(), ArrayRef<int64_t>{ 2 });
    rewriter.replaceOp(op, result);
    return success();
  }
};

// Returns true when a channel element type is a 4-byte non-pointer scalar
// (int32, uint32, float32, or 32-bit int/uint/uintptr) eligible for the
// register-passed runtime.channelSend4 / runtime.channelReceive4 fast paths.
static bool isFast4ChanElem(mlir::Type elemType, unsigned ptrWidth)
{
  const mlir::Type base = mlir::go::baseType(elemType);
  if (auto intTy = mlir::dyn_cast<mlir::go::IntegerType>(base))
  {
    const auto w = intTy.getWidth();
    if (w.has_value())
      return *w == 32;
    return ptrWidth == 32;
  }
  return mlir::isa<mlir::Float32Type>(base);
}

struct ChanRangeOpLowering : public ConvertOpToLLVMPattern<ChanRangeOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    ChanRangeOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto ptrType = this->getPtrType();
    const auto block = op->getBlock();
    const auto typeConverter = this->getTypeConverter();
    const auto chanType = mlir::go::dyn_cast<ChanType>(mlir::go::baseType(op.getChannel().getType()));
    if (!chanType)
      return rewriter.notifyMatchFailure(op, "expected channel type");
    const auto elementType = typeConverter->convertType(chanType.getElementType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "failed to convert channel element type");

    mlir::Block* bodyBlock = op.getBodyBlock();
    mlir::Block* exitBlock = op.getExitBlock();

    // Convert the body block signature so it matches the lowered LLVM element type.
    if (bodyBlock->getNumArguments() > 0)
    {
      bool needsSignatureConversion = false;
      mlir::SmallVector<mlir::Type> convertedArgTypes;
      convertedArgTypes.reserve(bodyBlock->getNumArguments());

      for (auto [index, arg] : llvm::enumerate(bodyBlock->getArguments()))
      {
        mlir::Type convertedType =
          (index == 0) ? elementType : typeConverter->convertType(arg.getType());
        if (!convertedType)
          return rewriter.notifyMatchFailure(
            op, "failed to convert channel range body block argument type");
        if (convertedType != arg.getType())
          needsSignatureConversion = true;
        convertedArgTypes.push_back(convertedType);
      }

      if (needsSignatureConversion)
      {
        mlir::TypeConverter::SignatureConversion signatureConversion(
          bodyBlock->getNumArguments());
        for (auto [index, convertedType] : llvm::enumerate(convertedArgTypes))
          signatureConversion.addInputs(index, { convertedType });
        bodyBlock = rewriter.applySignatureConversion(
          bodyBlock, signatureConversion, typeConverter);
      }
    }

    const auto& dataLayout = goConverter(typeConverter).getMLIRDataLayout();
    const auto elemSize = dataLayout.getTypeSize(elementType).getFixedValue();
    // Do not test the body argument for uses: after a signature conversion it
    // is a new block argument whose uses the conversion driver has not
    // remapped yet, so it always looks unused and the received element would
    // be dropped. An unused load and slot are removed by LLVM anyway.
    const bool needValue = elemSize > 0 && bodyBlock->getNumArguments() > 0;

    if (isFast4ChanElem(chanType.getElementType(), typeConverter->getPointerBitwidth()))
    {
      const mlir::Value capVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 0 });
      const mlir::Value stateVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 2 });
      auto results = createRuntimeCall(
        rewriter, loc, "channelReceive4", typeConverter, { stateVal, capVal });
      rewriter.eraseOp(op);

      mlir::Value recvVal = results[0];
      mlir::Value okValue = results[1];
      if (mlir::isa<mlir::Float32Type>(elementType))
      {
        recvVal = mlir::LLVM::BitcastOp::create(rewriter, loc, elementType, recvVal);
      }

      SmallVector<mlir::Value> branchArgs;
      if (bodyBlock->getNumArguments() > 0)
      {
        branchArgs.push_back(recvVal);
      }

      mlir::LLVM::CondBrOp::create(
        rewriter,
        loc,
        okValue,
        bodyBlock,
        branchArgs,
        exitBlock,
        SmallVector<mlir::Value>{});
      return success();
    }

    mlir::Value recvValuePtr;
    if (needValue)
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&op->getParentRegion()->front());
      const mlir::Value oneValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
      recvValuePtr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, elementType, oneValue);
    }
    else
    {
      recvValuePtr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrType);
    }

    // Replace the range op with the respective runtime call.
    auto results = createRuntimeCall(
      rewriter, loc, "channelRange", typeConverter, { adaptor.getChannel(), recvValuePtr });
    rewriter.eraseOp(op);

    mlir::Value okValue = results[0];

    // Build the load block.
    mlir::Block* loadBlock;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      loadBlock = rewriter.createBlock(block->getParent(), std::next(block->getIterator()));
      SmallVector<mlir::Value> branchArgs;
      if (bodyBlock->getNumArguments() > 0)
      {
        Value value = needValue
                        ? Value(mlir::LLVM::LoadOp::create(rewriter, loc, elementType, recvValuePtr))
                        : Value(mlir::LLVM::ZeroOp::create(rewriter, loc, elementType));
        branchArgs.push_back(value);
      }
      mlir::LLVM::BrOp::create(rewriter, loc, branchArgs, bodyBlock);
    }

    // Conditionally branch to the load block if the range iteration was successful. Otherwise,
    // branch to the exit block.
    mlir::LLVM::CondBrOp::create(
      rewriter,
      loc,
      okValue,
      loadBlock,
      SmallVector<mlir::Value>{},
      exitBlock,
      SmallVector<mlir::Value>{});

    return success();
  }
};

struct ChanSelectOpLowering : ConvertOpToLLVMPattern<ChanSelectOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ChanSelectOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();

    const auto chanType = this->getTypeConverter()->convertType(lookUpRuntimeType(module, "chan"));
    const auto ptrType = this->getPtrType();
    const auto intType = this->getTypeConverter()->convertType(
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed));
    const auto boolType = rewriter.getI1Type();

    const mlir::Value zeroValue = mlir::LLVM::ConstantOp::create(rewriter, loc, intType, 0);

    // Prepare input arrays.
    const size_t caseCount = op.getChannel().size();
    const bool hasDefaultAttr = op.getHasDefault();

    // Fast path 0: `select { default: }` needs no runtime call.
    if (hasDefaultAttr && caseCount == 0)
    {
      mlir::LLVM::BrOp::create(rewriter, loc, op.getDefaultDest());
      rewriter.eraseOp(op);
      return success();
    }

    // Fast path 1: 1-case non-blocking select (`select { case ...: default: }`)
    // — including the primary ISR hot path. Avoids stack arrays and 8-arg calls.
    if (hasDefaultAttr && caseCount == 1)
    {
      const auto chanGoType =
        mlir::go::dyn_cast<ChanType>(mlir::go::baseType(op.getChannel()[0].getType()));
      const bool fast4 =
        chanGoType &&
        isFast4ChanElem(
          chanGoType.getElementType(), this->getTypeConverter()->getPointerBitwidth());
      const bool isSend = op.getSend()[0];
      const mlir::Value chanVal = adaptor.getChannel()[0];
      const mlir::Value elemVal = adaptor.getElem()[0];

      if (isSend)
      {
        mlir::Value sent;
        if (fast4)
        {
          const mlir::Value capVal =
            mlir::LLVM::ExtractValueOp::create(rewriter, loc, chanVal, ArrayRef<int64_t>{ 0 });
          const mlir::Value stateVal =
            mlir::LLVM::ExtractValueOp::create(rewriter, loc, chanVal, ArrayRef<int64_t>{ 2 });
          const mlir::Value sendVal =
            mlir::LLVM::LoadOp::create(rewriter, loc, rewriter.getI32Type(), elemVal);
          sent = createRuntimeCall(
            rewriter,
            loc,
            "channelTrySend4",
            this->getTypeConverter(),
            { stateVal, capVal, sendVal })[0];
        }
        else
        {
          sent = createRuntimeCall(
            rewriter,
            loc,
            "channelTrySend",
            this->getTypeConverter(),
            { chanVal, elemVal })[0];
        }
        mlir::LLVM::CondBrOp::create(rewriter, loc, sent, op.getCaseDests()[0], op.getDefaultDest());
        rewriter.eraseOp(op);
        return success();
      }

      if (fast4)
      {
        const mlir::Value capVal =
          mlir::LLVM::ExtractValueOp::create(rewriter, loc, chanVal, ArrayRef<int64_t>{ 0 });
        const mlir::Value stateVal =
          mlir::LLVM::ExtractValueOp::create(rewriter, loc, chanVal, ArrayRef<int64_t>{ 2 });
        auto results = createRuntimeCall(
          rewriter,
          loc,
          "channelTryRecv4",
          this->getTypeConverter(),
          { stateVal, capVal });
        const mlir::Value recvVal = results[0];
        const mlir::Value statusVal = results[1];
        const mlir::Value zeroI8 =
          mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI8Type(), 0);
        const mlir::Value isSelected = mlir::LLVM::ICmpOp::create(
          rewriter, loc, boolType, mlir::LLVM::ICmpPredicate::ne, statusVal, zeroI8);

        const bool hasElemSlot =
          mlir::go::cast<PointerType>(op.getElem()[0].getType()).getElementType().has_value();
        const bool hasRecvOkSlot =
          mlir::go::cast<PointerType>(op.getRecvOk().getType()).getElementType().has_value();

        if (!hasElemSlot && !hasRecvOkSlot)
        {
          mlir::LLVM::CondBrOp::create(
            rewriter, loc, isSelected, op.getCaseDests()[0], op.getDefaultDest());
        }
        else
        {
          mlir::Block* storeBlock;
          {
            mlir::OpBuilder::InsertionGuard guard(rewriter);
            storeBlock = rewriter.createBlock(op.getCaseDests()[0]);
            if (hasElemSlot)
            {
              mlir::LLVM::StoreOp::create(rewriter, loc, recvVal, elemVal);
            }
            if (hasRecvOkSlot)
            {
              const mlir::Value twoI8 =
                mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI8Type(), 2);
              const mlir::Value okVal = mlir::LLVM::ICmpOp::create(
                rewriter, loc, boolType, mlir::LLVM::ICmpPredicate::eq, statusVal, twoI8);
              mlir::LLVM::StoreOp::create(rewriter, loc, okVal, adaptor.getRecvOk());
            }
            mlir::LLVM::BrOp::create(rewriter, loc, op.getCaseDests()[0]);
          }
          mlir::LLVM::CondBrOp::create(rewriter, loc, isSelected, storeBlock, op.getDefaultDest());
        }
        rewriter.eraseOp(op);
        return success();
      }

      const mlir::Value got = createRuntimeCall(
        rewriter,
        loc,
        "channelTryRecv",
        this->getTypeConverter(),
        { chanVal, elemVal, adaptor.getRecvOk() })[0];
      mlir::LLVM::CondBrOp::create(rewriter, loc, got, op.getCaseDests()[0], op.getDefaultDest());
      rewriter.eraseOp(op);
      return success();
    }

    const bool needReadyArr = !hasDefaultAttr && caseCount > 2;
    const bool needWaiterArr = !hasDefaultAttr && caseCount > 0;

    mlir::Value arrSize;
    mlir::Value chanArr;
    mlir::Value sendArr;
    mlir::Value elemArr;
    mlir::Value readyArr;
    mlir::Value waiterArr;

    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&op->getParentRegion()->front());
      arrSize = mlir::LLVM::ConstantOp::create(rewriter, loc, intType, caseCount);
      chanArr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, chanType, arrSize);
      sendArr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, boolType, arrSize);
      elemArr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, arrSize);
      if (needReadyArr)
      {
        readyArr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, intType, arrSize);
      }
      else
      {
        readyArr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrType);
      }
      if (needWaiterArr)
      {
        const mlir::Value waiterWords =
          mlir::LLVM::ConstantOp::create(rewriter, loc, intType, 1 + caseCount * 6);
        waiterArr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, waiterWords);
      }
      else
      {
        waiterArr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrType);
      }
    }

    for (size_t i = 0; i < caseCount; ++i)
    {
      const mlir::Value chanAddr = mlir::LLVM::GEPOp::create(
        rewriter,
        loc,
        ptrType,
        chanType,
        chanArr,
        mlir::SmallVector<mlir::LLVM::GEPArg>{ static_cast<int32_t>(i) });
      mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getChannel()[i], chanAddr);

      const mlir::Value sendAddr = mlir::LLVM::GEPOp::create(
        rewriter,
        loc,
        ptrType,
        boolType,
        sendArr,
        mlir::SmallVector<mlir::LLVM::GEPArg>{ static_cast<int32_t>(i) });
      const mlir::Value constValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, boolType, op.getSend()[i] ? 1 : 0);
      mlir::LLVM::StoreOp::create(rewriter, loc, constValue, sendAddr);

      const mlir::Value elemAddr = mlir::LLVM::GEPOp::create(
        rewriter,
        loc,
        ptrType,
        ptrType,
        elemArr,
        mlir::SmallVector<mlir::LLVM::GEPArg>{ static_cast<int32_t>(i) });
      mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getElem()[i], elemAddr);
    }

    // Replace the operation with the channel select runtime call.
    const mlir::Value hasDefault =
      mlir::LLVM::ConstantOp::create(rewriter, loc, boolType, hasDefaultAttr ? 1 : 0);
    const auto result = createRuntimeCall(
      rewriter,
      loc,
      "channelSelect",
      this->getTypeConverter(),
      { chanArr, sendArr, elemArr, readyArr, waiterArr, arrSize, hasDefault, adaptor.getRecvOk() })[0];

    // Create a compare block for each case.
    SmallVector<mlir::Block*> caseCmpBlocks;
    caseCmpBlocks.reserve(op.getCaseDests().size());
    for (const auto& caseDest : op.getCaseDests())
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      auto block = rewriter.createBlock(caseDest);
      caseCmpBlocks.push_back(block);
    }

    if (op.getHasDefault())
    {
      mlir::Block* defaultCmpBlock;
      {
        mlir::OpBuilder::InsertionGuard guard(rewriter);
        mlir::Block* successor = op.getExitDest();
        if (!caseCmpBlocks.empty())
        {
          successor = caseCmpBlocks[0];
        }

        // A negative result means branch to the default block.
        defaultCmpBlock =
          rewriter.createBlock(op->getParentRegion(), std::next(op->getBlock()->getIterator()));
        constexpr auto predicate = mlir::LLVM::ICmpPredicate::slt;
        const mlir::Value condition =
          mlir::LLVM::ICmpOp::create(rewriter, loc, boolType, predicate, result, zeroValue);
        mlir::LLVM::CondBrOp::create(rewriter, loc, condition, op.getDefaultDest(), successor);
      }
      mlir::LLVM::BrOp::create(rewriter, loc, defaultCmpBlock);
    }
    else if (!op.getCaseDests().empty())
    {
      // Branch to the first case index compare block.
      mlir::LLVM::BrOp::create(rewriter, loc, caseCmpBlocks[0]);
    }
    else
    {
      // This should be unreachable, but a terminator is required.
      mlir::LLVM::BrOp::create(rewriter, loc, op.getExitDest());
    }

    for (size_t i = 0; i < op.getCaseDests().size(); i++)
    {
      mlir::Block* dest = op.getCaseDests()[i];
      mlir::Block* successor = op.getExitDest();
      if (i + 1 < caseCmpBlocks.size())
      {
        successor = caseCmpBlocks[i + 1];
      }

      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(caseCmpBlocks[i]);
      const mlir::Value caseIndex = mlir::LLVM::ConstantOp::create(rewriter, loc, intType, i);
      constexpr auto predicate = mlir::LLVM::ICmpPredicate::eq;
      const mlir::Value condition =
        mlir::LLVM::ICmpOp::create(rewriter, loc, boolType, predicate, result, caseIndex);
      mlir::LLVM::CondBrOp::create(rewriter, loc, condition, dest, successor);
    }

    // Erase last: the code above still reads the op's successors and block.
    rewriter.eraseOp(op);
    return success();
  }
};

struct ChanSendOpLowering : ConvertOpToLLVMPattern<ChanSendOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ChanSendOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto ptrType = this->getPtrType();
    const auto elementType = adaptor.getValue().getType();
    const auto chanType =
      mlir::go::dyn_cast<ChanType>(mlir::go::baseType(op.getChannel().getType()));

    if (chanType && isFast4ChanElem(chanType.getElementType(), this->getTypeConverter()->getPointerBitwidth()))
    {
      const mlir::Value capVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 0 });
      const mlir::Value stateVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 2 });
      mlir::Value sendVal = adaptor.getValue();
      if (mlir::isa<mlir::Float32Type>(sendVal.getType()))
      {
        sendVal = mlir::LLVM::BitcastOp::create(rewriter, loc, rewriter.getI32Type(), sendVal);
      }
      createRuntimeCall(
        rewriter,
        loc,
        "channelSend4",
        this->getTypeConverter(),
        { stateVal, capVal, sendVal });
      rewriter.eraseOp(op);
      return success();
    }

    // Copy the value into a new stack allocation.
    mlir::Value sendValuePtr;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&op->getParentRegion()->front());
      const mlir::Value oneValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);

      // TODO: Eliminate this copy be requiring a pointer value be passed to the send operation.
      sendValuePtr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, elementType, oneValue);
    }

    // Only store if element type is non-zero-sized
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    if (const auto size = dataLayout.getTypeSize(elementType).getFixedValue(); size > 0)
    {
      mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getValue(), sendValuePtr);
    }

    // Replace the operation with the channel send runtime call.
    const auto result = createRuntimeCall(
      rewriter,
      loc,
      "channelSend",
      this->getTypeConverter(),
      { adaptor.getChannel(), sendValuePtr });
    rewriter.eraseOp(op);

    return success();
  }
};

struct ChanRecvOpLowering : ConvertOpToLLVMPattern<ChanRecvOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ChanRecvOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto ptrType = this->getPtrType();
    const auto chanType =
      mlir::go::cast<mlir::go::ChanType>(mlir::go::baseType(op.getChannel().getType()));
    const auto elementType = this->getTypeConverter()->convertType(chanType.getElementType());
    const auto boolType = rewriter.getI1Type();
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    const auto elemSize = dataLayout.getTypeSize(elementType).getFixedValue();
    const bool needValue = elemSize > 0 && !op.getResult().use_empty();

    if (isFast4ChanElem(chanType.getElementType(), this->getTypeConverter()->getPointerBitwidth()))
    {
      const mlir::Value capVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 0 });
      const mlir::Value stateVal =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getChannel(), ArrayRef<int64_t>{ 2 });
      auto results = createRuntimeCall(
        rewriter,
        loc,
        "channelReceive4",
        this->getTypeConverter(),
        { stateVal, capVal });
      mlir::Value recvVal = results[0];
      const mlir::Value okValue = results[1];
      if (mlir::isa<mlir::Float32Type>(elementType))
      {
        recvVal = mlir::LLVM::BitcastOp::create(rewriter, loc, elementType, recvVal);
      }
      SmallVector<mlir::Value, 2> out{ recvVal };
      if (op.getNumResults() == 2)
      {
        out.push_back(okValue);
      }
      rewriter.replaceOp(op, out);
      return success();
    }

    mlir::Value recvValuePtr;
    if (needValue)
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&op->getParentRegion()->front());
      const mlir::Value oneValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
      recvValuePtr = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, elementType, oneValue);
    }
    else
    {
      recvValuePtr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrType);
    }

    // Both `v := <-ch` and `v, ok := <-ch` are blocking receives in Go.
    const mlir::Value blockValue = mlir::LLVM::ConstantOp::create(rewriter, loc, boolType, 1);

    // Replace the operation with the channel receive runtime call.
    auto runtimeCallResults = createRuntimeCall(
      rewriter,
      loc,
      "channelReceive",
      this->getTypeConverter(),
      { adaptor.getChannel(), recvValuePtr, blockValue });
    const mlir::Value okValue = runtimeCallResults[0];

    if (!needValue)
    {
      const mlir::Value zero = mlir::LLVM::ZeroOp::create(rewriter, loc, elementType);
      SmallVector<mlir::Value, 2> results{ zero };
      if (op.getNumResults() == 2)
      {
        results.push_back(okValue);
      }
      rewriter.replaceOp(op, results);
      return success();
    }

    // Only load from recvValuePtr when ok is true; when a channel is closed,
    // channelReceive returns false and Go requires the zero value of the
    // element type.
    mlir::Block* exitBlock = rewriter.splitBlock(op->getBlock(), std::next(op->getIterator()));
    exitBlock->addArgument(elementType, loc);

    mlir::Block* trueBlock;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      trueBlock = rewriter.createBlock(op->getParentRegion(), exitBlock->getIterator());
      const mlir::Value value =
        mlir::LLVM::LoadOp::create(rewriter, loc, elementType, recvValuePtr);
      mlir::LLVM::BrOp::create(rewriter, loc, mlir::SmallVector<mlir::Value>{ value }, exitBlock);
    }

    mlir::Block* falseBlock;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      falseBlock = rewriter.createBlock(op->getParentRegion(), std::next(trueBlock->getIterator()));
      const mlir::Value zero = mlir::LLVM::ZeroOp::create(rewriter, loc, elementType);
      mlir::LLVM::BrOp::create(rewriter, loc, mlir::SmallVector<mlir::Value>{ zero }, exitBlock);
    }

    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(op);
      mlir::LLVM::CondBrOp::create(rewriter, loc, okValue, trueBlock, falseBlock);
    }

    SmallVector<mlir::Value, 4> results;
    results.push_back(exitBlock->getArgument(0));
    if (op.getNumResults() == 2)
    {
      results.push_back(okValue);
    }

    rewriter.replaceOp(op, results);

    return success();
  }
};

struct ConstantDeclOpLowering : ConvertOpToLLVMPattern<ConstantDeclOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ConstantDeclOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto fusedLoc =
      loc->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DILocalVariableAttr>>();
    if (!fusedLoc)
    {
      rewriter.eraseOp(op);
      return success();
    }

    auto* ctx = rewriter.getContext();
    const auto localVarAttr = fusedLoc.getMetadata();
    const auto emptyExpr =
      mlir::LLVM::DIExpressionAttr::get(ctx, ArrayRef<mlir::LLVM::DIExpressionElemAttr>{});

    auto makeFragExpr = [&](uint64_t offsetBits, uint64_t sizeBits) -> mlir::LLVM::DIExpressionAttr
    {
      SmallVector<mlir::LLVM::DIExpressionElemAttr, 1> ops{
        mlir::LLVM::DIExpressionElemAttr::get(
          ctx, llvm::dwarf::DW_OP_LLVM_fragment, ArrayRef<uint64_t>{ offsetBits, sizeBits })
      };
      return mlir::LLVM::DIExpressionAttr::get(ctx, ops);
    };

    mlir::Type goType = go::baseType(op.getConstType());
    if (const auto untypedT = mlir::dyn_cast<UntypedType>(goType))
    {
      if (untypedT.getBasicKind().getValue() == UntypedBasicKind::Integer)
      {
        goType = mlir::go::IntegerType::get(
          ctx,
          op->hasAttr("go.unsigned") ? mlir::go::IntegerType::Unsigned
                                     : mlir::go::IntegerType::Signed,
          64);
      }
      else
      {
        goType = untypedT.getDefaultType();
      }
    }

    if (!op.getValue())
    {
      rewriter.eraseOp(op);
      return success();
    }
    const auto valAttr = *op.getValue();
    if (const auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(valAttr))
    {
      if (mlir::isa<BooleanType>(goType))
      {
        const auto i8T = rewriter.getI8Type();
        const uint64_t bval = intAttr.getValue().isZero() ? 0 : 1;
        const mlir::Value cval =
          mlir::LLVM::ConstantOp::create(rewriter, loc, i8T, rewriter.getI8IntegerAttr(bval));
        mlir::LLVM::DbgValueOp::create(rewriter, loc, cval, localVarAttr, emptyExpr);
      }
      else
      {
        unsigned bitWidth = 64;
        bool isSignedInt = false;
        if (const auto goIntT = mlir::dyn_cast<mlir::go::IntegerType>(goType))
        {
          const auto llvmT = mlir::cast<mlir::IntegerType>(this->getTypeConverter()->convertType(goIntT));
          bitWidth = llvmT.getWidth();
          isSignedInt = goIntT.isSigned() && !op->hasAttr("go.unsigned");
        }
        else if (mlir::isa<PointerType>(goType))
        {
          bitWidth = this->getTypeConverter()->getPointerBitwidth();
        }
        const auto llvmIntT = mlir::IntegerType::get(ctx, bitWidth);
        llvm::APInt apVal = isSignedInt ? intAttr.getValue().sextOrTrunc(bitWidth)
                                        : intAttr.getValue().zextOrTrunc(bitWidth);
        const mlir::Value cval = mlir::LLVM::ConstantOp::create(
          rewriter, loc, llvmIntT, mlir::IntegerAttr::get(llvmIntT, apVal));
        mlir::LLVM::DbgValueOp::create(rewriter, loc, cval, localVarAttr, emptyExpr);
      }
    }
    else if (const auto floatAttr = mlir::dyn_cast<mlir::FloatAttr>(valAttr))
    {
      const mlir::Type floatT = goType.isF32() ? static_cast<mlir::Type>(rewriter.getF32Type())
                                               : static_cast<mlir::Type>(rewriter.getF64Type());
      llvm::APFloat apf = floatAttr.getValue();
      bool losesInfo = false;
      apf.convert(
        goType.isF32() ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble(),
        llvm::APFloat::rmNearestTiesToEven,
        &losesInfo);
      const mlir::Value cval = mlir::LLVM::ConstantOp::create(
        rewriter, loc, floatT, mlir::FloatAttr::get(floatT, apf));
      mlir::LLVM::DbgValueOp::create(rewriter, loc, cval, localVarAttr, emptyExpr);
    }
    else if (const auto complexAttr = mlir::dyn_cast<ComplexNumberAttr>(valAttr))
    {
      bool isC64 = false;
      if (const auto complexT = mlir::dyn_cast<mlir::ComplexType>(goType))
      {
        isC64 = complexT.getElementType().isF32();
      }
      const mlir::Type elemT = isC64 ? static_cast<mlir::Type>(rewriter.getF32Type())
                                     : static_cast<mlir::Type>(rewriter.getF64Type());
      const uint64_t elemBits = isC64 ? 32 : 64;
      llvm::APFloat realF = complexAttr.getReal().getValue();
      llvm::APFloat imagF = complexAttr.getImag().getValue();
      bool losesInfo = false;
      realF.convert(
        isC64 ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble(),
        llvm::APFloat::rmNearestTiesToEven,
        &losesInfo);
      imagF.convert(
        isC64 ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble(),
        llvm::APFloat::rmNearestTiesToEven,
        &losesInfo);
      const mlir::Value realV = mlir::LLVM::ConstantOp::create(
        rewriter, loc, elemT, mlir::FloatAttr::get(elemT, realF));
      const mlir::Value imagV = mlir::LLVM::ConstantOp::create(
        rewriter, loc, elemT, mlir::FloatAttr::get(elemT, imagF));
      mlir::LLVM::DbgValueOp::create(
        rewriter, loc, realV, localVarAttr, makeFragExpr(0, elemBits));
      mlir::LLVM::DbgValueOp::create(
        rewriter, loc, imagV, localVarAttr, makeFragExpr(elemBits, elemBits));
    }
    else if (const auto strAttr = mlir::dyn_cast<mlir::StringAttr>(valAttr))
    {
      const auto ptrBits = this->getTypeConverter()->getPointerBitwidth();
      const auto intT = this->getIndexType();
      const auto intBits = intT.getIntOrFloatBitWidth();
      const auto ptrT = this->getPtrType();
      const llvm::StringRef str = strAttr.getValue();
      if (str.empty())
      {
        const mlir::Value nullPtr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrT);
        const mlir::Value zeroLen = mlir::LLVM::ConstantOp::create(
          rewriter, loc, intT, rewriter.getIntegerAttr(intT, 0));
        mlir::LLVM::DbgValueOp::create(
          rewriter, loc, nullPtr, localVarAttr, makeFragExpr(0, ptrBits));
        mlir::LLVM::DbgValueOp::create(
          rewriter, loc, zeroLen, localVarAttr, makeFragExpr(ptrBits, intBits));
      }
      else if (auto module = op->getParentOfType<mlir::ModuleOp>())
      {
        const std::string cstrName = "cstr_" + std::to_string(stableHash(str));
        if (module.lookupSymbol(cstrName))
        {
          const mlir::Value strPtr =
            mlir::LLVM::AddressOfOp::create(rewriter, loc, ptrT, cstrName);
          const mlir::Value lenVal = mlir::LLVM::ConstantOp::create(
            rewriter, loc, intT, rewriter.getIntegerAttr(intT, str.size()));
          mlir::LLVM::DbgValueOp::create(
            rewriter, loc, strPtr, localVarAttr, makeFragExpr(0, ptrBits));
          mlir::LLVM::DbgValueOp::create(
            rewriter, loc, lenVal, localVarAttr, makeFragExpr(ptrBits, intBits));
        }
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct DebugValueOpLowering : ConvertOpToLLVMPattern<DebugValueOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    DebugValueOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    if (
      const auto fusedLoc =
        loc->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DILocalVariableAttr>>())
    {
      const auto emptyExpr = mlir::LLVM::DIExpressionAttr::get(
        rewriter.getContext(), ArrayRef<mlir::LLVM::DIExpressionElemAttr>{});
      mlir::LLVM::DbgValueOp::create(
        rewriter, loc, adaptor.getValue(), fusedLoc.getMetadata(), emptyExpr);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct LiteralOpLowering : ConvertOpToLLVMPattern<LiteralOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    LiteralOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto origResultType = go::underlyingType(op.getType());
    const auto resultType = this->getTypeConverter()->convertType(op.getType());
    const auto foldedValue = op.getValue();

    return mlir::TypeSwitch<mlir::Type, LogicalResult>(origResultType)
      .Case(
        [&](FloatType) -> LogicalResult
        {
          const auto value = mlir::dyn_cast<FloatAttr>(foldedValue);
          if (!value)
          {
            return op->emitOpError("expected FloatAttr for float literal");
          }
          rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
            op, resultType, rewriter.getFloatAttr(resultType, value.getValue()));
          return success();
        })
      .Case<mlir::go::IntegerType, mlir::IntegerType>(
        [&](auto) -> LogicalResult
        {
          const auto value = mlir::dyn_cast<IntegerAttr>(foldedValue);
          if (!value)
          {
            return op->emitOpError("expected IntegerAttr for integer literal");
          }
          const auto intType = mlir::cast<mlir::IntegerType>(resultType);
          const auto apval = value.getValue().zextOrTrunc(intType.getWidth());
          rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
            op, resultType, mlir::IntegerAttr::get(intType, apval));
          return success();
        })
      .Case(
        [&](BooleanType) -> LogicalResult
        {
          const auto value = mlir::dyn_cast<mlir::BoolAttr>(foldedValue);
          if (!value)
          {
            return op->emitOpError("expected BoolAttr for boolean literal");
          }
          rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
            op, resultType, rewriter.getIntegerAttr(resultType, value.getValue() ? 1 : 0));
          return success();
        })
      .Case(
        [&](ComplexType) -> LogicalResult
        {
          const auto value = mlir::dyn_cast<ComplexNumberAttr>(foldedValue);
          if (!value)
          {
            return op->emitOpError("expected ComplexNumberAttr for complex literal");
          }
          const auto structType = mlir::cast<mlir::LLVM::LLVMStructType>(resultType);
          const auto elemType = structType.getBody()[0];
          Value agg = mlir::LLVM::UndefOp::create(rewriter, loc, resultType);
          Value realV = mlir::LLVM::ConstantOp::create(
            rewriter, loc, elemType, rewriter.getFloatAttr(elemType, value.getReal().getValue()));
          Value imagV = mlir::LLVM::ConstantOp::create(
            rewriter, loc, elemType, rewriter.getFloatAttr(elemType, value.getImag().getValue()));
          agg = mlir::LLVM::InsertValueOp::create(rewriter, loc, agg, realV, ArrayRef<int64_t>{ 0 });
          agg = mlir::LLVM::InsertValueOp::create(rewriter, loc, agg, imagV, ArrayRef<int64_t>{ 1 });
          rewriter.replaceOp(op, agg);
          return success();
        })
      .Default([&](mlir::Type type)
               { return op->emitOpError("unhandled literal result type ") << type; });
  }
};

struct ConstantOpLowering : ConvertOpToLLVMPattern<ConstantOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ConstantOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto resultType = this->getTypeConverter()->convertType(op.getType());
    return mlir::TypeSwitch<mlir::Type, LogicalResult>(go::underlyingType(op.getType()))
      .Case(
        [&](StringType) -> LogicalResult
        {
          const auto strAttr = mlir::dyn_cast<StringAttr>(*op.getValue());
          const auto strLen = strAttr.size();
          if (strLen == 0)
          {
            rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(op, resultType);
            return success();
          }
          const auto strHash = stableHash(strAttr.strref());
          const std::string name = "cstr_" + std::to_string(strHash);

          auto pointerT = this->getPtrType();
          auto runeT = rewriter.getIntegerType(8);
          auto intT = this->getIntPtrType();
          const auto arrayT = mlir::LLVM::LLVMArrayType::get(runeT, strLen);

          const auto& goConv = goConverter(this->getTypeConverter());
          auto module = goConv.getModule();
          if (!goConv.hasSymbol(name))
          {
            mlir::OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(module.getBody());
            auto global = mlir::LLVM::GlobalOp::create(
              rewriter,
              loc,
              arrayT,
              /*isConstant=*/true,
              mlir::LLVM::Linkage::External,
              name,
              strAttr,
              /*alignment=*/0);
            if (auto sectionAttr = op->getAttrOfType<mlir::StringAttr>("go.section"))
            {
              if (!sectionAttr.getValue().empty())
                global.setSection(sectionAttr.getValue());
            }
            goConv.registerLLVMGlobal(name, global);
          }

          // A //sigo:align on an embedded file's variable aligns its bytes,
          // which every use of the same bytes shares.
          if (auto alignAttr = op->getAttrOfType<mlir::IntegerAttr>("go.alignment"))
          {
            if (auto global = goConv.lookupLLVMGlobal(name))
            {
              const uint64_t alignment = alignAttr.getValue().getZExtValue();
              if (alignment > global.getAlignment().value_or(0))
                global.setAlignment(alignment);
            }
          }

          // Get the pointer to the first character in the global string.
          Value globalPtr = mlir::LLVM::AddressOfOp::create(rewriter, loc, pointerT, name);
          Value addr = mlir::LLVM::GEPOp::create(
            rewriter, loc, pointerT, arrayT, globalPtr, ArrayRef<mlir::LLVM::GEPArg>{ 0, 0 });

          // Create the constant integer value representing this string's length.
          Value lenVal = mlir::LLVM::ConstantOp::create(
            rewriter,
            loc,
            this->getIntPtrType(),
            rewriter.getIntegerAttr(intT, static_cast<int64_t>(strAttr.strref().size())));

          // Create the string struct
          mlir::Value structValue = mlir::LLVM::UndefOp::create(rewriter, loc, resultType);
          structValue = mlir::LLVM::InsertValueOp::create(
            rewriter, loc, structValue, addr, ArrayRef<int64_t>{ 0 });
          structValue = mlir::LLVM::InsertValueOp::create(
            rewriter, loc, structValue, lenVal, ArrayRef<int64_t>{ 1 });

          // Replace the original operation with the string struct value.
          rewriter.replaceOp(op, structValue);
          return success();
        })
      .Default([&](mlir::Type type)
               { return op->emitOpError("unhandled constant result type") << type; });
  }
};

static mlir::Value packDirectScalarLLVM(
  mlir::OpBuilder& builder,
  mlir::Location loc,
  mlir::Value val,
  unsigned ptrBitWidth,
  mlir::Type ptrType)
{
  const auto uintptrType = builder.getIntegerType(ptrBitWidth);
  if (auto intT = mlir::dyn_cast<mlir::IntegerType>(val.getType()))
  {
    mlir::Value word = val;
    if (intT.getWidth() < ptrBitWidth)
    {
      word = mlir::LLVM::ZExtOp::create(builder, loc, uintptrType, val);
    }
    return mlir::LLVM::IntToPtrOp::create(builder, loc, ptrType, word);
  }
  if (auto floatT = mlir::dyn_cast<mlir::FloatType>(val.getType()))
  {
    const auto intSameWidth = builder.getIntegerType(floatT.getWidth());
    mlir::Value bits = mlir::LLVM::BitcastOp::create(builder, loc, intSameWidth, val);
    if (floatT.getWidth() < ptrBitWidth)
    {
      bits = mlir::LLVM::ZExtOp::create(builder, loc, uintptrType, bits);
    }
    return mlir::LLVM::IntToPtrOp::create(builder, loc, ptrType, bits);
  }
  return val;
}

struct CmpInterfaceOpLowering : ConvertOpToLLVMPattern<CmpInterfaceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CmpInterfaceOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto module = op->getParentOfType<mlir::ModuleOp>();

    // Determine which operand is the interface value.
    mlir::Value interfaceValue;
    mlir::Type interfaceGoType;
    mlir::Value otherValue;
    mlir::Type otherType;

    if (mlir::go::isa<mlir::go::InterfaceType>(op.getLhs().getType()))
    {
      interfaceValue = adaptor.getLhs();
      interfaceGoType = op.getLhs().getType();
      otherValue = adaptor.getRhs();
      otherType = op.getRhs().getType();
    }
    else
    {
      interfaceValue = adaptor.getRhs();
      interfaceGoType = op.getRhs().getType();
      otherValue = adaptor.getLhs();
      otherType = op.getLhs().getType();
    }

    // Normalize non-empty interfaces ({value, *_itab}) to _eface ({value, *_type})
    // before runtime comparison so values compare by concrete dynamic type.
    if (isNonEmptyInterface(interfaceGoType))
    {
      interfaceValue = createRuntimeCall(
        rewriter, loc, "ifaceToEface", this->getTypeConverter(), { interfaceValue })[0];
    }

    // Create the runtime call to compare the interface value depending on the type of the "other"
    // value.
    mlir::Value result;
    if (mlir::go::isa<mlir::go::InterfaceType>(otherType))
    {
      if (isNonEmptyInterface(otherType))
      {
        otherValue = createRuntimeCall(
          rewriter, loc, "ifaceToEface", this->getTypeConverter(), { otherValue })[0];
      }
      // Emit the runtime call to do an interface to interface comparison.
      result = createRuntimeCall(
        rewriter,
        op.getLoc(),
        "interfaceCompare",
        this->getTypeConverter(),
        { interfaceValue, otherValue })[0];
    }
    else
    {
      const auto& goConv = goConverter(this->getTypeConverter());
      const unsigned ptrBitWidth = goConv.getPointerBitwidth();
      mlir::Value otherWord;
      if (mlir::go::isa<mlir::go::PointerType>(otherType))
      {
        otherWord = otherValue;
      }
      else if (isDirectIfaceScalar(otherType, ptrBitWidth))
      {
        otherWord =
          packDirectScalarLLVM(rewriter, loc, otherValue, ptrBitWidth, this->getPtrType());
      }
      else
      {
        {
          mlir::OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(op->getBlock());
          const mlir::Value oneValue =
            mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
          otherWord = mlir::LLVM::AllocaOp::create(
            rewriter, loc, this->getPtrType(), otherValue.getType(), oneValue);
        }

        // Store a copy of the other value.
        mlir::LLVM::StoreOp::create(rewriter, loc, otherValue, otherWord);
      }

      // Get information about the other type.
      auto typeInfoGlobalOp = createTypeInfo(rewriter, module, loc, otherType, goConv);
      const Value infoValue = mlir::LLVM::AddressOfOp::create(rewriter, loc, typeInfoGlobalOp);

      // Emit the runtime call to do an interface to arbitrary value comparison.
      result = createRuntimeCall(
        rewriter,
        loc,
        "interfaceCompareTo",
        this->getTypeConverter(),
        { interfaceValue, infoValue, otherWord })[0];
    }

    // Replace the operation.
    rewriter.replaceOp(op, result);

    return success();
  }
};

struct CmpNilOpLowering : ConvertOpToLLVMPattern<CmpNilOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(CmpNilOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();

    // Replace with the respective runtime call to perform the nil comparison.
    const mlir::Value result =
      mlir::TypeSwitch<mlir::Type, mlir::Value>(mlir::go::baseType(op.getValue().getType()))
        .Case<mlir::go::ChanType>(
          [&](auto)
          {
            return createRuntimeCall(
              rewriter, loc, "channelIsNil", this->getTypeConverter(), { adaptor.getValue() })[0];
          })
        .Case<mlir::go::SliceType>(
          [&](auto)
          {
            return createRuntimeCall(
              rewriter, loc, "sliceIsNil", this->getTypeConverter(), { adaptor.getValue() })[0];
          })
        .Case<mlir::go::MapType>(
          [&](auto)
          {
            return createRuntimeCall(
              rewriter, loc, "mapIsNil", this->getTypeConverter(), { adaptor.getValue() })[0];
          })
        .Case<mlir::go::InterfaceType>(
          [&](auto)
          {
            return createRuntimeCall(
              rewriter, loc, "interfaceIsNil", this->getTypeConverter(), { adaptor.getValue() })[0];
          })
        .Default([&](auto) { return mlir::Value(); });

    if (!result)
    {
      return failure();
    }

    // Replace the operation.
    rewriter.replaceOp(op, result);

    return success();
  }
};

static bool isNonWritingOp(Operation* cur)
{
  if (mlir::isa<
        mlir::LLVM::DbgDeclareOp,
        mlir::LLVM::DbgValueOp,
        mlir::LLVM::DbgLabelOp,
        mlir::LLVM::LifetimeStartOp,
        mlir::LLVM::LifetimeEndOp,
        mlir::UnrealizedConversionCastOp,
        NilPointerCheckOp,
        BoundsCheckOp,
        DivCheckOp,
        ShiftCheckOp,
        SliceToArrayCheckOp,
        ZeroOp,
        ConstantOp,
        LiteralOp,
        AddressOfOp,
        CByteGEPOp,
        CGlobalOp,
        CTrampolineOp,
        CCStringOp,
        GetElementPointerOp,
        SliceAddrOp,
        StringAddrOp,
        ExtractOp,
        InsertOp,
        BitcastOp,
        IntToPtrOp,
        PtrToIntOp,
        AllocaOp,
        DebugValueOp,
        TypeDescriptorAddrOp>(cur))
  {
    return true;
  }
  if (auto goLoad = mlir::dyn_cast<LoadOp>(cur))
  {
    const bool isVol = goLoad.getIsVolatile() && *goLoad.getIsVolatile();
    const bool isAtom = goLoad.getIsAtomic() && *goLoad.getIsAtomic();
    return !isVol && !isAtom;
  }
  if (auto llvmLoad = mlir::dyn_cast<mlir::LLVM::LoadOp>(cur))
  {
    return !llvmLoad.getVolatile_() &&
      llvmLoad.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic;
  }
  if (auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(cur))
  {
    if (const auto callee = call.getCallee();
        callee && (*callee == "runtime.nilcheck" || *callee == "runtime.alloc" ||
                   *callee == "runtime.allocNoscan" ||
                   *callee == "runtime.sliceIndexAddr" || *callee == "runtime.stringIndexAddr"))
    {
      return true;
    }
    return false;
  }
  if (mlir::isMemoryEffectFree(cur))
    return true;
  if (auto memIf = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(cur))
  {
    return !memIf.hasEffect<mlir::MemoryEffects::Write>() &&
      !memIf.hasEffect<mlir::MemoryEffects::Free>();
  }
  return false;
}

// Returns true if no operation strictly between `from` and `to` (within the
// same block or across single-predecessor check-split blocks) can write to
// memory.
static bool hasNoInterveningWrites(Operation* from, Operation* to)
{
  if (!from || !to)
    return false;

  Block* fromBlock = from->getBlock();
  Block* curBlock = to->getBlock();
  Operation* stopBefore = to;

  for (int hops = 0; hops < 8; ++hops)
  {
    if (curBlock == fromBlock)
    {
      if (!stopBefore || !from->isBeforeInBlock(stopBefore))
        return false;
      for (Operation* cur = from->getNextNode(); cur != stopBefore; cur = cur->getNextNode())
      {
        if (!isNonWritingOp(cur))
          return false;
      }
      return true;
    }

    for (Operation* cur = &curBlock->front(); cur && cur != stopBefore; cur = cur->getNextNode())
    {
      if (!isNonWritingOp(cur))
        return false;
    }

    Block* pred = curBlock->getSinglePredecessor();
    if (!pred)
      return false;
    Operation* term = pred->getTerminator();
    if (!mlir::isa_and_nonnull<mlir::LLVM::BrOp, mlir::LLVM::CondBrOp>(term))
      return false;
    curBlock = pred;
    stopBefore = term;
  }
  return false;
}

// If `val` comes directly from a non-volatile LLVM::LoadOp (optionally through
// a chain of LLVM::ExtractValueOps) with no intervening memory writes, returns
// a pointer directly to the value in memory so large arrays do not need to be
// spilled onto the stack.
static Value tryGetExistingArrayPtr(
  Value val,
  Operation* cmpOp,
  ConversionPatternRewriter& rewriter,
  Location loc)
{
  SmallVector<int64_t, 4> indices;
  Value cur = val;
  while (auto extract = cur.getDefiningOp<mlir::LLVM::ExtractValueOp>())
  {
    const auto pos = extract.getPosition();
    indices.insert(indices.begin(), pos.begin(), pos.end());
    cur = extract.getContainer();
  }
  auto loadOp = cur.getDefiningOp<mlir::LLVM::LoadOp>();
  if (
    !loadOp || loadOp.getVolatile_() ||
    loadOp.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
    return Value();
  if (!hasNoInterveningWrites(loadOp, cmpOp))
    return Value();
  Value basePtr = loadOp.getAddr();
  if (indices.empty())
    return basePtr;
  SmallVector<mlir::LLVM::GEPArg, 6> gepArgs;
  gepArgs.push_back(int32_t{ 0 });
  for (const int64_t idx : indices)
    gepArgs.push_back(static_cast<int32_t>(idx));
  return mlir::LLVM::GEPOp::create(
    rewriter,
    loc,
    basePtr.getType(),
    loadOp.getResult().getType(),
    basePtr,
    gepArgs,
    mlir::LLVM::GEPNoWrapFlags::inbounds);
}

static Value spillValueToEntryAlloca(
  Value val,
  Operation* cmpOp,
  ConversionPatternRewriter& rewriter,
  Location loc)
{
  auto parentFunc = cmpOp->getParentOfType<mlir::LLVM::LLVMFuncOp>();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  Value slot;
  {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&parentFunc.getBody().front());
    const auto funcLoc = parentFunc.getLoc();
    Value one = mlir::LLVM::ConstantOp::create(
      rewriter, funcLoc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
    slot = mlir::LLVM::AllocaOp::create(rewriter, funcLoc, ptrType, val.getType(), one);
  }
  mlir::LLVM::StoreOp::create(rewriter, loc, val, slot);
  return slot;
}

static void setReadOnlyMemFuncAttrs(mlir::LLVM::LLVMFuncOp fn)
{
  auto* ctx = fn.getContext();
  fn.setNoUnwind(true);
  fn.setWillReturn(true);
  fn.setMemoryEffectsAttr(mlir::LLVM::MemoryEffectsAttr::get(
    ctx,
    /*other=*/mlir::LLVM::ModRefInfo::NoModRef,
    /*argMem=*/mlir::LLVM::ModRefInfo::Ref,
    /*inaccessibleMem=*/mlir::LLVM::ModRefInfo::NoModRef,
    /*errnoMem=*/mlir::LLVM::ModRefInfo::NoModRef,
    /*targetMem0=*/mlir::LLVM::ModRefInfo::NoModRef,
    /*targetMem1=*/mlir::LLVM::ModRefInfo::NoModRef));
}

static mlir::LLVM::LLVMFunctionType getOrInsertExternalReadOnlyFunc(
  mlir::OpBuilder& builder,
  const mlir::go::LLVMTypeConverter& goConv,
  StringRef name,
  mlir::LLVM::LLVMFunctionType fnType)
{
  auto module = goConv.getModule();
  if (!goConv.hasSymbol(name) && !module.lookupSymbol(name))
  {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    auto fn = mlir::LLVM::LLVMFuncOp::create(
      builder, builder.getUnknownLoc(), name, fnType, mlir::LLVM::Linkage::External);
    setReadOnlyMemFuncAttrs(fn);
    goConv.registerSymbol(name);
  }
  return fnType;
}

static mlir::LLVM::LLVMFunctionType getOrInsertMemIsZeroFunc(
  mlir::OpBuilder& builder,
  const mlir::go::LLVMTypeConverter& goConv,
  mlir::Type intPtrType)
{
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto fnType = mlir::LLVM::LLVMFunctionType::get(builder.getI1Type(), { ptrType, intPtrType });
  return getOrInsertExternalReadOnlyFunc(builder, goConv, "__sigo_memiszero", fnType);
}

static mlir::LLVM::LLVMFunctionType getOrInsertMemEqualFunc(
  mlir::OpBuilder& builder,
  const mlir::go::LLVMTypeConverter& goConv,
  mlir::Type intPtrType)
{
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto fnType = mlir::LLVM::LLVMFunctionType::get(builder.getI1Type(), { ptrType, ptrType, intPtrType });
  return getOrInsertExternalReadOnlyFunc(builder, goConv, "__sigo_memequal", fnType);
}

static mlir::LLVM::LLVMFunctionType getOrInsertMemcmpFunc(
  mlir::OpBuilder& builder,
  const mlir::LLVMTypeConverter* typeConverter,
  mlir::Type intPtrType)
{
  const auto& goConv = goConverter(typeConverter);
  auto module = goConv.getModule();
  constexpr StringRef kName = "memcmp";

  if (Operation* sym = module.lookupSymbol(kName))
  {
    if (auto llvmFn = mlir::dyn_cast<mlir::LLVM::LLVMFuncOp>(sym))
      return llvmFn.getFunctionType();
    if (auto fnIf = mlir::dyn_cast<mlir::FunctionOpInterface>(sym))
    {
      if (auto stdFnType = mlir::dyn_cast<mlir::FunctionType>(fnIf.getFunctionType()))
      {
        mlir::TypeConverter::SignatureConversion sig(stdFnType.getNumInputs());
        auto converted = typeConverter->convertFunctionSignature(stdFnType, false, false, sig);
        return mlir::cast<mlir::LLVM::LLVMFunctionType>(converted);
      }
    }
  }

  const auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  const auto fnType = mlir::LLVM::LLVMFunctionType::get(builder.getI32Type(), { ptrType, ptrType, intPtrType });
  return getOrInsertExternalReadOnlyFunc(builder, goConv, kName, fnType);
}

struct CmpArrayOpLowering : ConvertOpToLLVMPattern<CmpArrayOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CmpArrayOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto i1Type = rewriter.getI1Type();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto& dataLayout = goConv.getMLIRDataLayout();
    const auto intPtrType = mlir::cast<mlir::IntegerType>(this->getIntPtrType());

    const Value lhs = adaptor.getLhs();
    const Value rhs = adaptor.getRhs();
    const uint64_t totalBytes = dataLayout.getTypeSize(lhs.getType()).getFixedValue();

    if (totalBytes == 0)
    {
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, i1Type, rewriter.getBoolAttr(true));
      return success();
    }

    const bool lhsZero = lhs.getDefiningOp<mlir::LLVM::ZeroOp>() != nullptr;
    const bool rhsZero = rhs.getDefiningOp<mlir::LLVM::ZeroOp>() != nullptr;
    if (lhsZero && rhsZero)
    {
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(op, i1Type, rewriter.getBoolAttr(true));
      return success();
    }

    // Fast path when comparing against an all-zero literal (e.g. `arr == [N]T{}`):
    // scan memory for any non-zero byte without materializing an N-byte zero buffer.
    if (lhsZero || rhsZero)
    {
      const Value nonZeroVal = lhsZero ? rhs : lhs;
      Value ptr = tryGetExistingArrayPtr(nonZeroVal, op, rewriter, loc);
      if (!ptr)
        ptr = spillValueToEntryAlloca(nonZeroVal, op, rewriter, loc);

      const auto fnType = getOrInsertMemIsZeroFunc(rewriter, goConv, intPtrType);
      Value lenVal = mlir::LLVM::ConstantOp::create(
        rewriter, loc, intPtrType, rewriter.getIntegerAttr(intPtrType, static_cast<int64_t>(totalBytes)));
      auto callOp = mlir::LLVM::CallOp::create(
        rewriter,
        loc,
        fnType,
        FlatSymbolRefAttr::get(rewriter.getContext(), "__sigo_memiszero"),
        ValueRange{ ptr, lenVal });
      callOp.getProperties().operandSegmentSizes = { { 2, 0 } };
      callOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
      rewriter.replaceOp(op, callOp.getResult());
      return success();
    }

    // Resolve both existing memory pointers before emitting any spill stores,
    // so spilling one operand never appears as an intervening write to the other.
    Value lhsPtr = tryGetExistingArrayPtr(lhs, op, rewriter, loc);
    Value rhsPtr = tryGetExistingArrayPtr(rhs, op, rewriter, loc);
    if (!lhsPtr)
      lhsPtr = spillValueToEntryAlloca(lhs, op, rewriter, loc);
    if (!rhsPtr)
      rhsPtr = spillValueToEntryAlloca(rhs, op, rewriter, loc);

    if (isFreestanding(goConv.getModule()))
    {
      const auto fnType = getOrInsertMemEqualFunc(rewriter, goConv, intPtrType);
      Value lenVal = mlir::LLVM::ConstantOp::create(
        rewriter, loc, intPtrType, rewriter.getIntegerAttr(intPtrType, static_cast<int64_t>(totalBytes)));
      auto callOp = mlir::LLVM::CallOp::create(
        rewriter,
        loc,
        fnType,
        FlatSymbolRefAttr::get(rewriter.getContext(), "__sigo_memequal"),
        ValueRange{ lhsPtr, rhsPtr, lenVal });
      callOp.getProperties().operandSegmentSizes = { { 3, 0 } };
      callOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
      rewriter.replaceOp(op, callOp.getResult());
      return success();
    }

    auto memcmpFnType = getOrInsertMemcmpFunc(rewriter, this->getTypeConverter(), intPtrType);
    const auto lenArgType = memcmpFnType.getParams()[2];
    Value lenVal = mlir::LLVM::ConstantOp::create(
      rewriter, loc, lenArgType, rewriter.getIntegerAttr(lenArgType, static_cast<int64_t>(totalBytes)));
    auto callOp = mlir::LLVM::CallOp::create(
      rewriter,
      loc,
      memcmpFnType,
      FlatSymbolRefAttr::get(rewriter.getContext(), "memcmp"),
      ValueRange{ lhsPtr, rhsPtr, lenVal });
    callOp.getProperties().operandSegmentSizes = { { 3, 0 } };
    callOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
    Value cmpRes = callOp.getResult();
    Value zero = mlir::LLVM::ConstantOp::create(
      rewriter, loc, cmpRes.getType(), rewriter.getIntegerAttr(cmpRes.getType(), 0));
    Value eq = mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::eq, cmpRes, zero);
    rewriter.replaceOp(op, eq);
    return success();
  }
};

struct CmpStringOpLowering : ConvertOpToLLVMPattern<CmpStringOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CmpStringOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto i1Type = rewriter.getI1Type();
    const auto predicate = adaptor.getPredicate();

    Value result;
    if (predicate == CmpPredicate::eq || predicate == CmpPredicate::ne)
    {
      // Equality: runtime.stringCompare returns lhs == rhs.
      result = createRuntimeCall(
        rewriter,
        loc,
        "stringCompare",
        this->getTypeConverter(),
        { adaptor.getLhs(), adaptor.getRhs() })[0];

      if (predicate == CmpPredicate::ne)
      {
        // Invert the result.
        const Value one = mlir::LLVM::ConstantOp::create(
          rewriter, loc, i1Type, rewriter.getIntegerAttr(i1Type, 1));
        result = mlir::LLVM::XOrOp::create(rewriter, loc, i1Type, result, one);
      }
    }
    else
    {
      // Ordering: compare the three-way result of runtime.stringCmp with 0.
      const Value cmp = createRuntimeCall(
        rewriter,
        loc,
        "stringCmp",
        this->getTypeConverter(),
        { adaptor.getLhs(), adaptor.getRhs() })[0];
      const Value zero = mlir::LLVM::ConstantOp::create(
        rewriter, loc, cmp.getType(), rewriter.getIntegerAttr(cmp.getType(), 0));

      mlir::LLVM::ICmpPredicate icmpPredicate;
      switch (predicate)
      {
        case CmpPredicate::lt:
          icmpPredicate = mlir::LLVM::ICmpPredicate::slt;
          break;
        case CmpPredicate::le:
          icmpPredicate = mlir::LLVM::ICmpPredicate::sle;
          break;
        case CmpPredicate::gt:
          icmpPredicate = mlir::LLVM::ICmpPredicate::sgt;
          break;
        default:
          icmpPredicate = mlir::LLVM::ICmpPredicate::sge;
          break;
      }
      result = mlir::LLVM::ICmpOp::create(rewriter, loc, icmpPredicate, cmp, zero);
    }

    // Replace the operation.
    rewriter.replaceOp(op, result);

    return success();
  }
};

struct ZeroOpLowering : ConvertOpToLLVMPattern<ZeroOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(ZeroOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    auto resultType = this->getTypeConverter()->convertType(op.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(op, resultType);
    return success();
  }
};

struct DeferOpLowering : ConvertOpToLLVMPattern<DeferOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(DeferOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    OpBuilder::InsertionGuard guard(rewriter);
    const Location loc = op.getLoc();

    const auto fnValue = adaptor.getCalleeValue();
    assert(fnValue && "func value is invalid");

    mlir::Value deferStackPtrValue;
    op->getParentOp()->walk(
      [&](mlir::Operation* currentOp)
      {
        if (currentOp->hasAttr("deferStack"))
        {
          deferStackPtrValue = rewriter.getRemappedValue(currentOp->getResult(0));
        }
      });

    if (!deferStackPtrValue)
    {
      return op->emitOpError("no defer stack present in parent function");
    }

    // Create the runtime call to push the defer frame to the defer stack
    createRuntimeCall(
      rewriter, loc, "deferPush", this->getTypeConverter(), { deferStackPtrValue, fnValue });
    rewriter.eraseOp(op);

    return success();
  }
};

// Splits the block at op and branches to a block that calls the runtime panic
// helper fn with args when failed is true. The caller erases op.
static void emitRuntimeCheck(
  Operation* op,
  mlir::Value failed,
  const std::string& fn,
  ArrayRef<mlir::Value> args,
  const mlir::LLVMTypeConverter* typeConverter,
  ConversionPatternRewriter& rewriter)
{
  const auto loc = op->getLoc();
  const auto compareBlock = rewriter.getBlock();
  const auto continueBlock = rewriter.splitBlock(op->getBlock(), op->getIterator());
  const auto panicBlock = rewriter.createBlock(continueBlock);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(compareBlock);
    auto condBr = mlir::LLVM::CondBrOp::create(rewriter, loc, failed, panicBlock, continueBlock);
    condBr.setBranchWeightsAttr(rewriter.getDenseI32ArrayAttr({ 1, 2000 }));
  }
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(panicBlock);
    createRuntimeCall(rewriter, loc, fn, typeConverter, args);
    mlir::LLVM::UnreachableOp::create(rewriter, loc);
  }
  rewriter.setInsertionPoint(op);
}

// Erases a check operation in a freestanding build, which has no runtime to
// report a failed check. It outranks the lowering that emits the check.
template<typename OpT>
struct EraseFreestandingCheck : ConvertOpToLLVMPattern<OpT>
{
  EraseFreestandingCheck(mlir::LLVMTypeConverter& converter)
    : ConvertOpToLLVMPattern<OpT>(converter, /*benefit=*/2)
  {
  }

  LogicalResult matchAndRewrite(
    OpT op,
    typename OpT::Adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    if (!isFreestanding(op))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

// Emits a native-width unsigned bounds check (`index uge length`) and branches
// to a cold block calling `runtime.panicindex` when out of bounds. On 32-bit
// targets, 32-bit indices and lengths compare directly in 32 bits; widening to
// i64 happens only inside the cold panic block.
static void emitBoundsCheck(
  Operation* op,
  mlir::Value indexVal,
  mlir::Type origIndexType,
  mlir::Value lenVal,
  mlir::Type origLenType,
  const mlir::LLVMTypeConverter* typeConverter,
  ConversionPatternRewriter& rewriter)
{
  const auto loc = op->getLoc();
  const auto idxType = mlir::cast<mlir::IntegerType>(indexVal.getType());
  const auto lenType = mlir::cast<mlir::IntegerType>(lenVal.getType());
  const bool isSigned = !go::isUnsigned(origIndexType);
  const bool lenIsSigned = !go::isUnsigned(origLenType);

  // Compare in max(idxWidth, lenWidth, pointerWidth). Sign-extending a signed
  // index makes any negative value >= (1 << (cmpWidth - 1)), while Go lengths
  // are always in [0, (1 << (cmpWidth - 1)) - 1], so a single unsigned uge
  // catches both negative and >= length in one native instruction.
  const unsigned ptrWidth = typeConverter->getPointerBitwidth();
  const unsigned cmpWidth = std::max({ idxType.getWidth(), lenType.getWidth(), ptrWidth });
  const auto cmpType = mlir::IntegerType::get(rewriter.getContext(), cmpWidth);
  auto extendTo = [&](mlir::Value v, mlir::IntegerType fromT, mlir::IntegerType toT, bool sext)
    -> mlir::Value
  {
    if (fromT.getWidth() == toT.getWidth())
      return v;
    if (fromT.getWidth() > toT.getWidth())
      return mlir::LLVM::TruncOp::create(rewriter, loc, toT, v);
    if (sext)
      return mlir::LLVM::SExtOp::create(rewriter, loc, toT, v);
    return mlir::LLVM::ZExtOp::create(rewriter, loc, toT, v);
  };

  const mlir::Value index = extendTo(indexVal, idxType, cmpType, isSigned);
  const mlir::Value length = extendTo(lenVal, lenType, cmpType, lenIsSigned);
  const mlir::Value failed =
    mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::uge, index, length);

  const auto compareBlock = rewriter.getBlock();
  const auto continueBlock = rewriter.splitBlock(op->getBlock(), op->getIterator());
  const auto panicBlock = rewriter.createBlock(continueBlock);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(compareBlock);
    auto condBr = mlir::LLVM::CondBrOp::create(rewriter, loc, failed, panicBlock, continueBlock);
    condBr.setBranchWeightsAttr(rewriter.getDenseI32ArrayAttr({ 1, 2000 }));
  }
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(panicBlock);
    const auto i64Ty = rewriter.getI64Type();
    const auto i1Ty = rewriter.getI1Type();
    const mlir::Value indexArg = extendTo(index, cmpType, i64Ty, isSigned);
    const mlir::Value lengthArg = extendTo(length, cmpType, i64Ty, lenIsSigned);
    const mlir::Value signedArg = mlir::LLVM::ConstantOp::create(
      rewriter, loc, i1Ty, rewriter.getIntegerAttr(i1Ty, isSigned ? 1 : 0));
    createRuntimeCall(
      rewriter, loc, "panicindex", typeConverter, { indexArg, signedArg, lengthArg });
    mlir::LLVM::UnreachableOp::create(rewriter, loc);
  }
  rewriter.setInsertionPoint(op);
}

struct BoundsCheckOpLowering : ConvertOpToLLVMPattern<BoundsCheckOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    BoundsCheckOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    emitBoundsCheck(
      op,
      adaptor.getIndex(),
      op.getIndex().getType(),
      adaptor.getLength(),
      op.getLength().getType(),
      this->getTypeConverter(),
      rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct DivCheckOpLowering : ConvertOpToLLVMPattern<DivCheckOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    DivCheckOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const mlir::Value divisor = adaptor.getDivisor();
    const auto intType = mlir::cast<mlir::IntegerType>(divisor.getType());
    const mlir::Value zero =
      mlir::LLVM::ConstantOp::create(rewriter, loc, intType, rewriter.getIntegerAttr(intType, 0));
    const mlir::Value failed =
      mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::eq, divisor, zero);
    emitRuntimeCheck(op, failed, "panicdivide", {}, this->getTypeConverter(), rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ShiftCheckOpLowering : ConvertOpToLLVMPattern<ShiftCheckOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ShiftCheckOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const mlir::Value count = adaptor.getCount();
    const auto intType = mlir::cast<mlir::IntegerType>(count.getType());
    const mlir::Value zero =
      mlir::LLVM::ConstantOp::create(rewriter, loc, intType, rewriter.getIntegerAttr(intType, 0));
    const mlir::Value failed =
      mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::slt, count, zero);
    emitRuntimeCheck(op, failed, "panicshift", {}, this->getTypeConverter(), rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct SliceToArrayCheckOpLowering : ConvertOpToLLVMPattern<SliceToArrayCheckOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    SliceToArrayCheckOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const int64_t arrLen = op.getArrayLength();
    if (arrLen <= 0)
    {
      // Every slice is at least zero elements long.
      rewriter.eraseOp(op);
      return success();
    }

    const auto intType = this->getTypeConverter()->convertType(
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed));
    const mlir::Value sliceLen = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, intType, adaptor.getSlice(), ArrayRef<int64_t>{ 1 });
    const mlir::Value arrLenVal = mlir::LLVM::ConstantOp::create(
      rewriter, loc, intType, rewriter.getIntegerAttr(intType, arrLen));
    const mlir::Value failed =
      mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::slt, sliceLen, arrLenVal);
    emitRuntimeCheck(
      op, failed, "panicSliceConvert", { sliceLen, arrLenVal }, this->getTypeConverter(), rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct GetElementPointerOpLowering : ConvertOpToLLVMPattern<GetElementPointerOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    GetElementPointerOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto baseType = typeConverter->convertType(adaptor.getBaseType());
    const auto resultType = typeConverter->convertType(op.getType());
    const unsigned ptrBitwidth = this->getTypeConverter()->getPointerBitwidth();
    const auto indexType = mlir::IntegerType::get(rewriter.getContext(), ptrBitwidth);

    SmallVector<mlir::LLVM::GEPArg> indices;

    size_t constsIndex = 0;
    size_t valuesIndex = 0;
    for (const auto isValue : adaptor.getIndexFlags())
    {
      if (isValue)
      {
        mlir::Value idx = adaptor.getDynamicIndices()[valuesIndex];
        const auto origType = op.getDynamicIndices()[valuesIndex].getType();

        // If the index is narrower than the pointer index width, extend it.
        // Use zext for unsigned Go integer types, sext for signed.
        if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(idx.getType());
            intTy && intTy.getWidth() < ptrBitwidth)
        {
          if (go::isUnsigned(origType))
          {
            idx = mlir::LLVM::ZExtOp::create(rewriter, loc, indexType, idx);
          }
          else
          {
            idx = mlir::LLVM::SExtOp::create(rewriter, loc, indexType, idx);
          }
        }

        indices.push_back(idx);
        valuesIndex++;
      }
      else
      {
        indices.push_back(adaptor.getConstIndices()[constsIndex++]);
      }
    }

    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op,
      resultType,
      baseType,
      adaptor.getValue(),
      indices,
      mlir::LLVM::GEPNoWrapFlags::inbounds);
    return success();
  }
};

struct GlobalOpLowering : ConvertOpToLLVMPattern<GlobalOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(GlobalOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const Location loc = op.getLoc();
    auto linkage = adaptor.getAttributes().getAs<mlir::LLVM::LinkageAttr>("llvm.linkage");
    if (!linkage)
    {
      linkage = mlir::LLVM::LinkageAttr::get(this->getContext(), mlir::LLVM::Linkage::External);
    }

    auto elemT = this->getTypeConverter()->convertType(adaptor.getGlobalType());

    mlir::SmallVector<mlir::Attribute> diGlobalExprAttrs;

    if (
      const auto fusedLoc =
        loc->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DIGlobalVariableExpressionAttr>>())
    {
      diGlobalExprAttrs.push_back(fusedLoc.getMetadata());
    }

    const bool isImmutable = op->hasAttr("go.immutable");
    auto global = mlir::LLVM::GlobalOp::create(
      rewriter,
      loc,
      elemT,
      isImmutable,
      linkage.getLinkage(),
      adaptor.getSymName(),
      Attribute(),
      op.getAlignment().value_or(4),
      0,
      false,
      false,
      mlir::SymbolRefAttr(),
      llvm::ArrayRef<mlir::NamedAttribute>(),
      diGlobalExprAttrs);

    if (op.getSectionAttr())
    {
      global.setSectionAttr(op.getSectionAttr());
    }
    else if (
      !isImmutable && !op.getRegion().empty() && !op->hasAttr("go.gc_scan") &&
      !adaptor.getSymName().contains("$chanstate") &&
      !typeContainsPointers(adaptor.getGlobalType()))
    {
      const StringRef sec = isZeroGlobalInitializer(op) ? ".noptrbss" : ".noptrdata";
      global.setSectionAttr(rewriter.getStringAttr(sec));
    }

    if (op->hasAttr(kNeedsInitAttr))
    {
      global->setAttr(kNeedsInitAttr, rewriter.getUnitAttr());
    }

    if (op->hasAttr("go.exported"))
    {
      global->setAttr("go.exported", rewriter.getUnitAttr());
    }

    // A constant whose address nothing can observe: LLVM may merge it.
    if (op->hasAttr("go.unnamed_addr"))
    {
      global.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
    }

    // Copy the initializer regions.
    rewriter.inlineRegionBefore(op.getRegion(), global.getRegion(), global.getRegion().end());

    // Erase the old global op.
    rewriter.eraseOp(op);
    return success();
  }
};

struct GlobalCtorsOpLowering : ConvertOpToLLVMPattern<GlobalCtorsOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    const GlobalCtorsOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const llvm::SmallVector<mlir::Attribute> data(
      adaptor.getCtors().size(), mlir::LLVM::ZeroAttr::get(op->getContext()));
    rewriter.replaceOpWithNewOp<mlir::LLVM::GlobalCtorsOp>(
      op, adaptor.getCtors(), adaptor.getPriorities(), rewriter.getArrayAttr(data));

    return success();
  }
};

struct GoOpLowering : ConvertOpToLLVMPattern<GoOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(GoOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    OpBuilder::InsertionGuard guard(rewriter);
    const mlir::Location loc = op.getLoc();

    const auto fnValue = adaptor.getCalleeValue();
    assert(fnValue && "func value is invalid");

    // Create the runtime call to push the defer frame to the defer stack
    createRuntimeCall(rewriter, loc, "addGoroutine", this->getTypeConverter(), { fnValue });
    rewriter.eraseOp(op);
    return success();
  }
};

struct IntToPtrOpLowering : ConvertOpToLLVMPattern<IntToPtrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    IntToPtrOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto type = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::IntToPtrOp>(op, type, adaptor.getValue());
    return success();
  }
};

struct IntToStringOpLowering : ConvertOpToLLVMPattern<IntToStringOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    IntToStringOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto origType = mlir::go::baseType(op.getValue().getType());
    mlir::Value val = adaptor.getValue();
    const auto i64Type = rewriter.getI64Type();
    const unsigned width = mlir::cast<mlir::IntegerType>(val.getType()).getWidth();
    if (width < 64)
    {
      if (go::isUnsigned(origType))
        val = mlir::LLVM::ZExtOp::create(rewriter, loc, i64Type, val);
      else
        val = mlir::LLVM::SExtOp::create(rewriter, loc, i64Type, val);
    }
    else if (width > 64)
    {
      val = mlir::LLVM::TruncOp::create(rewriter, loc, i64Type, val);
    }

    const mlir::Value result = createRuntimeCall(
      rewriter, loc, "intToString", this->getTypeConverter(), mlir::ValueRange{ val })[0];
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct InterfaceCallOpLowering : ConvertOpToLLVMPattern<InterfaceCallOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    InterfaceCallOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto ptrType = this->getPtrType();
    auto ifaceValue = adaptor.getIface();
    const auto& goConv = goConverter(this->getTypeConverter());

    SmallVector<mlir::Type> argTypes = { ptrType };
    SmallVector<mlir::Type> resultTypes;

    // Resolve canonical slot index and dense 16-bit method ID in the interface's
    // static itab layout: { inter *_type, typ *_type, fun [N]unsafe.Pointer }.
    const auto ifaceType = mlir::go::cast<InterfaceType>(op.getIface().getType());
    const auto [slotIdx, methodID] = getInterfaceMethodSlot(ifaceType, adaptor.getCallee(), goConv);
    goConv.recordCalledInterfaceMethod(methodID);

    for (size_t i = 0; i < adaptor.getCalleeOperands().size(); ++i)
    {
      auto arg = adaptor.getCalleeOperands()[i];
      argTypes.push_back(this->getTypeConverter()->convertType(arg.getType()));
    }

    for (auto result : op->getResults())
    {
      resultTypes.push_back(this->getTypeConverter()->convertType(result.getType()));
    }

    // Extract receiver word (slot 0) and *_itab pointer (slot 1).
    const Value receiverValue =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, ifaceValue, ArrayRef<int64_t>{ 0 });
    const Value tabPtrValue =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, ifaceValue, ArrayRef<int64_t>{ 1 });

    const uint64_t ptrSize = this->getTypeConverter()->getPointerBitwidth() / 8;
    const uint64_t slotByteOffset = (2 + slotIdx) * ptrSize;

    // Check nil interface before loading the itab slot (erased in freestanding mode,
    // and elided to 0 instructions on nilguard targets when slotByteOffset < guardSize).
    const bool freestanding = isFreestanding(goConv.getModule());
    if (!freestanding)
    {
      const auto intPtrType =
        mlir::IntegerType::get(rewriter.getContext(), this->getTypeConverter()->getPointerBitwidth());
      const Value offsetValue = mlir::LLVM::ConstantOp::create(
        rewriter,
        loc,
        intPtrType,
        rewriter.getIntegerAttr(intPtrType, slotByteOffset + ptrSize - 1));
      mlir::NamedAttrList nilAttrs;
      nilAttrs.set("always_inline", rewriter.getUnitAttr());
      createRuntimeCall(
        rewriter, loc, "nilcheck", this->getTypeConverter(), { tabPtrValue, offsetValue }, nilAttrs);
    }

    // O(1) constant-offset itab slot load. Marked invariant so LLVM LICM/GVN
    // hoist and CSE the function pointer load across loop iterations and calls.
    const Value slotPtr = mlir::LLVM::GEPOp::create(
      rewriter,
      loc,
      ptrType,
      ptrType,
      tabPtrValue,
      ArrayRef<mlir::LLVM::GEPArg>{ static_cast<int32_t>(2 + slotIdx) },
      mlir::LLVM::GEPNoWrapFlags::inbounds);
    auto fnPtrLoad = mlir::LLVM::LoadOp::create(
      rewriter,
      loc,
      ptrType,
      slotPtr,
      /*alignment=*/ptrSize,
      /*isVolatile=*/false,
      /*isNonTemporal=*/false,
      /*isInvariant=*/true);
    fnPtrLoad->setAttr(kItabCallMethodIDAttrName, rewriter.getI16IntegerAttr(methodID));
    if (!freestanding)
    {
      fnPtrLoad->setAttr(kNilGuardedLoadAttr, rewriter.getUnitAttr());
    }
    const Value fnPtrValue = fnPtrLoad.getResult();

    // Collect the call arguments
    SmallVector<mlir::Value> callArgs = { receiverValue };
    for (auto arg : adaptor.getCalleeOperands())
    {
      callArgs.push_back(arg);
    }

    // Create the function type
    TypeConverter::SignatureConversion convResult(argTypes.size());
    auto fnT = rewriter.getFunctionType(argTypes, resultTypes);
    auto llvmFnT = mlir::cast<mlir::LLVM::LLVMFunctionType>(
      this->getTypeConverter()->convertFunctionSignature(fnT, false, false, convResult));

    // Perform indirect call
    SmallVector<Value> operands;
    operands.reserve(1 + callArgs.size());
    operands.push_back(fnPtrValue);
    append_range(operands, callArgs);

    auto newCallOp =
      mlir::LLVM::CallOp::create(rewriter, loc, llvmFnT, FlatSymbolRefAttr(), operands);
    newCallOp.getProperties().operandSegmentSizes = { { static_cast<int32_t>(operands.size()),
                                                        0 } };
    newCallOp.getProperties().op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});

    SmallVector<Value, 4> results;
    if (resultTypes.size() < 2)
    {
      results.append(newCallOp.result_begin(), newCallOp.result_end());
    }
    else
    {
      // Unpack the result values.
      results.reserve(resultTypes.size());
      for (size_t i = 0; i < resultTypes.size(); ++i)
      {
        results.push_back(
          mlir::LLVM::ExtractValueOp::create(
            rewriter, loc, newCallOp->getResult(0), ArrayRef<int64_t>{ static_cast<int64_t>(i) }));
      }
    }

    // Finally, replace the operation.
    rewriter.replaceOp(op, results);

    return success();
  }
};

struct LoadOpLowering : ConvertOpToLLVMPattern<LoadOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult
  matchAndRewrite(LoadOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
  {
    auto type = typeConverter->convertType(op.getType());
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    auto alignment = dataLayout.getTypeABIAlignment(type);
    if (auto explicitAlign = op.getAlignment(); explicitAlign && *explicitAlign > 0)
    {
      alignment = static_cast<uint64_t>(*explicitAlign);
    }
    if (const auto size = dataLayout.getTypeSize(type).getFixedValue(); size == 0)
    {
      // Return the zero value.
      rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(op, type);
      return success();
    }

    bool isVolatile = false;
    if (adaptor.getIsVolatile())
    {
      isVolatile = *adaptor.getIsVolatile();
    }

    mlir::LLVM::AtomicOrdering ordering = mlir::LLVM::AtomicOrdering::not_atomic;
    if (adaptor.getIsAtomic() && *adaptor.getIsAtomic())
    {
      ordering = mlir::LLVM::AtomicOrdering::acquire;
    }

    // Read op before replacing it: the conversion may free it at once.
    const bool nilGuarded = op->hasAttr(kNilGuardedLoadAttr);
    auto operand = adaptor.getOperand();
    auto load = rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, type, operand, alignment, isVolatile, false, false, false, ordering);
    if (nilGuarded)
      load->setAttr(kNilGuardedLoadAttr, rewriter.getUnitAttr());
    return success();
  }
};

struct InterfaceDataOpLowering : ConvertOpToLLVMPattern<InterfaceDataOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    InterfaceDataOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::ExtractValueOp>(
      op, adaptor.getIface(), ArrayRef<int64_t>{ 0 });
    return success();
  }
};

struct InterfaceTypeOpLowering : ConvertOpToLLVMPattern<InterfaceTypeOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    InterfaceTypeOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    Value slot1 =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getIface(), ArrayRef<int64_t>{ 1 });
    if (isNonEmptyInterface(op.getIface().getType()))
    {
      // Non-empty interface stores *_itab in slot 1; extract tab.typ (or nil).
      auto results =
        createRuntimeCall(rewriter, loc, "itabType", this->getTypeConverter(), { slot1 });
      rewriter.replaceOp(op, results);
      return success();
    }
    rewriter.replaceOp(op, slot1);
    return success();
  }
};

struct TypeDescriptorAddrOpLowering : ConvertOpToLLVMPattern<TypeDescriptorAddrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    TypeDescriptorAddrOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto module = goConv.getModule();
    auto typeInfoGlobalOp = createTypeInfo(rewriter, module, loc, op.getDynamicType(), goConv);
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(op, typeInfoGlobalOp);
    return success();
  }
};

struct MakeInterfaceOpLowering : ConvertOpToLLVMPattern<MakeInterfaceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    MakeInterfaceOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto module = goConv.getModule();
    const auto resultType = this->getTypeConverter()->convertType(op.getType());

    Value dataWord = adaptor.getValue();
    const unsigned ptrBitWidth = goConv.getPointerBitwidth();
    if (!op->hasAttr(kDirectIfaceAttr) && isDirectIfaceScalar(op.getDynamicType(), ptrBitWidth))
    {
      const mlir::Type llvmDynType = this->getTypeConverter()->convertType(op.getDynamicType());
      Value loaded = mlir::LLVM::LoadOp::create(rewriter, loc, llvmDynType, dataWord);
      dataWord = packDirectScalarLLVM(rewriter, loc, loaded, ptrBitWidth, this->getPtrType());
    }

    // Non-empty interfaces carry a static .rodata *_itab in slot 1; empty
    // interfaces (any) carry the concrete *_type directly in slot 1.
    mlir::LLVM::GlobalOp metaGlobalOp = isNonEmptyInterface(op.getType())
      ? createStaticItab(rewriter, module, loc, op.getDynamicType(), op.getType(), goConv)
      : createTypeInfo(rewriter, module, loc, op.getDynamicType(), goConv);
    const Value metaPtr = mlir::LLVM::AddressOfOp::create(rewriter, loc, metaGlobalOp);

    // Register runtime float/complex formatting in printOne only when a float
    // or complex value is actually boxed into an interface, keeping writeFloat
    // and soft-float helpers dead-stripped from integer-only binaries.
    const mlir::Type baseDynType = mlir::go::baseType(op.getDynamicType());
    if (mlir::isa<mlir::FloatType, mlir::ComplexType>(baseDynType))
    {
      createRuntimeCall(rewriter, loc, "useFloatPrinter", this->getTypeConverter(), {});
    }

    // Construct { dataWord, metaPtr } directly in registers (0 runtime calls).
    Value ifaceVal = mlir::LLVM::ZeroOp::create(rewriter, loc, resultType);
    ifaceVal =
      mlir::LLVM::InsertValueOp::create(rewriter, loc, ifaceVal, dataWord, ArrayRef<int64_t>{ 0 });
    ifaceVal =
      mlir::LLVM::InsertValueOp::create(rewriter, loc, ifaceVal, metaPtr, ArrayRef<int64_t>{ 1 });
    rewriter.replaceOp(op, ifaceVal);
    return success();
  }
};

struct MakeMapOpLowering : ConvertOpToLLVMPattern<MakeMapOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    MakeMapOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto module = goConv.getModule();
    const auto& dataLayout = goConv.getMLIRDataLayout();
    const auto mapType = mlir::go::cast<MapType>(op.getType());
    const auto intType =
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);

    // Get information about the key and element types.
    auto keyTypeInfoGlobalOp = createTypeInfo(
      rewriter, module, op.getLoc(), mapType.getKeyType(), goConverter(this->getTypeConverter()));
    auto elementTypeInfoGlobalOp = createTypeInfo(
      rewriter, module, op.getLoc(), mapType.getValueType(), goConverter(this->getTypeConverter()));

    const Value keyTypeInfo = mlir::LLVM::AddressOfOp::create(rewriter, loc, keyTypeInfoGlobalOp);
    const Value elementTypeInfo =
      mlir::LLVM::AddressOfOp::create(rewriter, loc, elementTypeInfoGlobalOp);
    const Value capacityValue = convertIndex(
      rewriter,
      dataLayout,
      this->getTypeConverter(),
      adaptor.getCapacity(),
      op.getCapacity().getType(),
      intType,
      loc);

    // Lower to runtime call.
    const SmallVector<Value> args = { keyTypeInfo, elementTypeInfo, capacityValue };
    const auto results =
      createRuntimeCall(rewriter, loc, "mapMake", this->getTypeConverter(), args);
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct MakeSliceOpLowering : ConvertOpToLLVMPattern<MakeSliceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    MakeSliceOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto& dataLayout = goConv.getMLIRDataLayout();
    const auto sliceType = mlir::go::cast<SliceType>(op.getType());
    const auto intType =
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);

    const Value elemSizeValue =
      createElementSize(rewriter, loc, this->getTypeConverter(), sliceType.getElementType());
    const Value lengthValue = convertIndex(
      rewriter,
      dataLayout,
      this->getTypeConverter(),
      adaptor.getLength(),
      op.getLength().getType(),
      intType,
      loc);
    const Value capacityValue = convertIndex(
      rewriter,
      dataLayout,
      this->getTypeConverter(),
      adaptor.getCapacity(),
      op.getCapacity().getType(),
      intType,
      loc);

    // Lower to runtime call.
    const SmallVector<Value> args = { elemSizeValue, lengthValue, capacityValue };
    const char* makeFn =
      typeContainsPointers(sliceType.getElementType()) ? "sliceMake" : "sliceMakeNoscan";
    const auto results =
      createRuntimeCall(rewriter, loc, makeFn, this->getTypeConverter(), args);
    rewriter.replaceOp(op, results);
    return success();
  }
};

static bool isFast32MapKey(mlir::Type keyGoType, unsigned ptrBitwidth)
{
  const mlir::Type base = mlir::go::baseType(keyGoType);
  if (auto intTy = mlir::go::dyn_cast<mlir::go::IntegerType>(base))
  {
    const unsigned width = intTy.getWidth().value_or(ptrBitwidth);
    return width == 32;
  }
  if (mlir::go::isa<mlir::go::PointerType>(base))
  {
    return ptrBitwidth == 32;
  }
  return false;
}

struct MapAddrOpLowering : ConvertOpToLLVMPattern<MapAddrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    MapAddrOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto mapType = mlir::go::cast<mlir::go::MapType>(mlir::go::baseType(op.getMap().getType()));
    const unsigned ptrWidth = this->getTypeConverter()->getPointerBitwidth();

    if (isFast32MapKey(mapType.getKeyType(), ptrWidth))
    {
      const auto i32Type = rewriter.getI32Type();
      const mlir::Value keyVal =
        mlir::LLVM::LoadOp::create(rewriter, loc, i32Type, adaptor.getKey(), /*alignment=*/4);
      const auto results = createRuntimeCall(
        rewriter,
        loc,
        "mapAddrFast32",
        this->getTypeConverter(),
        mlir::SmallVector<mlir::Value>{ adaptor.getMap(), keyVal });
      rewriter.replaceOp(op, results);
      return success();
    }

    // Create a runtime call to perform the map lookup and return the address of the respective
    // slot.
    const auto results = createRuntimeCall(
      rewriter,
      loc,
      "mapAddr",
      this->getTypeConverter(),
      mlir::SmallVector<mlir::Value>{ adaptor.getMap(), adaptor.getKey() });

    // Replace the operation with the result of the runtime call.
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct MapLookupOpLowering : ConvertOpToLLVMPattern<MapLookupOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    MapLookupOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto mapType = mlir::go::cast<mlir::go::MapType>(mlir::go::baseType(op.getMap().getType()));
    const auto elementType = this->getTypeConverter()->convertType(mapType.getValueType());
    const unsigned ptrWidth = this->getTypeConverter()->getPointerBitwidth();

    // Create the runtime call to perform the map lookup.
    SmallVector<Value> results;
    if (isFast32MapKey(mapType.getKeyType(), ptrWidth))
    {
      const auto i32Type = rewriter.getI32Type();
      const mlir::Value keyVal =
        mlir::LLVM::LoadOp::create(rewriter, loc, i32Type, adaptor.getKey(), /*alignment=*/4);
      results = createRuntimeCall(
        rewriter,
        loc,
        "mapLookupFast32",
        this->getTypeConverter(),
        mlir::SmallVector<mlir::Value>{ adaptor.getMap(), keyVal });
    }
    else
    {
      results = createRuntimeCall(
        rewriter,
        loc,
        "mapLookup",
        this->getTypeConverter(),
        mlir::SmallVector<mlir::Value>{ adaptor.getMap(), adaptor.getKey() });
    }

    mlir::Block* trueBlock;
    mlir::Block* falseBlock;
    mlir::Block* exitBlock = rewriter.splitBlock(op->getBlock(), std::next(op->getIterator()));
    exitBlock->addArgument(elementType, loc);

    // Build the true block.
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      trueBlock = rewriter.createBlock(op->getParentRegion(), exitBlock->getIterator());

      // Load the value.
      const mlir::Value value = mlir::LLVM::LoadOp::create(rewriter, loc, elementType, results[0]);

      // Branch to the exit block.
      mlir::LLVM::BrOp::create(rewriter, loc, mlir::SmallVector<mlir::Value>{ value }, exitBlock);
    }

    // Build the false block.
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      falseBlock = rewriter.createBlock(op->getParentRegion(), std::next(trueBlock->getIterator()));

      // Create the zero value.
      const mlir::Value value = mlir::LLVM::ZeroOp::create(rewriter, loc, elementType);

      // Branch to the exit block.
      mlir::LLVM::BrOp::create(rewriter, loc, mlir::SmallVector<mlir::Value>{ value }, exitBlock);
    }

    // Insert a conditional branch depending on if a value with the matching key was found.
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(op);
      mlir::LLVM::CondBrOp::create(rewriter, loc, results[1], trueBlock, falseBlock);
    }

    mlir::SmallVector<mlir::Value> returnValues;
    returnValues.push_back(exitBlock->getArgument(0));
    if (op.getNumResults() == 2)
    {
      returnValues.push_back(results[1]);
    }

    // Replace the operation.
    rewriter.replaceOp(op, returnValues);

    return success();
  }
};

struct MapRangeOpLowering : ConvertOpToLLVMPattern<MapRangeOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    MapRangeOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();

    auto* typeConverter = this->getTypeConverter();
    const auto ptrType = this->getPtrType();

    mlir::Block* rangeBlock = op->getBlock();
    mlir::Region* parentRegion = rangeBlock->getParent();
    mlir::Block* entryBlock = &parentRegion->front();

    // Capture these before erasing/replacing the op.
    mlir::Block* bodyBlock = op.getBodyBlock();
    mlir::Block* exitBlock = op.getExitBlock();

    auto mapType = mlir::go::dyn_cast<MapType>(op.getMap().getType());
    if (!mapType)
      return rewriter.notifyMatchFailure(op, "expected map operand to have map type");

    mlir::Type keyType = typeConverter->convertType(mapType.getKeyType());
    mlir::Type elementType = typeConverter->convertType(mapType.getValueType());

    if (!keyType || !elementType)
      return rewriter.notifyMatchFailure(op, "failed to convert map key/value types");

    if (bodyBlock->getNumArguments() != 2)
      return rewriter.notifyMatchFailure(
        op, "map range body block must have exactly two arguments");

    // Convert the body block signature:
    //
    //   ^body(%key: !go.T, %value: !go.U)
    //
    // becomes:
    //
    //   ^body(%key: <converted T>, %value: <converted U>)
    //
    // Without this, the LLVM branch into the body block will pass LLVM values
    // to a block still expecting Go dialect values.
    {
      bool needsSignatureConversion = false;

      mlir::SmallVector<mlir::Type> convertedArgTypes;
      convertedArgTypes.reserve(bodyBlock->getNumArguments());

      for (auto [index, arg] : llvm::enumerate(bodyBlock->getArguments()))
      {
        mlir::Type convertedType;

        if (index == 0)
          convertedType = keyType;
        else if (index == 1)
          convertedType = elementType;
        else
          convertedType = typeConverter->convertType(arg.getType());

        if (!convertedType)
          return rewriter.notifyMatchFailure(
            op, "failed to convert map range body block argument type");

        if (convertedType != arg.getType())
          needsSignatureConversion = true;

        convertedArgTypes.push_back(convertedType);
      }

      if (needsSignatureConversion)
      {
        mlir::TypeConverter::SignatureConversion signatureConversion(
          bodyBlock->getNumArguments());

        for (auto [index, convertedType] : llvm::enumerate(convertedArgTypes))
          signatureConversion.addInputs(index, {convertedType});

        bodyBlock = rewriter.applySignatureConversion(
              bodyBlock, signatureConversion, typeConverter);
      }
    }

    // Initialize the map iterator once.
    //
    // This assumes the map operand is defined before the range loop header, which
    // is the shape your current IR appears to have:
    //
    //   %map = ...
    //   br ^range
    //
    // ^range:
    //   go.map.range %map, ^body, ^exit
    //
    // If the map operand is produced inside the range header itself, this would
    // reinitialize the iterator every iteration and the earlier Go-level range
    // lowering should be fixed to create a real preheader value.
    mlir::Value itAddr;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);

      mlir::Value mapValue = adaptor.getMap();

      if (mlir::Operation* mapDef = mapValue.getDefiningOp())
      {
        rewriter.setInsertionPointAfter(mapDef);
      }
      else if (auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(mapValue);
               blockArg && blockArg.getOwner() != op->getBlock())
      {
        // Function argument or dominating block argument (e.g. from an inlined
        // multi-block callee): initialize at the top of its defining block.
        rewriter.setInsertionPointToStart(blockArg.getOwner());
      }
      else
      {
        return rewriter.notifyMatchFailure(
          op,
          "map operand is a loop-header block argument; cannot safely place mapRangeInit");
      }

      mlir::SmallVector<mlir::Value> initResults =
        createRuntimeCall(
          rewriter,
          loc,
          "mapRangeInit",
          typeConverter,
          mlir::ValueRange{mapValue});

      if (initResults.size() != 1)
        return rewriter.notifyMatchFailure(
          op, "mapRangeInit must return exactly one value");

      mlir::Value iteratorValue = initResults[0];

      // Allocate iterator storage in the entry block.
      {
        mlir::OpBuilder::InsertionGuard guard2(rewriter);

        rewriter.setInsertionPointToStart(entryBlock);

        mlir::Value oneValue =
          mlir::LLVM::ConstantOp::create(
            rewriter,
            loc,
            rewriter.getI64Type(),
            1);

        itAddr =
          mlir::LLVM::AllocaOp::create(
            rewriter,
            loc,
            ptrType,
            iteratorValue.getType(),
            oneValue);
      }

      // Store the initialized iterator value.
      mlir::LLVM::StoreOp::create(
        rewriter,
        loc,
        iteratorValue,
        itAddr);
    }

    // Create a load block between the range block and the original body block.
    //
    // The runtime mapRange call returns pointers to the current key/value.
    // This block loads the actual key/value and then branches into the original
    // range body block.
    mlir::Block* loadBlock = nullptr;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);

      loadBlock =
        rewriter.createBlock(
          parentRegion,
          std::next(rangeBlock->getIterator()),
          mlir::TypeRange{ptrType, ptrType},
          mlir::SmallVector<mlir::Location>{loc, loc});

      rewriter.setInsertionPointToEnd(loadBlock);

      mlir::Value keyValue =
        mlir::LLVM::LoadOp::create(
          rewriter,
          loc,
          keyType,
          loadBlock->getArgument(0));

      mlir::Value elementValue =
        mlir::LLVM::LoadOp::create(
          rewriter,
          loc,
          elementType,
          loadBlock->getArgument(1));

      mlir::LLVM::BrOp::create(
        rewriter,
        loc,
        mlir::ValueRange{keyValue, elementValue},
        bodyBlock);
    }

    // Replace the original go.map.range terminator with:
    //
    //   %key_addr, %value_addr, %ok = call @mapRange(%itAddr)
    //   cond_br %ok, ^load(%key_addr, %value_addr), ^exit
    //
    rewriter.setInsertionPoint(op);

    mlir::SmallVector<mlir::Value> rangeResults =
      createRuntimeCall(
        rewriter,
        loc,
        "mapRange",
        typeConverter,
        {itAddr});

    if (rangeResults.size() != 3)
      return rewriter.notifyMatchFailure(
        op, "mapRange must return exactly three values");

    mlir::Value keyAddrValue = rangeResults[0];
    mlir::Value elementAddrValue = rangeResults[1];
    mlir::Value okValue = rangeResults[2];

    mlir::LLVM::CondBrOp::create(
      rewriter,
      loc,
      okValue,
      loadBlock,
      mlir::ValueRange{keyAddrValue, elementAddrValue},
      exitBlock,
      mlir::ValueRange{});

    rewriter.eraseOp(op);

    return mlir::success();
  }
};

struct PanicOpLowering : ConvertOpToLLVMPattern<PanicOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(PanicOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();

    // Create the runtime call to schedule this function call
    mlir::NamedAttrList callAttrs;
    if (auto maskAttr = op->getAttrOfType<mlir::IntegerAttr>(kPanicMethodMaskAttrName))
    {
      callAttrs.append(kPanicMethodMaskAttrName, maskAttr);
    }
    createRuntimeCall(
      rewriter, loc, "_panic", this->getTypeConverter(), { adaptor.getValue() }, callAttrs);

    // The end of the function should be unreachable
    rewriter.replaceOpWithNewOp<mlir::LLVM::UnreachableOp>(op);

    return success();
  }
};

struct PointerToFunctionOpLowering : ConvertOpToLLVMPattern<PointerToFunctionOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    PointerToFunctionOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto type = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(op, type, adaptor.getValue());
    return success();
  }
};

struct PtrToIntOpLowering : ConvertOpToLLVMPattern<PtrToIntOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    PtrToIntOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto type = typeConverter->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::PtrToIntOp>(op, type, adaptor.getValue());
    return success();
  }
};

struct RecoverOpLowering : ConvertOpToLLVMPattern<RecoverOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    RecoverOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto uintptrType =
      mlir::IntegerType::get(this->getContext(), this->getTypeConverter()->getPointerBitwidth());
    const Value callerPC = emitReturnAddress(rewriter, goConv, loc, uintptrType);
    const auto runtimeCallResults =
      createRuntimeCall(rewriter, loc, "_recover", this->getTypeConverter(), { callerPC });
    rewriter.replaceOp(op, runtimeCallResults);
    return success();
  }
};

struct RecvOpLowering : ConvertOpToLLVMPattern<RecvOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(RecvOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    auto type = typeConverter->convertType(op.getType());
    // Allocate stack to receive the value into
    auto arrSizeConstOp = mlir::LLVM::ConstantOp::create(
      rewriter, loc, mlir::IntegerType::get(rewriter.getContext(), 64), 1);
    auto allocaOp = mlir::LLVM::AllocaOp::create(rewriter, loc, type, arrSizeConstOp.getResult());

    // Create the runtime call to receive a value from the channel
    auto blockConstOp = mlir::LLVM::ConstantOp::create(
      rewriter,
      loc,
      mlir::IntegerType::get(rewriter.getContext(), 64),
      adaptor.getCommaOk() ? 1 : 0);
    createRuntimeCall(
      rewriter,
      loc,
      "_channelReceive",
      this->getTypeConverter(),
      {
        op.getOperand(),
        allocaOp.getResult(),
        blockConstOp.getResult(),
      });
    // Load the value
    auto loadOp = mlir::LLVM::LoadOp::create(rewriter, loc, type, allocaOp.getResult());
    rewriter.replaceOp(op, loadOp->getResults());
    return success();
  }
};

struct RunDefersLowering : ConvertOpToLLVMPattern<RunDefersOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    RunDefersOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();

    // Locate the head of the defer frame list for this function.
    mlir::Value deferStackPtrValue =
      locateOrCreateDeferStack(op, this->getTypeConverter(), rewriter);

    // Create the runtime call to run the defer stack.
    createRuntimeCall(rewriter, loc, "deferRun", this->getTypeConverter(), { deferStackPtrValue });

    // Erase the original operation.
    rewriter.eraseOp(op);

    return success();
  }
};

struct StringAddrOpLowering : ConvertOpToLLVMPattern<StringAddrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    StringAddrOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    const auto originalIndexType = op.getIndex().getType();
    const auto expectedIndexType =
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);

    mlir::Value indexValue = convertIndex(
      rewriter,
      dataLayout,
      this->getTypeConverter(),
      adaptor.getIndex(),
      originalIndexType,
      expectedIndexType,
      loc);

    // Replace with runtime call.
    mlir::Value result = createRuntimeCall(
      rewriter,
      loc,
      "stringIndexAddr",
      this->getTypeConverter(),
      mlir::SmallVector<mlir::Value>{ adaptor.getValue(), indexValue })[0];
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct StringRangeOpLowering : public ConvertOpToLLVMPattern<StringRangeOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
    StringRangeOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();

    mlir::Block* entryBlock = &op->getParentRegion()->front();

    // Create the runtime call to initialize an iterator for the range. Insert the call after the
    // string value is defined so the iterator is initialized once, before the loop header.
    mlir::Value itAddr;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      mlir::Value stringValue = adaptor.getValue();
      if (mlir::Operation* stringDef = stringValue.getDefiningOp())
      {
        rewriter.setInsertionPointAfter(stringDef);
      }
      else if (auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(stringValue);
               blockArg && blockArg.getOwner() != op->getBlock())
      {
        // Function argument or dominating block argument (e.g. from an inlined
        // multi-block callee): initialize at the top of its defining block.
        rewriter.setInsertionPointToStart(blockArg.getOwner());
      }
      else
      {
        return rewriter.notifyMatchFailure(
          op, "string operand is a loop-header block argument; cannot safely place stringRangeInit");
      }

      auto iteratorValue = createRuntimeCall(
        rewriter, loc, "stringRangeInit", this->getTypeConverter(), { adaptor.getValue() })[0];

      {
        // Create a stack allocation to store the iterator in.
        OpBuilder::InsertionGuard guard2(rewriter);
        rewriter.setInsertionPointToStart(entryBlock);
        mlir::Value oneValue =
          mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
        itAddr = mlir::LLVM::AllocaOp::create(
          rewriter, loc, this->getPtrType(), iteratorValue.getType(), oneValue);
      }

      // Store the iterator value.
      mlir::LLVM::StoreOp::create(rewriter, loc, iteratorValue, itAddr);
    }

    // Replace the range op with the respective runtime call.
    auto results =
      createRuntimeCall(rewriter, loc, "stringRange", this->getTypeConverter(), { itAddr });

    // Conditionally branch to the body block if the range iteration was successful. Otherwise,
    // branch to the exit block.
    mlir::LLVM::CondBrOp::create(
      rewriter,
      loc,
      results[2],
      op.getBodyDest(),
      SmallVector<mlir::Value>{ results[0], results[1] },
      op.getExitBlock(),
      SmallVector<mlir::Value>{});

    // Erase last: the branch above reads the op's successors.
    rewriter.eraseOp(op);
    return success();
  }
};

struct StringToSliceOpLowering : ConvertOpToLLVMPattern<StringToSliceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    StringToSliceOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto sliceType = mlir::go::cast<SliceType>(mlir::go::baseType(op.getType()));
    const auto elemType = mlir::go::baseType(sliceType.getElementType());
    std::string callee = "stringToSlice";
    if (auto intElem = mlir::dyn_cast<mlir::go::IntegerType>(elemType))
    {
      if (intElem.getWidth().value_or(0) == 32)
        callee = "stringToRuneSlice";
    }

    // Replace with runtime call.
    mlir::Value result = createRuntimeCall(
      rewriter,
      loc,
      callee,
      this->getTypeConverter(),
      mlir::SmallVector<mlir::Value>{ adaptor.getValue() })[0];
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct SliceOpLowering : ConvertOpToLLVMPattern<SliceOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(SliceOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto& dataLayout = goConv.getMLIRDataLayout();
    const auto expectedIndexType =
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);
    const auto convertedIndexType = this->getTypeConverter()->convertType(expectedIndexType);

    mlir::Value lowValue;
    mlir::Value highValue;
    mlir::Value maxValue;

    // Perform index type conversions.
    if (op.getLow())
    {
      lowValue = convertIndex(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        adaptor.getLow(),
        op.getLow().getType(),
        expectedIndexType,
        loc);
    }

    if (op.getHigh())
    {
      highValue = convertIndex(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        adaptor.getHigh(),
        op.getHigh().getType(),
        expectedIndexType,
        loc);
    }

    if (op.getMax())
    {
      maxValue = convertIndex(
        rewriter,
        dataLayout,
        this->getTypeConverter(),
        adaptor.getMax(),
        op.getMax().getType(),
        expectedIndexType,
        loc);
    }

    // Lower slice/array reslicing inline (native unsigned bounds check -> cold
    // runtime.panicslice + inbounds GEP). Strings continue using stringSlice.
    const auto ptrType = this->getPtrType();
    const bool freestanding = isFreestanding(op);

    mlir::Value result =
      mlir::TypeSwitch<mlir::Type, mlir::Value>(mlir::go::baseType(op.getInput().getType()))
        .Case(
          [&](mlir::go::SliceType T)
          {
            if (!op.getLow() && !op.getHigh() && !op.getMax())
            {
              return adaptor.getInput();
            }

            const Value basePtr = mlir::LLVM::ExtractValueOp::create(
              rewriter, loc, adaptor.getInput(), ArrayRef<int64_t>{ 0 });
            const Value lenVal = mlir::LLVM::ExtractValueOp::create(
              rewriter, loc, adaptor.getInput(), ArrayRef<int64_t>{ 1 });
            const Value capVal = mlir::LLVM::ExtractValueOp::create(
              rewriter, loc, adaptor.getInput(), ArrayRef<int64_t>{ 2 });

            const Value zero =
              mlir::LLVM::ConstantOp::create(rewriter, loc, convertedIndexType, 0);
            const Value low = op.getLow() ? lowValue : zero;
            const Value high = op.getHigh() ? highValue : lenVal;
            const Value max = op.getMax() ? maxValue : capVal;

            if (!freestanding)
            {
              mlir::Value failed;
              if (!op.getLow() && op.getHigh() && !op.getMax())
              {
                // s[:high] -> high ugt cap
                failed = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, high, capVal);
              }
              else if (op.getLow() && !op.getHigh() && !op.getMax())
              {
                // s[low:] -> low ugt len
                failed = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, low, lenVal);
              }
              else
              {
                // General s[low:high] / s[low:high:max]:
                // (low ugt high) | (high ugt max) | (max ugt cap)
                const Value c1 = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, low, high);
                const Value c2 = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, high, max);
                failed = mlir::LLVM::OrOp::create(rewriter, loc, c1, c2);
                if (op.getMax())
                {
                  const Value c3 = mlir::LLVM::ICmpOp::create(
                    rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, max, capVal);
                  failed = mlir::LLVM::OrOp::create(rewriter, loc, failed, c3);
                }
              }
              emitRuntimeCheck(op, failed, "panicslice", {}, this->getTypeConverter(), rewriter);
            }

            const auto elemLLVMType =
              this->getTypeConverter()->convertType(T.getElementType());
            const uint64_t elemSize = dataLayout.getTypeSize(elemLLVMType).getFixedValue();

            Value newPtr = basePtr;
            if (op.getLow() && elemSize > 0)
            {
              const Value gepPtr = mlir::LLVM::GEPOp::create(
                rewriter,
                loc,
                ptrType,
                elemLLVMType,
                basePtr,
                SmallVector<mlir::LLVM::GEPArg>{ low },
                mlir::LLVM::GEPNoWrapFlags::inbounds);
              const Value inCap = mlir::LLVM::ICmpOp::create(
                rewriter, loc, mlir::LLVM::ICmpPredicate::ult, low, capVal);
              newPtr = mlir::LLVM::SelectOp::create(rewriter, loc, inCap, gepPtr, basePtr);
            }

            const Value newLen =
              op.getLow() ? Value(mlir::LLVM::SubOp::create(rewriter, loc, high, low)) : high;
            const Value newCap =
              op.getLow() ? Value(mlir::LLVM::SubOp::create(rewriter, loc, max, low)) : max;

            if (!op.getLow() && !op.getMax())
            {
              return Value(mlir::LLVM::InsertValueOp::create(
                rewriter, loc, adaptor.getInput(), newLen, ArrayRef<int64_t>{ 1 }));
            }

            const auto resultStructT = mlir::dyn_cast_or_null<mlir::LLVM::LLVMStructType>(
              this->getTypeConverter()->convertType(op.getType()));
            Value res = mlir::LLVM::UndefOp::create(rewriter, loc, resultStructT);
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newPtr, ArrayRef<int64_t>{ 0 });
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newLen, ArrayRef<int64_t>{ 1 });
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newCap, ArrayRef<int64_t>{ 2 });
            return res;
          })
        .Case(
          [&](mlir::go::StringType)
          {
            const Value low =
              op.getLow() ? lowValue : mlir::LLVM::ConstantOp::create(rewriter, loc, convertedIndexType, 0);
            const Value high = op.getHigh()
              ? highValue
              : mlir::LLVM::ExtractValueOp::create(
                  rewriter, loc, adaptor.getInput(), ArrayRef<int64_t>{ 1 })
                  .getResult();

            // Gather runtime call arguments.
            SmallVector<Value, 3> args = { adaptor.getInput(), low, high };
            return createRuntimeCall(
              rewriter, loc, "stringSlice", this->getTypeConverter(), args)[0];
          })
        .Case(
          [&](mlir::go::PointerType T)
          {
            const auto arrayT = go::cast<ArrayType>(mlir::go::baseType(*T.getElementType()));
            const auto elementT = arrayT.getElementType();
            const auto elemLLVMType = this->getTypeConverter()->convertType(elementT);
            const uint64_t elemSize = dataLayout.getTypeSize(elemLLVMType).getFixedValue();
            const auto length = arrayT.getLength();
            const Value lengthVal =
              mlir::LLVM::ConstantOp::create(rewriter, loc, convertedIndexType, length);
            const Value zero =
              mlir::LLVM::ConstantOp::create(rewriter, loc, convertedIndexType, 0);

            const Value basePtr = adaptor.getInput();
            if (
              !freestanding &&
              !isa_and_nonnull<mlir::LLVM::AddressOfOp, mlir::LLVM::AllocaOp>(
                basePtr.getDefiningOp()))
            {
              const Value nullPtr = mlir::LLVM::ZeroOp::create(rewriter, loc, ptrType);
              const Value isNil = mlir::LLVM::ICmpOp::create(
                rewriter, loc, mlir::LLVM::ICmpPredicate::eq, basePtr, nullPtr);
              emitRuntimeCheck(op, isNil, "panicmem", {}, this->getTypeConverter(), rewriter);
            }

            const Value low = op.getLow() ? lowValue : zero;
            const Value high = op.getHigh() ? highValue : lengthVal;
            const Value max = op.getMax() ? maxValue : lengthVal;

            if (!freestanding && (op.getLow() || op.getHigh() || op.getMax()))
            {
              mlir::Value failed;
              if (!op.getLow() && op.getHigh() && !op.getMax())
              {
                failed = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, high, lengthVal);
              }
              else if (op.getLow() && !op.getHigh() && !op.getMax())
              {
                failed = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, low, lengthVal);
              }
              else
              {
                const Value c1 = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, low, high);
                const Value c2 = mlir::LLVM::ICmpOp::create(
                  rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, high, max);
                failed = mlir::LLVM::OrOp::create(rewriter, loc, c1, c2);
                if (op.getMax())
                {
                  const Value c3 = mlir::LLVM::ICmpOp::create(
                    rewriter, loc, mlir::LLVM::ICmpPredicate::ugt, max, lengthVal);
                  failed = mlir::LLVM::OrOp::create(rewriter, loc, failed, c3);
                }
              }
              emitRuntimeCheck(op, failed, "panicslice", {}, this->getTypeConverter(), rewriter);
            }

            Value newPtr = basePtr;
            if (op.getLow() && elemSize > 0)
            {
              const Value gepPtr = mlir::LLVM::GEPOp::create(
                rewriter,
                loc,
                ptrType,
                elemLLVMType,
                basePtr,
                SmallVector<mlir::LLVM::GEPArg>{ low },
                mlir::LLVM::GEPNoWrapFlags::inbounds);
              const Value inCap = mlir::LLVM::ICmpOp::create(
                rewriter, loc, mlir::LLVM::ICmpPredicate::ult, low, lengthVal);
              newPtr = mlir::LLVM::SelectOp::create(rewriter, loc, inCap, gepPtr, basePtr);
            }

            const Value newLen =
              op.getLow() ? Value(mlir::LLVM::SubOp::create(rewriter, loc, high, low)) : high;
            const Value newCap =
              op.getLow() ? Value(mlir::LLVM::SubOp::create(rewriter, loc, max, low)) : max;

            const auto resultStructT = mlir::dyn_cast_or_null<mlir::LLVM::LLVMStructType>(
              this->getTypeConverter()->convertType(op.getType()));
            Value res = mlir::LLVM::UndefOp::create(rewriter, loc, resultStructT);
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newPtr, ArrayRef<int64_t>{ 0 });
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newLen, ArrayRef<int64_t>{ 1 });
            res = mlir::LLVM::InsertValueOp::create(
              rewriter, loc, res, newCap, ArrayRef<int64_t>{ 2 });
            return res;
          });

    // Replace the operation.
    rewriter.replaceOp(op, result);
    return success();
  }
};

// A slice of a whole array at a known, non-nil address: {ptr, len, len},
// built from constants so it may be a global's static initializer.
struct SliceOfArrayOpLowering : ConvertOpToLLVMPattern<SliceOfArrayOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    SliceOfArrayOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto pointerT = go::cast<PointerType>(op.getArray().getType());
    const auto arrayT = go::cast<ArrayType>(mlir::go::baseType(*pointerT.getElementType()));
    const auto resultT =
      mlir::dyn_cast<mlir::LLVM::LLVMStructType>(this->getTypeConverter()->convertType(op.getType()));
    if (!resultT || resultT.getBody().size() != 3)
    {
      return op->emitOpError("expected a {ptr, len, cap} slice struct");
    }
    const auto intT = resultT.getBody()[1];
    const int64_t capVal = arrayT.getLength();
    const int64_t lenVal = op.getLength().value_or(capVal);
    const Value length = mlir::LLVM::ConstantOp::create(
      rewriter, loc, intT, rewriter.getIntegerAttr(intT, lenVal));
    const Value capacity = mlir::LLVM::ConstantOp::create(
      rewriter, loc, intT, rewriter.getIntegerAttr(intT, capVal));
    Value result = mlir::LLVM::UndefOp::create(rewriter, loc, resultT);
    result =
      mlir::LLVM::InsertValueOp::create(rewriter, loc, result, adaptor.getArray(), ArrayRef<int64_t>{ 0 });
    result = mlir::LLVM::InsertValueOp::create(rewriter, loc, result, length, ArrayRef<int64_t>{ 1 });
    result = mlir::LLVM::InsertValueOp::create(rewriter, loc, result, capacity, ArrayRef<int64_t>{ 2 });
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct SliceAddrOpLowering : ConvertOpToLLVMPattern<SliceAddrOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    SliceAddrOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto sliceType = mlir::go::cast<SliceType>(op.getSlice().getType());
    const auto elemLLVMType = this->getTypeConverter()->convertType(sliceType.getElementType());
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(this->getContext());
    const auto intPtrType = mlir::cast<mlir::IntegerType>(this->getIntPtrType());
    const auto goIntType =
      mlir::go::IntegerType::get(this->getContext(), mlir::go::IntegerType::Signed);

    const mlir::Value dataPtr =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getSlice(), ArrayRef<int64_t>{ 0 });
    const mlir::Value lenVal =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, adaptor.getSlice(), ArrayRef<int64_t>{ 1 });

    // Inline native-width bounds check (skipped in freestanding builds).
    if (!isFreestanding(op))
    {
      emitBoundsCheck(
        op,
        adaptor.getIndex(),
        op.getIndex().getType(),
        lenVal,
        goIntType,
        this->getTypeConverter(),
        rewriter);
    }

    // Index is now guaranteed in [0, len) <= INT_MAX; narrow/widen directly to
    // pointer-width integer for an inbounds GEP.
    mlir::Value idxVal = adaptor.getIndex();
    const auto idxIntTy = mlir::cast<mlir::IntegerType>(idxVal.getType());
    if (idxIntTy.getWidth() > intPtrType.getWidth())
    {
      idxVal = mlir::LLVM::TruncOp::create(rewriter, loc, intPtrType, idxVal);
    }
    else if (idxIntTy.getWidth() < intPtrType.getWidth())
    {
      if (go::isUnsigned(op.getIndex().getType()))
        idxVal = mlir::LLVM::ZExtOp::create(rewriter, loc, intPtrType, idxVal);
      else
        idxVal = mlir::LLVM::SExtOp::create(rewriter, loc, intPtrType, idxVal);
    }

    const mlir::Value result = mlir::LLVM::GEPOp::create(
      rewriter,
      loc,
      ptrType,
      elemLLVMType,
      dataPtr,
      SmallVector<mlir::LLVM::GEPArg>{ idxVal },
      mlir::LLVM::GEPNoWrapFlags::inbounds);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct SliceToArrayOpLowering : ConvertOpToLLVMPattern<SliceToArrayOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    SliceToArrayOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto resBaseType = mlir::go::baseType(op.getResult().getType());
    bool isPtr = false;
    mlir::go::ArrayType goArrType;
    if (auto ptrT = mlir::go::dyn_cast<mlir::go::PointerType>(resBaseType))
    {
      isPtr = true;
      goArrType = mlir::go::cast<mlir::go::ArrayType>(mlir::go::baseType(*ptrT.getElementType()));
    }
    else
    {
      goArrType = mlir::go::cast<mlir::go::ArrayType>(resBaseType);
    }

    const int64_t arrLen = goArrType.getLength();
    const auto ptrType = this->getPtrType();
    const mlir::Value sliceVal = adaptor.getValue();
    const mlir::Value dataPtr = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, ptrType, sliceVal, ArrayRef<int64_t>{ 0 });

    if (isPtr)
    {
      rewriter.replaceOp(op, dataPtr);
      return success();
    }

    const auto llvmArrType = this->getTypeConverter()->convertType(op.getResult().getType());
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    if (arrLen == 0 || dataLayout.getTypeSize(llvmArrType).getFixedValue() == 0)
    {
      rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(op, llvmArrType);
      return success();
    }

    const auto alignment = dataLayout.getTypeABIAlignment(llvmArrType);
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, llvmArrType, dataPtr, alignment);
    return success();
  }
};

struct SliceToStringOpLowering : ConvertOpToLLVMPattern<SliceToStringOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    SliceToStringOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto sliceType = mlir::go::cast<SliceType>(mlir::go::baseType(op.getValue().getType()));
    const auto elemType = mlir::go::baseType(sliceType.getElementType());
    std::string callee = "sliceToString";
    if (auto intElem = mlir::dyn_cast<mlir::go::IntegerType>(elemType))
    {
      if (intElem.getWidth().value_or(0) == 32)
        callee = "runeSliceToString";
    }

    // Replace with runtime call.
    mlir::Value result = createRuntimeCall(
      rewriter,
      loc,
      callee,
      this->getTypeConverter(),
      mlir::SmallVector<mlir::Value>{ adaptor.getValue() })[0];
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct StoreOpLowering : ConvertOpToLLVMPattern<StoreOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(StoreOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    auto addr = adaptor.getAddr();
    const auto& dataLayout = goConverter(this->getTypeConverter()).getMLIRDataLayout();
    auto value = adaptor.getValue();
    auto alignment = dataLayout.getTypeABIAlignment(value.getType());
    if (auto explicitAlign = op.getAlignment(); explicitAlign && *explicitAlign > 0)
    {
      alignment = static_cast<uint64_t>(*explicitAlign);
    }

    bool isVolatile = false;
    if (adaptor.getIsVolatile())
    {
      isVolatile = *adaptor.getIsVolatile();
    }

    mlir::LLVM::AtomicOrdering ordering = mlir::LLVM::AtomicOrdering::not_atomic;
    if (adaptor.getIsAtomic() && *adaptor.getIsAtomic())
    {
      ordering = mlir::LLVM::AtomicOrdering::release;
    }

    rewriter.replaceOpWithNewOp<mlir::LLVM::StoreOp>(
      op, value, addr, alignment, isVolatile, false, false, ordering);
    return success();
  }
};

struct TypeAssertOpLowering : ConvertOpToLLVMPattern<TypeAssertOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(
    TypeAssertOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const auto module = op->getParentOfType<ModuleOp>();
    const auto valueType = this->getTypeConverter()->convertType(op.getType(0));

    // Normalize non-empty source interface ({value, *_itab}) to _eface ({value, *_type}).
    mlir::Value srcEface = adaptor.getValue();
    if (isNonEmptyInterface(op.getValue().getType()))
    {
      srcEface =
        createRuntimeCall(rewriter, loc, "ifaceToEface", this->getTypeConverter(), { srcEface })[0];
    }

    // Create the type information for the asserted type.
    mlir::Type assertedType = op.getType(0);
    if (auto attr = op->getAttrOfType<mlir::TypeAttr>("assertedType"))
    {
      assertedType = attr.getValue();
    }
    auto typeInfoGlobalOp = createTypeInfo(
      rewriter, module, op.getLoc(), assertedType, goConverter(this->getTypeConverter()));
    const mlir::Value infoPtr = mlir::LLVM::AddressOfOp::create(rewriter, loc, typeInfoGlobalOp);
    // Assert the hasOk flag if the second result is present.
    const mlir::Value hasOk = mlir::LLVM::ConstantOp::create(
      rewriter,
      loc,
      mlir::IntegerType::get(rewriter.getContext(), 1),
      op.getNumResults() == 2 ? 1 : 0);

    // Non-empty interface assertion returns a freshly built/cached {value, *_itab}.
    if (isNonEmptyInterface(op.getType(0)))
    {
      auto results = createRuntimeCall(
        rewriter,
        loc,
        "interfaceAssertIface",
        this->getTypeConverter(),
        { srcEface, infoPtr, hasOk });
      SmallVector<mlir::Value> returnValues = { results[0] };
      if (op.getNumResults() == 2)
      {
        returnValues.push_back(results[1]);
      }
      rewriter.replaceOp(op, returnValues);
      return success();
    }

    SmallVector<mlir::Value> args = { srcEface, infoPtr, hasOk };
    // Create a runtime call to perform the type assertion.
    // Returns (result unsafe.Pointer, load bool, ok bool).
    auto results =
      createRuntimeCall(rewriter, loc, "interfaceAssert", this->getTypeConverter(), args);
    // Create blocks for handling the result.
    mlir::Block* trueDest;
    mlir::Block* falseDest;
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      trueDest =
        rewriter.createBlock(op->getParentRegion(), std::next(op->getBlock()->getIterator()));
    }
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      falseDest = rewriter.createBlock(op->getParentRegion(), std::next(trueDest->getIterator()));
    }
    // Conditionally branch based on ok (results[2]).
    mlir::LLVM::CondBrOp::create(rewriter, loc, results[2], trueDest, falseDest);
    // Split the type assert operation into the exit block.
    mlir::Block* exitDest = rewriter.splitBlock(op->getBlock(), op->getIterator());
    exitDest->addArgument(valueType, loc);
    // Build the true block.
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(trueDest);
      if (mlir::go::isa<mlir::go::InterfaceType>(op.getType(0)))
      {
        // Empty interface assertion preserves the concrete dynamic type
        // from the normalized _eface.
        mlir::LLVM::BrOp::create(
          rewriter, loc, mlir::SmallVector<mlir::Value>{ srcEface }, exitDest);
      }
      else
      {
        // Conditionally load based on the load flag (results[1]).
        // If "load" is false, the interface value slot already holds the value
        // as a pointer directly (e.g. for pointer types), so no dereference
        // is needed — just bitcast the raw pointer to the result type.
        mlir::Block* loadBlock;
        mlir::Block* noLoadBlock;
        mlir::Block* mergeBlock;
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          loadBlock =
            rewriter.createBlock(op->getParentRegion(), std::next(trueDest->getIterator()));
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          noLoadBlock =
            rewriter.createBlock(op->getParentRegion(), std::next(loadBlock->getIterator()));
        }
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          mergeBlock =
            rewriter.createBlock(op->getParentRegion(), std::next(noLoadBlock->getIterator()));
          mergeBlock->addArgument(valueType, loc);
        }
        // Branch on the load flag.
        mlir::LLVM::CondBrOp::create(rewriter, loc, results[1], loadBlock, noLoadBlock);
        // Load block: dereference the pointer to get the value.
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(loadBlock);
          mlir::Value loaded = mlir::LLVM::LoadOp::create(rewriter, loc, valueType, results[0]);
          mlir::LLVM::BrOp::create(
            rewriter, loc, mlir::SmallVector<mlir::Value>{ loaded }, mergeBlock);
        }

        // No-load block: the interface value slot holds the value directly.
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(noLoadBlock);
          mlir::Value value;
          if (mlir::isa<mlir::LLVM::LLVMPointerType>(valueType))
          {
            // Pointer result: results[0] is already the right type with opaque pointers.
            value = results[0];
          }
          else if (mlir::isa<mlir::IntegerType>(valueType))
          {
            // Integer result (including i1 for bool): convert pointer to integer.
            value = mlir::LLVM::PtrToIntOp::create(rewriter, loc, valueType, results[0]);
          }
          else if (auto floatType = mlir::dyn_cast<mlir::FloatType>(valueType))
          {
            // Direct-in-word float result: ptrtoint to same-width int, then bitcast.
            const auto intType = rewriter.getIntegerType(floatType.getWidth());
            mlir::Value bits = mlir::LLVM::PtrToIntOp::create(rewriter, loc, intType, results[0]);
            value = mlir::LLVM::BitcastOp::create(rewriter, loc, floatType, bits);
          }
          else
          {
            // Struct or other aggregate: must load regardless — fall back to load.
            value = mlir::LLVM::LoadOp::create(rewriter, loc, valueType, results[0]);
          }
          mlir::LLVM::BrOp::create(
            rewriter, loc, mlir::SmallVector<mlir::Value>{ value }, mergeBlock);
        }

        // Merge block branches to exit with the resolved value.
        {
          mlir::OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(mergeBlock);
          mlir::LLVM::BrOp::create(
            rewriter, loc, mlir::SmallVector<mlir::Value>{ mergeBlock->getArgument(0) }, exitDest);
        }
      }
    }
    // Build the false block.
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(falseDest);
      const mlir::Value value = mlir::LLVM::ZeroOp::create(rewriter, loc, valueType);
      mlir::LLVM::BrOp::create(rewriter, loc, mlir::SmallVector<mlir::Value>{ value }, exitDest);
    }
    SmallVector<mlir::Value> returnValues = { exitDest->getArgument(0) };
    if (op.getNumResults() == 2)
    {
      returnValues.push_back(results[2]);
    }
    // The block argument replaces the operation.
    rewriter.replaceOp(op, returnValues);
    return success();
  }
};

struct UnrealizedConversionCastOpLowering : ConvertOpToLLVMPattern<mlir::UnrealizedConversionCastOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    UnrealizedConversionCastOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    rewriter.replaceOp(op, op.getInputs());
    return success();
  }
};

struct ExtractOpLowering : ConvertOpToLLVMPattern<ExtractOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    ExtractOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto resultType = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::ExtractValueOp>(
      op, resultType, adaptor.getAggregate(), adaptor.getIndex());
    return success();
  }
};

struct InlineAsmOpLowering final : ConvertOpToLLVMPattern<InlineAsmOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  auto matchAndRewrite(InlineAsmOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const
    -> LogicalResult override
  {
    mlir::Type resultType;
    mlir::SmallVector<std::string> clobbers;
    mlir::SmallVector<mlir::Attribute> operandAttrs;
    mlir::SmallVector<mlir::Type> outputTypes;
    mlir::SmallVector<mlir::Value> outputPtrValues;
    mlir::SmallVector<mlir::Value> inputValues;

    const auto loc = op.getLoc();

    mlir::SmallVector<mlir::go::AsmConstraintAttr> outputConstraints;
    mlir::SmallVector<mlir::go::AsmConstraintAttr> pureInputConstraints;

    // Partition constraints into outputs (including InOut) followed by pure inputs.
    for (const auto& c : op.getConstraints())
    {
      const auto constraintAttr = mlir::cast<mlir::go::AsmConstraintAttr>(c);
      if (constraintAttr.getDirection().getOutput())
      {
        outputConstraints.push_back(constraintAttr);
      }
      else if (constraintAttr.getDirection().getInput())
      {
        pureInputConstraints.push_back(constraintAttr);
      }
    }

    mlir::SmallVector<std::string> constraintsCodes;
    mlir::SmallVector<std::pair<mlir::StringAttr, size_t>> aliasSubstitutions;

    const auto formatRegClass = [](llvm::StringRef cls) -> std::string {
      if (cls.size() > 1 && cls[0] != '^' && cls[0] != '@' && cls[0] != '{')
      {
        return "@" + std::to_string(cls.size()) + cls.str();
      }
      return cls.str();
    };

    // Emit all output constraint codes first ("=r", "=&r", ...).
    for (size_t i = 0; i < outputConstraints.size(); ++i)
    {
      const auto constraintAttr = outputConstraints[i];
      std::string modifier = "=";
      if (constraintAttr.getReserve())
      {
        modifier += "&";
      }
      constraintsCodes.push_back(modifier + formatRegClass(constraintAttr.getRegisterClass()));

      if (constraintAttr.getOperandIndex())
      {
        const auto index = constraintAttr.getOperandIndex().getInt();
        mlir::Value operand = op.getOperandValues()[index];
        outputTypes.push_back(operand.getType());
        outputPtrValues.push_back(adaptor.getOperandValues()[index]);
      }

      if (constraintAttr.getAlias())
      {
        aliasSubstitutions.emplace_back(constraintAttr.getAlias(), i);
      }
    }

    // Emit tied input constraints ("0", "1", ...) for InOut operands, loading
    // their initial values from the corresponding output pointers.
    size_t nextInputAsmIndex = outputConstraints.size();
    for (size_t i = 0; i < outputConstraints.size(); ++i)
    {
      const auto constraintAttr = outputConstraints[i];
      if (!constraintAttr.getDirection().getInput())
      {
        continue;
      }

      constraintsCodes.push_back(std::to_string(i));
      if (constraintAttr.getOperandIndex())
      {
        const auto index = constraintAttr.getOperandIndex().getInt();
        mlir::Value operand = op.getOperandValues()[index];
        mlir::Value ptrVal = adaptor.getOperandValues()[index];
        mlir::Type elemType = this->getPtrType();
        if (const auto ptrType = mlir::go::dyn_cast<mlir::go::PointerType>(operand.getType());
            ptrType && ptrType.getElementType().has_value())
        {
          elemType = typeConverter->convertType(*ptrType.getElementType());
        }
        mlir::Value initVal = mlir::LLVM::LoadOp::create(rewriter, loc, elemType, ptrVal);
        inputValues.push_back(initVal);
      }
      nextInputAsmIndex++;
    }

    // Emit pure input constraints after all output and tied-input codes.
    for (size_t i = 0; i < pureInputConstraints.size(); ++i)
    {
      const auto constraintAttr = pureInputConstraints[i];
      constraintsCodes.push_back(formatRegClass(constraintAttr.getRegisterClass()));
      if (constraintAttr.getOperandIndex())
      {
        const auto index = constraintAttr.getOperandIndex().getInt();
        inputValues.push_back(adaptor.getOperandValues()[index]);
      }
      if (constraintAttr.getAlias())
      {
        aliasSubstitutions.emplace_back(constraintAttr.getAlias(), nextInputAsmIndex);
      }
      nextInputAsmIndex++;
    }

    // Add clobbers last.
    for (const auto& attr : op.getRegisterClobbers())
    {
      const auto strAttr = mlir::cast<mlir::StringAttr>(attr);
      // Format the register string.
      std::string code = "~{" + strAttr.str() + "}";
      constraintsCodes.push_back(code);
    }

    // Format the constraint code string.
    const std::string constraintsStr =
      llvm::join(constraintsCodes.begin(), constraintsCodes.end(), ",");

    if (outputTypes.size() > 1)
    {
      mlir::SmallVector<mlir::Type> resultStructTypes;
      for (auto i : outputTypes)
      {
        const auto outputType = mlir::go::dyn_cast<mlir::go::PointerType>(i);
        resultStructTypes.push_back(typeConverter->convertType(*outputType.getElementType()));
      }
      resultType = mlir::LLVM::LLVMStructType::getLiteral(this->getContext(), resultStructTypes);
    }
    else if (outputTypes.size() == 1)
    {
      if (const auto outputType = mlir::go::dyn_cast<mlir::go::PointerType>(outputTypes[0]);
          outputType.getElementType().has_value())
      {
        resultType = typeConverter->convertType(*outputType.getElementType());
      }
      else
      {
        resultType = this->getPtrType();
      }
    }

    // Substitute the aliases in the assembly string with their indices.
    std::string asmStr = op.getAsmString().str();
    for (const auto& [aliasAttr, asmIdx] : aliasSubstitutions)
    {
      const std::string aliasStr = "{{" + aliasAttr.str() + "}}";
      const std::string indexStr = "$" + std::to_string(asmIdx);
      stringReplaceAll(asmStr, aliasStr, indexStr);
    }

    const auto asmStrAttr = mlir::StringAttr::get(this->getContext(), asmStr);

    auto inlineAsmOp = mlir::LLVM::InlineAsmOp::create(
      rewriter,
      loc,
      resultType,
      inputValues,
      asmStrAttr,
      constraintsStr,
      true,
      true,
      mlir::LLVM::TailCallKind::None,
      mlir::LLVM::AsmDialectAttr(),
      mlir::ArrayAttr());

    if (outputTypes.size() > 1)
    {
      for (size_t i = 0; i < outputPtrValues.size(); ++i)
      {
        mlir::Value resultValue = mlir::LLVM::ExtractValueOp::create(
          rewriter,
          loc,
          inlineAsmOp.getResult(0),
          mlir::SmallVector<int64_t>{ static_cast<int64_t>(i) });
        mlir::LLVM::StoreOp::create(rewriter, loc, resultValue, outputPtrValues[i]);
      }
    }
    else if (outputTypes.size() == 1)
    {
      mlir::LLVM::StoreOp::create(rewriter, loc, inlineAsmOp.getResult(0), outputPtrValues[0]);
    }

    // Remove the original operation.
    rewriter.eraseOp(op);

    return success();
  }
};

struct InsertOpLowering : ConvertOpToLLVMPattern<InsertOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(InsertOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    auto resultType = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, resultType, adaptor.getAggregate(), adaptor.getValue(), adaptor.getIndex());
    return success();
  }
};

struct YieldOpLowering : ConvertOpToLLVMPattern<YieldOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(YieldOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::ReturnOp>(op, adaptor.getInitializerValue());
    return success();
  }
};

static mlir::Value guardSignedDivOverflow(
  mlir::Location loc,
  mlir::Value lhs,
  mlir::Value rhs,
  ConversionPatternRewriter& rewriter)
{
  const auto intType = mlir::cast<mlir::IntegerType>(lhs.getType());
  const unsigned width = intType.getWidth();
  const mlir::Value minVal = mlir::LLVM::ConstantOp::create(
    rewriter,
    loc,
    intType,
    rewriter.getIntegerAttr(intType, llvm::APInt::getSignedMinValue(width)));
  const mlir::Value negOne = mlir::LLVM::ConstantOp::create(
    rewriter, loc, intType, rewriter.getIntegerAttr(intType, llvm::APInt::getAllOnes(width)));
  const mlir::Value one =
    mlir::LLVM::ConstantOp::create(rewriter, loc, intType, rewriter.getIntegerAttr(intType, 1));
  const mlir::Value isMin =
    mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::eq, lhs, minVal);
  const mlir::Value isNegOne =
    mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::eq, rhs, negOne);
  const mlir::Value isOverflow = mlir::LLVM::AndOp::create(rewriter, loc, isMin, isNegOne);
  // When lhs == MIN_INT and rhs == -1, replacing rhs with 1 yields MIN_INT for sdiv
  // and 0 for srem without triggering LLVM signed-division overflow UB.
  return mlir::LLVM::SelectOp::create(rewriter, loc, isOverflow, one, rhs);
}

struct DivCOpLowering : ConvertOpToLLVMPattern<DivCOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(DivCOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    const auto f64Type = rewriter.getF64Type();
    const auto c128Type =
      this->getTypeConverter()->convertType(mlir::ComplexType::get(f64Type));
    const auto resultType = this->getTypeConverter()->convertType(op.getType());
    const auto complexType = mlir::cast<mlir::ComplexType>(mlir::go::baseType(op.getType()));
    const bool is32 = complexType.getElementType().isF32();

    auto toComplex128 = [&](mlir::Value val) -> mlir::Value
    {
      if (!is32)
      {
        return val;
      }
      mlir::Value r32 =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 0 });
      mlir::Value i32 =
        mlir::LLVM::ExtractValueOp::create(rewriter, loc, val, ArrayRef<int64_t>{ 1 });
      mlir::Value r64 = mlir::LLVM::FPExtOp::create(rewriter, loc, f64Type, r32);
      mlir::Value i64 = mlir::LLVM::FPExtOp::create(rewriter, loc, f64Type, i32);
      mlir::Value out = mlir::LLVM::UndefOp::create(rewriter, loc, c128Type);
      out = mlir::LLVM::InsertValueOp::create(rewriter, loc, out, r64, ArrayRef<int64_t>{ 0 });
      out = mlir::LLVM::InsertValueOp::create(rewriter, loc, out, i64, ArrayRef<int64_t>{ 1 });
      return out;
    };

    mlir::Value lhs128 = toComplex128(adaptor.getLhs());
    mlir::Value rhs128 = toComplex128(adaptor.getRhs());

    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();
    const std::string symName = formatPackageSymbol("runtime", "complex128div");
    if (module && !goConv.hasSymbol(symName))
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      const auto fnType = mlir::LLVM::LLVMFunctionType::get(c128Type, { c128Type, c128Type });
      auto fn = mlir::LLVM::LLVMFuncOp::create(
        rewriter, rewriter.getUnknownLoc(), symName, fnType, mlir::LLVM::Linkage::External);
      const auto goC128 = mlir::ComplexType::get(f64Type);
      const auto goFnType =
        mlir::go::FunctionType::get(rewriter.getContext(), { goC128, goC128 }, { goC128 });
      fn->setAttr("originalType", mlir::TypeAttr::get(goFnType));

      CachedFuncMetadata meta;
      meta.llvmFuncType = fnType;
      meta.numResults = 1;
      meta.originalType = goFnType;
      meta.goFuncType = goFnType;
      goConv.registerFuncMetadata(symName, meta);
    }

    mlir::Value res128 = createRuntimeCall(
      rewriter, loc, "complex128div", this->getTypeConverter(), { lhs128, rhs128 })[0];

    if (!is32)
    {
      rewriter.replaceOp(op, res128);
      return success();
    }

    const auto f32Type = rewriter.getF32Type();
    mlir::Value r64 =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, res128, ArrayRef<int64_t>{ 0 });
    mlir::Value i64 =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, res128, ArrayRef<int64_t>{ 1 });
    mlir::Value r32 = mlir::LLVM::FPTruncOp::create(rewriter, loc, f32Type, r64);
    mlir::Value i32 = mlir::LLVM::FPTruncOp::create(rewriter, loc, f32Type, i64);
    mlir::Value res32 = mlir::LLVM::UndefOp::create(rewriter, loc, resultType);
    res32 = mlir::LLVM::InsertValueOp::create(rewriter, loc, res32, r32, ArrayRef<int64_t>{ 0 });
    res32 = mlir::LLVM::InsertValueOp::create(rewriter, loc, res32, i32, ArrayRef<int64_t>{ 1 });
    rewriter.replaceOp(op, res32);
    return success();
  }
};

struct DivSIOpLowering : ConvertOpToLLVMPattern<DivSIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(DivSIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const mlir::Value safeRhs =
      guardSignedDivOverflow(op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SDivOp>(op, adaptor.getLhs(), safeRhs);
    return success();
  }
};

struct DivUIOpLowering : ConvertOpToLLVMPattern<DivUIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(DivUIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::UDivOp>(op, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct RemSIOpLowering : ConvertOpToLLVMPattern<RemSIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(RemSIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const mlir::Value safeRhs =
      guardSignedDivOverflow(op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SRemOp>(op, adaptor.getLhs(), safeRhs);
    return success();
  }
};

struct RemUIOpLowering : ConvertOpToLLVMPattern<RemUIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(RemUIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    rewriter.replaceOpWithNewOp<mlir::LLVM::URemOp>(op, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct PreparedShift
{
  mlir::Value safeShift;
  mlir::Value over;
  mlir::Value zero;
};

static PreparedShift prepareShift(
  const mlir::Location loc,
  mlir::Value lhs,
  mlir::Value rhs,
  ConversionPatternRewriter& rewriter)
{
  const auto lhsType = mlir::cast<mlir::IntegerType>(lhs.getType());
  const auto rhsType = mlir::cast<mlir::IntegerType>(rhs.getType());

  const unsigned lhsWidth = lhsType.getWidth();
  const unsigned rhsWidth = rhsType.getWidth();
  const mlir::Value widthInRhs = mlir::LLVM::ConstantOp::create(
    rewriter, loc, rhsType, rewriter.getIntegerAttr(rhsType, lhsWidth));
  const mlir::Value over =
    mlir::LLVM::ICmpOp::create(rewriter, loc, mlir::LLVM::ICmpPredicate::uge, rhs, widthInRhs);

  mlir::Value coercedRhs = rhs;
  if (rhsWidth < lhsWidth)
    coercedRhs = mlir::LLVM::ZExtOp::create(rewriter, loc, lhsType, rhs);
  else if (rhsWidth > lhsWidth)
    coercedRhs = mlir::LLVM::TruncOp::create(rewriter, loc, lhsType, rhs);

  const mlir::Value zero =
    mlir::LLVM::ConstantOp::create(rewriter, loc, lhsType, rewriter.getIntegerAttr(lhsType, 0));
  const mlir::Value safeShift = mlir::LLVM::SelectOp::create(rewriter, loc, over, zero, coercedRhs);
  return { safeShift, over, zero };
}

struct ShlOpLowering : ConvertOpToLLVMPattern<ShlOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(ShlOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    const auto p = prepareShift(loc, adaptor.getLhs(), adaptor.getRhs(), rewriter);
    const mlir::Value shifted = mlir::LLVM::ShlOp::create(rewriter, loc, adaptor.getLhs(), p.safeShift);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(op, p.over, p.zero, shifted);
    return success();
  }
};

struct ShrUIOpLowering : ConvertOpToLLVMPattern<ShrUIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(ShrUIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    const auto p = prepareShift(loc, adaptor.getLhs(), adaptor.getRhs(), rewriter);
    const mlir::Value shifted = mlir::LLVM::LShrOp::create(rewriter, loc, adaptor.getLhs(), p.safeShift);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(op, p.over, p.zero, shifted);
    return success();
  }
};

struct ShrSIOpLowering : ConvertOpToLLVMPattern<ShrSIOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(ShrSIOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter)
    const override
  {
    const auto loc = op.getLoc();
    const auto lhsType = mlir::cast<mlir::IntegerType>(adaptor.getLhs().getType());
    const auto p = prepareShift(loc, adaptor.getLhs(), adaptor.getRhs(), rewriter);
    const mlir::Value shifted = mlir::LLVM::AShrOp::create(rewriter, loc, adaptor.getLhs(), p.safeShift);
    const mlir::Value maxShift = mlir::LLVM::ConstantOp::create(
      rewriter, loc, lhsType, rewriter.getIntegerAttr(lhsType, lhsType.getWidth() - 1));
    const mlir::Value sign = mlir::LLVM::AShrOp::create(rewriter, loc, adaptor.getLhs(), maxShift);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(op, p.over, sign, shifted);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// C Interop Lowering Patterns (go.c.*)
//===----------------------------------------------------------------------===//

static mlir::IntegerType chooseBitfieldStorageType(
  mlir::MLIRContext* ctx,
  int32_t bitOffset,
  int32_t bitWidth)
{
  const int32_t totalBits = bitOffset + bitWidth;
  if (totalBits <= 8)
    return mlir::IntegerType::get(ctx, 8);
  if (totalBits <= 16)
    return mlir::IntegerType::get(ctx, 16);
  if (totalBits <= 32)
    return mlir::IntegerType::get(ctx, 32);
  return mlir::IntegerType::get(ctx, 64);
}

struct CCallOpLowering : ConvertOpToLLVMPattern<CCallOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CCallOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();

    const bool errnoOut = op.getErrnoOut().value_or(false);
    const bool isVariadic = op.getIsVariadic().value_or(false);

    SmallVector<Type> convResults;
    if (failed(this->getTypeConverter()->convertTypes(op.getResultTypes(), convResults)))
      return op->emitError("failed to convert go.c.call result types");

    const size_t cResultCount = errnoOut ? (convResults.size() > 0 ? convResults.size() - 1 : 0)
                                         : convResults.size();
    mlir::Type llvmRetType = mlir::LLVM::LLVMVoidType::get(ctx);
    if (cResultCount == 1)
      llvmRetType = convResults[0];
    else if (cResultCount > 1)
      llvmRetType = mlir::LLVM::LLVMStructType::getLiteral(ctx, ArrayRef<Type>(convResults).take_front(cResultCount));

    SmallVector<Value> operands(adaptor.getCallOperands().begin(), adaptor.getCallOperands().end());
    SmallVector<Type> paramTypes;
    int32_t fixedCount = op.getFixedParamCount();
    if (!isVariadic || fixedCount < 0 || static_cast<size_t>(fixedCount) > operands.size())
      fixedCount = static_cast<int32_t>(operands.size());
    paramTypes.reserve(fixedCount);
    for (int32_t i = 0; i < fixedCount; ++i)
      paramTypes.push_back(operands[i].getType());

    const auto fnType = mlir::LLVM::LLVMFunctionType::get(llvmRetType, paramTypes, isVariadic);
    const StringRef callee = op.getCallee();

    if (module)
    {
      auto attachAttrs = [&](mlir::LLVM::LLVMFuncOp fnOp) {
        const uint64_t noescapeMask = static_cast<uint64_t>(op.getNoescapeMask());
        const uint64_t readonlyMask = static_cast<uint64_t>(op.getReadonlyMask());
        for (int32_t i = 0; i < fixedCount && i < 64; ++i)
        {
          if (isa<mlir::LLVM::LLVMPointerType>(paramTypes[i]))
          {
            if (readonlyMask & (uint64_t(1) << i))
              fnOp.setArgAttr(i, mlir::LLVM::LLVMDialect::getReadonlyAttrName(), rewriter.getUnitAttr());
            if (noescapeMask & (uint64_t(1) << i))
              fnOp.setArgAttr(i, mlir::LLVM::LLVMDialect::getNoCaptureAttrName(), rewriter.getUnitAttr());
          }
        }
      };

      if (auto existing = module.lookupSymbol<mlir::LLVM::LLVMFuncOp>(callee))
      {
        if (existing.isExternal() && existing.getFunctionType() != fnType)
        {
          existing.setFunctionType(fnType);
          attachAttrs(existing);
        }
      }
      else if (!goConv.hasSymbol(callee) && !module.lookupSymbol(callee))
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        auto fnOp = mlir::LLVM::LLVMFuncOp::create(
          rewriter, rewriter.getUnknownLoc(), callee, fnType, mlir::LLVM::Linkage::External);
        attachAttrs(fnOp);
        goConv.registerSymbol(callee);
      }
    }

    mlir::Value errnoAddr;
    const auto i32Type = rewriter.getI32Type();
    if (errnoOut)
    {
      if (module && !goConv.hasSymbol("errno") && !module.lookupSymbol("errno"))
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        mlir::LLVM::GlobalOp::create(
          rewriter,
          rewriter.getUnknownLoc(),
          i32Type,
          /*isConstant=*/false,
          mlir::LLVM::Linkage::External,
          "errno",
          Attribute(),
          /*alignment=*/4);
        goConv.registerSymbol("errno");
      }
      const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
      errnoAddr = mlir::LLVM::AddressOfOp::create(rewriter, loc, ptrType, "errno");
      auto zero = mlir::LLVM::ConstantOp::create(rewriter, loc, i32Type, 0);
      mlir::LLVM::StoreOp::create(rewriter, loc, zero, errnoAddr, /*alignment=*/4);
    }

    auto callOp = mlir::LLVM::CallOp::create(
      rewriter,
      loc,
      fnType,
      mlir::FlatSymbolRefAttr::get(ctx, callee),
      operands);

    SmallVector<Value> replacements;
    if (cResultCount == 1)
    {
      replacements.push_back(callOp.getResult());
    }
    else if (cResultCount > 1)
    {
      Value agg = callOp.getResult();
      for (size_t i = 0; i < cResultCount; ++i)
        replacements.push_back(mlir::LLVM::ExtractValueOp::create(rewriter, loc, agg, i));
    }

    if (errnoOut)
    {
      Value errCode = mlir::LLVM::LoadOp::create(rewriter, loc, i32Type, errnoAddr, /*alignment=*/4);
      auto errRes = createRuntimeCall(
        rewriter, loc, "cgoErrnoError", this->getTypeConverter(), { errCode });
      replacements.push_back(errRes[0]);
    }

    rewriter.replaceOp(op, replacements);
    return success();
  }
};

struct CBitfieldLoadOpLowering : ConvertOpToLLVMPattern<CBitfieldLoadOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CBitfieldLoadOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto* ctx = rewriter.getContext();
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto i8Type = rewriter.getI8Type();

    const int64_t byteOffset = op.getByteOffset();
    const int32_t bitOffset = op.getBitOffset();
    const int32_t bitWidth = op.getBitWidth();
    const bool isSigned = op.getIsSigned().value_or(false);
    const bool isVolatile = op.getIsVolatile().value_or(false);

    Value basePtr = adaptor.getPtr();
    Value fieldPtr = basePtr;
    if (byteOffset != 0)
    {
      fieldPtr = mlir::LLVM::GEPOp::create(
        rewriter,
        loc,
        ptrType,
        i8Type,
        basePtr,
        ArrayRef<mlir::LLVM::GEPArg>{ static_cast<int32_t>(byteOffset) });
    }

    auto storageTy = chooseBitfieldStorageType(ctx, bitOffset, bitWidth);
    const unsigned storageBits = storageTy.getWidth();
    Value raw = mlir::LLVM::LoadOp::create(
      rewriter, loc, storageTy, fieldPtr, /*alignment=*/1, isVolatile);

    Value extracted;
    if (isSigned)
    {
      const int32_t leftShift = static_cast<int32_t>(storageBits) - (bitOffset + bitWidth);
      const int32_t rightShift = static_cast<int32_t>(storageBits) - bitWidth;
      Value v = raw;
      if (leftShift > 0)
      {
        Value shlAmt = mlir::LLVM::ConstantOp::create(
          rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, leftShift));
        v = mlir::LLVM::ShlOp::create(rewriter, loc, v, shlAmt);
      }
      if (rightShift > 0)
      {
        Value ashrAmt = mlir::LLVM::ConstantOp::create(
          rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, rightShift));
        v = mlir::LLVM::AShrOp::create(rewriter, loc, v, ashrAmt);
      }
      extracted = v;
    }
    else
    {
      Value v = raw;
      if (bitOffset > 0)
      {
        Value shrAmt = mlir::LLVM::ConstantOp::create(
          rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, bitOffset));
        v = mlir::LLVM::LShrOp::create(rewriter, loc, v, shrAmt);
      }
      if (static_cast<unsigned>(bitWidth) < storageBits)
      {
        const uint64_t mask = (uint64_t(1) << bitWidth) - 1;
        Value maskVal = mlir::LLVM::ConstantOp::create(
          rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, mask));
        v = mlir::LLVM::AndOp::create(rewriter, loc, v, maskVal);
      }
      extracted = v;
    }

    auto resTy = mlir::cast<mlir::IntegerType>(this->typeConverter->convertType(op.getType()));
    if (resTy.getWidth() < storageBits)
      extracted = mlir::LLVM::TruncOp::create(rewriter, loc, resTy, extracted);
    else if (resTy.getWidth() > storageBits)
    {
      if (isSigned)
        extracted = mlir::LLVM::SExtOp::create(rewriter, loc, resTy, extracted);
      else
        extracted = mlir::LLVM::ZExtOp::create(rewriter, loc, resTy, extracted);
    }

    rewriter.replaceOp(op, extracted);
    return success();
  }
};

struct CBitfieldStoreOpLowering : ConvertOpToLLVMPattern<CBitfieldStoreOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CBitfieldStoreOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    auto* ctx = rewriter.getContext();
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto i8Type = rewriter.getI8Type();

    const int64_t byteOffset = op.getByteOffset();
    const int32_t bitOffset = op.getBitOffset();
    const int32_t bitWidth = op.getBitWidth();
    const bool isVolatile = op.getIsVolatile().value_or(false);

    Value basePtr = adaptor.getPtr();
    Value fieldPtr = basePtr;
    if (byteOffset != 0)
    {
      fieldPtr = mlir::LLVM::GEPOp::create(
        rewriter,
        loc,
        ptrType,
        i8Type,
        basePtr,
        ArrayRef<mlir::LLVM::GEPArg>{ static_cast<int32_t>(byteOffset) });
    }

    auto storageTy = chooseBitfieldStorageType(ctx, bitOffset, bitWidth);
    const unsigned storageBits = storageTy.getWidth();
    Value cur = mlir::LLVM::LoadOp::create(
      rewriter, loc, storageTy, fieldPtr, /*alignment=*/1, isVolatile);

    Value val = adaptor.getValue();
    auto valTy = mlir::cast<mlir::IntegerType>(val.getType());
    if (valTy.getWidth() > storageBits)
      val = mlir::LLVM::TruncOp::create(rewriter, loc, storageTy, val);
    else if (valTy.getWidth() < storageBits)
      val = mlir::LLVM::ZExtOp::create(rewriter, loc, storageTy, val);

    const uint64_t fieldMask = (bitWidth >= 64) ? ~uint64_t(0) : ((uint64_t(1) << bitWidth) - 1);
    const uint64_t shiftedMask = fieldMask << bitOffset;
    const uint64_t clearMask = ~shiftedMask;

    Value clearMaskVal = mlir::LLVM::ConstantOp::create(
      rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, clearMask));
    Value fieldMaskVal = mlir::LLVM::ConstantOp::create(
      rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, fieldMask));

    Value cleared = mlir::LLVM::AndOp::create(rewriter, loc, cur, clearMaskVal);
    Value maskedVal = mlir::LLVM::AndOp::create(rewriter, loc, val, fieldMaskVal);
    if (bitOffset > 0)
    {
      Value shlAmt = mlir::LLVM::ConstantOp::create(
        rewriter, loc, storageTy, rewriter.getIntegerAttr(storageTy, bitOffset));
      maskedVal = mlir::LLVM::ShlOp::create(rewriter, loc, maskedVal, shlAmt);
    }
    Value updated = mlir::LLVM::OrOp::create(rewriter, loc, cleared, maskedVal);
    mlir::LLVM::StoreOp::create(
      rewriter, loc, updated, fieldPtr, /*alignment=*/1, isVolatile);

    rewriter.eraseOp(op);
    return success();
  }
};

struct CByteGEPOpLowering : ConvertOpToLLVMPattern<CByteGEPOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CByteGEPOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    const int64_t byteOffset = op.getByteOffset();
    if (byteOffset == 0)
    {
      rewriter.replaceOp(op, adaptor.getPtr());
      return success();
    }
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op,
      ptrType,
      rewriter.getI8Type(),
      adaptor.getPtr(),
      ArrayRef<mlir::LLVM::GEPArg>{ static_cast<int32_t>(byteOffset) });
    return success();
  }
};

struct CGlobalOpLowering : ConvertOpToLLVMPattern<CGlobalOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CGlobalOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();
    const StringRef sym = op.getSymbol();
    const auto elemTy = this->typeConverter->convertType(op.getElementType());
    const bool isConst = op.getIsConst().value_or(false);

    if (module && !goConv.hasSymbol(sym) && !module.lookupSymbol(sym))
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      mlir::LLVM::GlobalOp::create(
        rewriter,
        rewriter.getUnknownLoc(),
        elemTy,
        isConst,
        mlir::LLVM::Linkage::External,
        sym,
        Attribute());
      goConv.registerSymbol(sym);
    }

    const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(op, ptrType, sym);
    return success();
  }
};

struct CTrampolineOpLowering : ConvertOpToLLVMPattern<CTrampolineOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CTrampolineOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();
    const StringRef sym = op.getCallee();

    if (module && !goConv.hasSymbol(sym) && !module.lookupSymbol(sym))
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      const auto voidTy = mlir::LLVM::LLVMVoidType::get(ctx);
      const auto fnTy = mlir::LLVM::LLVMFunctionType::get(voidTy, {}, /*isVarArg=*/false);
      mlir::LLVM::LLVMFuncOp::create(
        rewriter,
        rewriter.getUnknownLoc(),
        sym,
        fnTy,
        mlir::LLVM::Linkage::External);
      goConv.registerSymbol(sym);
    }

    const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(op, ptrType, sym);
    return success();
  }
};

struct CCStringOpLowering : ConvertOpToLLVMPattern<CCStringOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CCStringOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();

    std::string nulStr = op.getValue().str();
    nulStr.push_back('\0');
    const uint64_t hash = llvm::hash_value(llvm::StringRef(nulStr));
    const std::string globalName =
      "__sigo_cstr_" + llvm::utohexstr(hash) + "_" + std::to_string(nulStr.size());

    if (module && !goConv.hasSymbol(globalName) && !module.lookupSymbol(globalName))
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      const auto arrayT = mlir::LLVM::LLVMArrayType::get(rewriter.getI8Type(), nulStr.size());
      auto global = mlir::LLVM::GlobalOp::create(
        rewriter,
        rewriter.getUnknownLoc(),
        arrayT,
        /*isConstant=*/true,
        mlir::LLVM::Linkage::Internal,
        globalName,
        rewriter.getStringAttr(nulStr),
        /*alignment=*/1);
      global.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
      goConv.registerSymbol(globalName);
    }

    const auto ptrType = mlir::LLVM::LLVMPointerType::get(ctx);
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(op, ptrType, globalName);
    return success();
  }
};

static void ensureVaIntrinsicDecl(
  ConversionPatternRewriter& rewriter,
  const mlir::go::LLVMTypeConverter& goConv,
  StringRef name,
  mlir::LLVM::LLVMFunctionType fnType)
{
  auto module = goConv.getModule();
  if (module && !goConv.hasSymbol(name) && !module.lookupSymbol(name))
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    mlir::LLVM::LLVMFuncOp::create(
      rewriter, rewriter.getUnknownLoc(), name, fnType, mlir::LLVM::Linkage::External);
    goConv.registerSymbol(name);
  }
}

struct CVaStartOpLowering : ConvertOpToLLVMPattern<CVaStartOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CVaStartOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto voidTy = mlir::LLVM::LLVMVoidType::get(ctx);
    const auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto fnTy = mlir::LLVM::LLVMFunctionType::get(voidTy, { ptrTy }, /*isVarArg=*/false);
    ensureVaIntrinsicDecl(rewriter, goConv, "llvm.va_start.p0", fnTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
      op, fnTy, mlir::FlatSymbolRefAttr::get(ctx, "llvm.va_start.p0"), ValueRange{ adaptor.getAp() });
    return success();
  }
};

struct CVaEndOpLowering : ConvertOpToLLVMPattern<CVaEndOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CVaEndOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto voidTy = mlir::LLVM::LLVMVoidType::get(ctx);
    const auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto fnTy = mlir::LLVM::LLVMFunctionType::get(voidTy, { ptrTy }, /*isVarArg=*/false);
    ensureVaIntrinsicDecl(rewriter, goConv, "llvm.va_end.p0", fnTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
      op, fnTy, mlir::FlatSymbolRefAttr::get(ctx, "llvm.va_end.p0"), ValueRange{ adaptor.getAp() });
    return success();
  }
};

struct CVaCopyOpLowering : ConvertOpToLLVMPattern<CVaCopyOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CVaCopyOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto& goConv = goConverter(this->getTypeConverter());
    const auto voidTy = mlir::LLVM::LLVMVoidType::get(ctx);
    const auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto fnTy =
      mlir::LLVM::LLVMFunctionType::get(voidTy, { ptrTy, ptrTy }, /*isVarArg=*/false);
    ensureVaIntrinsicDecl(rewriter, goConv, "llvm.va_copy.p0", fnTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
      op,
      fnTy,
      mlir::FlatSymbolRefAttr::get(ctx, "llvm.va_copy.p0"),
      ValueRange{ adaptor.getDst(), adaptor.getSrc() });
    return success();
  }
};

struct CVaArgOpLowering : ConvertOpToLLVMPattern<CVaArgOp>
{
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(
    CVaArgOp op,
    OpAdaptor adaptor,
    ConversionPatternRewriter& rewriter) const override
  {
    auto* ctx = rewriter.getContext();
    const auto loc = op.getLoc();
    const auto& goConv = goConverter(this->getTypeConverter());
    auto module = goConv.getModule();

    const mlir::Type resTy = this->typeConverter->convertType(op.getResult().getType());
    if (!resTy)
      return op->emitError("failed to convert go.c.va_arg result type");

    const auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
    const auto i8Ty = rewriter.getI8Type();
    const auto i32Ty = rewriter.getI32Type();
    const auto intPtrTy = this->getTypeConverter()->getIndexType();
    const uint64_t ptrBytes = this->getTypeConverter()->getPointerBitwidth() / 8;

    const mlir::DataLayout dl(module);
    const uint64_t elemSize = dl.getTypeSize(resTy);
    const uint64_t elemAlign = std::max<uint64_t>(ptrBytes, dl.getTypeABIAlignment(resTy));
    const uint64_t argBytes = ((elemSize + ptrBytes - 1) / ptrBytes) * ptrBytes;

    auto tripleAttr = module->getAttrOfType<mlir::StringAttr>("llvm.target_triple");
    const StringRef triple = tripleAttr ? tripleAttr.getValue() : "";

    Value ap = adaptor.getAp();
    if (triple.starts_with("xtensa"))
    {
      // Xtensa ABI: struct __va_list_tag { ptr __va_stk; ptr __va_reg; i32 __va_ndx; }
      // Register save area holds bytes [0..24); stack overflow starts at byte offset 32.
      Value stk = mlir::LLVM::LoadOp::create(rewriter, loc, ptrTy, ap, /*alignment=*/4);
      Value regSlot = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptrTy, i8Ty, ap, ArrayRef<mlir::LLVM::GEPArg>{ int32_t(4) });
      Value reg = mlir::LLVM::LoadOp::create(rewriter, loc, ptrTy, regSlot, /*alignment=*/4);
      Value ndxSlot = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptrTy, i8Ty, ap, ArrayRef<mlir::LLVM::GEPArg>{ int32_t(8) });
      Value origNdx = mlir::LLVM::LoadOp::create(rewriter, loc, i32Ty, ndxSlot, /*alignment=*/4);

      Value alignedNdx = origNdx;
      if (elemAlign > 4)
      {
        Value addMask = mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, int32_t(elemAlign - 1));
        Value andMask =
          mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, int32_t(~(elemAlign - 1)));
        Value bumped = mlir::LLVM::AddOp::create(rewriter, loc, origNdx, addMask);
        alignedNdx = mlir::LLVM::AndOp::create(rewriter, loc, bumped, andMask);
      }

      Value argBytesVal = mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, int32_t(argBytes));
      Value endInRegs = mlir::LLVM::AddOp::create(rewriter, loc, alignedNdx, argBytesVal);
      Value regLimit = mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, int32_t(24));
      Value inRegs = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::ule, endInRegs, regLimit);

      Value stkBase = mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, int32_t(32));
      Value belowStk = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::ult, alignedNdx, stkBase);
      Value stkNdx = mlir::LLVM::SelectOp::create(rewriter, loc, belowStk, stkBase, alignedNdx);

      Value regElem = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptrTy, i8Ty, reg, ArrayRef<mlir::LLVM::GEPArg>{ alignedNdx });
      Value stkElem = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptrTy, i8Ty, stk, ArrayRef<mlir::LLVM::GEPArg>{ stkNdx });
      Value elemPtr = mlir::LLVM::SelectOp::create(rewriter, loc, inRegs, regElem, stkElem);

      Value stkNext = mlir::LLVM::AddOp::create(rewriter, loc, stkNdx, argBytesVal);
      Value finalNdx = mlir::LLVM::SelectOp::create(rewriter, loc, inRegs, endInRegs, stkNext);
      mlir::LLVM::StoreOp::create(rewriter, loc, finalNdx, ndxSlot, /*alignment=*/4);

      rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
        op, resTy, elemPtr, /*alignment=*/static_cast<unsigned>(elemAlign));
      return success();
    }

    // ARM32 (AAPCS) and RISC-V 32 (ILP32): va_list holds a direct pointer into
    // the variadic argument area; align up to max(ptrSize, abiAlign), load, and advance.
    Value curPtr = mlir::LLVM::LoadOp::create(
      rewriter, loc, ptrTy, ap, /*alignment=*/static_cast<unsigned>(ptrBytes));
    if (elemAlign > ptrBytes)
    {
      Value curInt = mlir::LLVM::PtrToIntOp::create(rewriter, loc, intPtrTy, curPtr);
      Value addMask = mlir::LLVM::ConstantOp::create(
        rewriter, loc, intPtrTy, rewriter.getIntegerAttr(intPtrTy, int64_t(elemAlign - 1)));
      Value andMask = mlir::LLVM::ConstantOp::create(
        rewriter, loc, intPtrTy, rewriter.getIntegerAttr(intPtrTy, ~int64_t(elemAlign - 1)));
      Value bumped = mlir::LLVM::AddOp::create(rewriter, loc, curInt, addMask);
      Value alignedInt = mlir::LLVM::AndOp::create(rewriter, loc, bumped, andMask);
      curPtr = mlir::LLVM::IntToPtrOp::create(rewriter, loc, ptrTy, alignedInt);
    }

    Value nextPtr = mlir::LLVM::GEPOp::create(
      rewriter, loc, ptrTy, i8Ty, curPtr, ArrayRef<mlir::LLVM::GEPArg>{ int32_t(argBytes) });
    mlir::LLVM::StoreOp::create(
      rewriter, loc, nextPtr, ap, /*alignment=*/static_cast<unsigned>(ptrBytes));

    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, resTy, curPtr, /*alignment=*/static_cast<unsigned>(elemAlign));
    return success();
  }
};
} // namespace transforms::LLVM

void populateGoToLLVMConversionPatterns(
  mlir::LLVMTypeConverter& converter,
  RewritePatternSet& patterns)
{
  // clang-format off
  patterns.add<
      transforms::LLVM::EraseFreestandingCheck<BoundsCheckOp>,
      transforms::LLVM::EraseFreestandingCheck<DivCheckOp>,
      transforms::LLVM::EraseFreestandingCheck<NilPointerCheckOp>,
      transforms::LLVM::EraseFreestandingCheck<ShiftCheckOp>,
      transforms::LLVM::EraseFreestandingCheck<SliceToArrayCheckOp>>(converter);
  patterns.add<
      transforms::LLVM::AddressOfOpLowering,
      transforms::LLVM::AddStrOpLowering,
      transforms::LLVM::AllocaOpLowering,
      transforms::LLVM::AtomicAddIOpLowering,
      transforms::LLVM::AtomicCompareAndSwapIOpLowering,
      transforms::LLVM::AtomicSwapIOpLowering,
      transforms::LLVM::BitcastOpLowering,
      transforms::LLVM::BoundsCheckOpLowering,
      transforms::LLVM::DivCheckOpLowering,
      transforms::LLVM::ShiftCheckOpLowering,
      transforms::LLVM::SliceToArrayCheckOpLowering,
      transforms::LLVM::BuiltInCallOpLowering,
      transforms::LLVM::CallIndirectOpLowering,
      transforms::LLVM::CCallOpLowering,
      transforms::LLVM::CBitfieldLoadOpLowering,
      transforms::LLVM::CBitfieldStoreOpLowering,
      transforms::LLVM::CByteGEPOpLowering,
      transforms::LLVM::CGlobalOpLowering,
      transforms::LLVM::CTrampolineOpLowering,
      transforms::LLVM::CCStringOpLowering,
      transforms::LLVM::CVaStartOpLowering,
      transforms::LLVM::CVaEndOpLowering,
      transforms::LLVM::CVaCopyOpLowering,
      transforms::LLVM::CVaArgOpLowering,
      transforms::LLVM::ChangeInterfaceOpLowering,
      transforms::LLVM::ChanOfStateOpLowering,
      transforms::LLVM::ChanRangeOpLowering,
      transforms::LLVM::ChanSelectOpLowering,
      transforms::LLVM::ChanSendOpLowering,
      transforms::LLVM::ChanRecvOpLowering,
      transforms::LLVM::ConstantDeclOpLowering,
      transforms::LLVM::DebugValueOpLowering,
      transforms::LLVM::ConstantOpLowering,
      transforms::LLVM::CmpArrayOpLowering,
      transforms::LLVM::CmpInterfaceOpLowering,
      transforms::LLVM::CmpNilOpLowering,
      transforms::LLVM::CmpStringOpLowering,
      transforms::LLVM::DeferOpLowering,
      transforms::LLVM::DivCOpLowering,
      transforms::LLVM::DivSIOpLowering,
      transforms::LLVM::DivUIOpLowering,
      transforms::LLVM::ExtractOpLowering,
      transforms::LLVM::GetElementPointerOpLowering,
      transforms::LLVM::GlobalOpLowering,
      transforms::LLVM::GlobalCtorsOpLowering,
      transforms::LLVM::GoOpLowering,
      transforms::LLVM::InlineAsmOpLowering,
      transforms::LLVM::InsertOpLowering,
      transforms::LLVM::InterfaceCallOpLowering,
      transforms::LLVM::InterfaceDataOpLowering,
      transforms::LLVM::InterfaceTypeOpLowering,
      transforms::LLVM::IntToPtrOpLowering,
      transforms::LLVM::IntToStringOpLowering,
      transforms::LLVM::LiteralOpLowering,
      transforms::LLVM::LoadOpLowering,
      transforms::LLVM::MakeInterfaceOpLowering,
      transforms::LLVM::MakeMapOpLowering,
      transforms::LLVM::MakeSliceOpLowering,
      transforms::LLVM::MapAddrOpLowering,
      transforms::LLVM::MapLookupOpLowering,
      transforms::LLVM::MapRangeOpLowering,
      transforms::LLVM::NilPointerCheckOpLowering,
      transforms::LLVM::PanicOpLowering,
      transforms::LLVM::PointerToFunctionOpLowering,
      transforms::LLVM::PtrToIntOpLowering,
      transforms::LLVM::RecoverOpLowering,
      transforms::LLVM::RecvOpLowering,
      transforms::LLVM::RemSIOpLowering,
      transforms::LLVM::RemUIOpLowering,
      transforms::LLVM::RunDefersLowering,
      transforms::LLVM::ShlOpLowering,
      transforms::LLVM::ShrSIOpLowering,
      transforms::LLVM::ShrUIOpLowering,
      transforms::LLVM::SliceOpLowering,
      transforms::LLVM::SliceOfArrayOpLowering,
      transforms::LLVM::SliceAddrOpLowering,
      transforms::LLVM::SliceToArrayOpLowering,
      transforms::LLVM::SliceToStringOpLowering,
      transforms::LLVM::StringAddrOpLowering,
      transforms::LLVM::StringRangeOpLowering,
      transforms::LLVM::StringToSliceOpLowering,
      transforms::LLVM::StoreOpLowering,
      transforms::LLVM::TypeAssertOpLowering,
      transforms::LLVM::TypeDescriptorAddrOpLowering,
      transforms::LLVM::UnrealizedConversionCastOpLowering,
      transforms::LLVM::YieldOpLowering,
      transforms::LLVM::ZeroOpLowering
  >(converter);
  // clang-format off
}

} // namespace mlir::go
