#include "Go/Transforms/Passes.h"

#include <mlir/Conversion/ArithToLLVM/ArithToLLVM.h>
#include <mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h>
#include <mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h>
#include <mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h>
#include <mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h>
#include <mlir/Conversion/LLVMCommon/ConversionTarget.h>
#include <mlir/Conversion/LLVMCommon/Pattern.h>
#include <mlir/Conversion/LLVMCommon/TypeConverter.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Complex/IR/Complex.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Transforms/DialectConversion.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"

namespace mlir::go
{
#define GEN_PASS_DEF_LOWERTOCOREPASS
#define GEN_PASS_DEF_LOWERTOLLVMPASS
#include "Go/Transforms/Passes.h.inc"

struct LowerToCorePass : impl::LowerToCorePassBase<LowerToCorePass>
{
  using LowerToCorePassBase<LowerToCorePass>::LowerToCorePassBase;

  void runOnOperation() final
  {
    auto module = getOperation();

    CoreTypeConverter typeConverter(module);
    ConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());

    // Target the module for rewriting
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<complex::ComplexDialect>();
    target.addLegalDialect<cf::ControlFlowDialect>();
    target.addLegalDialect<func::FuncDialect>();
    target.addLegalDialect<LLVM::LLVMDialect>();

    // populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, typeConverter);
    // populateCallOpTypeConversionPattern(patterns, typeConverter);
    // populateReturnOpTypeConversionPattern(patterns, typeConverter);

    // Mark illegal operations
    target.addIllegalOp<AddCOp>();
    target.addIllegalOp<AddFOp>();
    target.addIllegalOp<AddIOp>();
    target.addIllegalOp<AndOp>();
    target.addIllegalOp<AndNotOp>();

    target.addDynamicallyLegalOp<BitcastOp>(
      [](BitcastOp op)
      {
        if (const Type operandType = mlir::go::baseType(op.getValue().getType());
            mlir::go::isa<mlir::go::IntegerType>(operandType) ||
            mlir::go::isa<mlir::FloatType>(operandType) ||
            mlir::go::isa<mlir::ComplexType>(operandType))
        {
          return false;
        }
        return true;
      });

    target.addIllegalOp<BranchOp>();

    target.addDynamicallyLegalOp<BuiltInCallOp>(
      [](BuiltInCallOp op)
      {
        return StringSwitch<bool>(op.getCallee())
          .Case("complex", false)
          .Case("imag", false)
          .Case("real", false)
          .Default(true);
      });

    target.addIllegalOp<CallOp>();
    target.addIllegalOp<ComplexOp>();
    target.addIllegalOp<CmpCOp>();
    target.addIllegalOp<CmpFOp>();
    target.addIllegalOp<CmpIOp>();
    target.addIllegalOp<ComplementOp>();
    target.addIllegalOp<CondBranchOp>();

    target.addDynamicallyLegalOp<ConstantOp>(
      [](ConstantOp op)
      {
        auto resultType = op.getResult().getType();

        // String constants are lowered by the LLVM pass.
        return go::isa<StringType>(resultType);
      });

    target.addIllegalOp<DivFOp>();

    target.addDynamicallyLegalOp<GlobalOp>(
      [](GlobalOp op)
      {
        if (!op.getInitializerBlock())
        {
          // Globals with no initializer block will be converted in the LLVM pass.
          return true;
        }

        // Globals with invalid initializers will be converted to functions during the this pass.
        return succeeded(op.hasValidInitializer());
      });

    target.addIllegalOp<FloatExtendOp>();
    target.addIllegalOp<FloatToUnsignedIntOp>();
    target.addIllegalOp<FloatToSignedIntOp>();
    target.addIllegalOp<FloatTruncateOp>();
    target.addIllegalOp<mlir::go::FuncOp>();
    target.addIllegalOp<ImagOp>();
    target.addIllegalOp<IntTruncateOp>();
    target.addIllegalOp<LiteralOp>();
    target.addIllegalOp<MakeInterfaceOp>();
    target.addIllegalOp<MulCOp>();
    target.addIllegalOp<MulFOp>();
    target.addIllegalOp<MulIOp>();
    target.addIllegalOp<NegCOp>();
    target.addIllegalOp<NegFOp>();
    target.addIllegalOp<NegIOp>();
    target.addIllegalOp<NotOp>();
    target.addIllegalOp<OrOp>();
    target.addIllegalOp<RealOp>();
    target.addIllegalOp<RemFOp>();
    target.addIllegalOp<ReturnOp>();
    target.addIllegalOp<SignedExtendOp>();
    target.addIllegalOp<SignedIntToFloatOp>();
    target.addIllegalOp<SubCOp>();
    target.addIllegalOp<SubFOp>();
    target.addIllegalOp<SubIOp>();
    target.addIllegalOp<UnsignedIntToFloatOp>();
    target.addIllegalOp<XorOp>();

    target.addDynamicallyLegalOp<YieldOp>(
      [](YieldOp op)
      {
        // Only convert a yield op if it belongs to a global with an invalid initializer block.
        if (auto globalOp = op->getParentOfType<GlobalOp>())
        {
          if (globalOp->hasAttr("go.global.preserveBody"))
          {
            return true;
          }
          return succeeded(globalOp.hasValidInitializer());
        }
        // Usage of yield outside a global operation initializer is invalid and won't be converted
        // by this pass.
        return true;
      });

    target.addIllegalOp<ZeroExtendOp>();

    // Mark legal operations
    target.addLegalOp<AddressOfOp>();
    target.addLegalOp<AddStrOp>();
    target.addLegalOp<AllocaOp>();
    target.addLegalOp<ConstantDeclOp>();
    target.addLegalOp<AtomicAddIOp>();
    target.addLegalOp<AtomicCompareAndSwapIOp>();
    target.addLegalOp<AtomicSwapIOp>();
    target.addLegalOp<func::CallIndirectOp>();
    target.addLegalOp<CallIndirectOp>();
    target.addLegalOp<ChangeInterfaceOp>();
    target.addLegalOp<ChanRangeOp>();
    target.addLegalOp<ChanRecvOp>();
    target.addLegalOp<ChanSelectOp>();
    target.addLegalOp<ChanSendOp>();
    target.addLegalOp<func::ConstantOp>();
    target.addLegalOp<CmpInterfaceOp>();
    target.addLegalOp<CmpNilOp>();
    target.addLegalOp<CmpStringOp>();
    target.addLegalOp<DeferOp>();
    target.addLegalOp<DivCOp>();
    target.addLegalOp<DivSIOp>();
    target.addLegalOp<DivUIOp>();
    target.addLegalOp<ExtractOp>();
    target.addLegalOp<FunctionToPointerOp>();
    target.addLegalOp<GetElementPointerOp>();
    target.addLegalOp<GlobalCtorsOp>();
    target.addLegalOp<GoOp>();
    target.addLegalOp<InlineAsmOp>();
    target.addLegalOp<InsertOp>();
    target.addLegalOp<InterfaceCallOp>();
    target.addLegalOp<IntToPtrOp>();
    target.addLegalOp<IntToStringOp>();
    target.addLegalOp<LoadOp>();
    target.addLegalOp<MakeInterfaceOp>();
    target.addLegalOp<MakeMapOp>();
    target.addLegalOp<MakeSliceOp>();
    target.addLegalOp<MapAddrOp>();
    target.addLegalOp<MapLookupOp>();
    target.addLegalOp<MapRangeOp>();
    target.addLegalOp<NilPointerCheckOp>();
    target.addLegalOp<PanicOp>();
    target.addLegalOp<PointerToFunctionOp>();
    target.addLegalOp<PtrToIntOp>();
    target.addLegalOp<RecoverOp>();
    target.addLegalOp<RecvOp>();
    target.addLegalOp<RemSIOp>();
    target.addLegalOp<RemUIOp>();
    target.addLegalOp<RunDefersOp>();
    target.addLegalOp<ShlOp>();
    target.addLegalOp<ShrSIOp>();
    target.addLegalOp<ShrUIOp>();
    target.addLegalOp<SliceAddrOp>();
    target.addLegalOp<SliceOp>();
    target.addLegalOp<SliceToArrayOp>();
    target.addLegalOp<SliceToStringOp>();
    target.addLegalOp<StringAddrOp>();
    target.addLegalOp<StringRangeOp>();
    target.addLegalOp<StringToSliceOp>();
    target.addLegalOp<StoreOp>();
    target.addLegalOp<TypeAssertOp>();
    target.addLegalOp<ZeroOp>();

    populateGoToCoreConversionPatterns(module.getContext(), typeConverter, patterns);
    if (failed(applyFullConversion(module, target, std::move(patterns))))
    {
      signalPassFailure();
    }
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<GoDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<complex::ComplexDialect>();
    registry.insert<cf::ControlFlowDialect>();
    registry.insert<func::FuncDialect>();
    registry.insert<LLVM::LLVMDialect>();
  }
};

// Aggregate copies at least this large are lowered to llvm.memmove.
static constexpr uint64_t kMinAggregateCopyBytes = 64;

// Returns the base pointer ptr is derived from, looking through GEPs.
static Value stripGEPs(Value ptr)
{
  while (auto gep = ptr.getDefiningOp<mlir::LLVM::GEPOp>())
  {
    ptr = gep.getBase();
  }
  return ptr;
}

// Reports whether ptr is an alloca whose address (or any GEP of it) is only
// ever loaded from, stored to or copied through, so no other pointer can
// refer to it.
static bool isNonEscapingAlloca(Value ptr)
{
  if (!ptr.getDefiningOp<mlir::LLVM::AllocaOp>())
  {
    return false;
  }

  SmallVector<Value> worklist{ ptr };
  while (!worklist.empty())
  {
    const Value value = worklist.pop_back_val();
    for (Operation* user : value.getUsers())
    {
      if (auto gep = dyn_cast<mlir::LLVM::GEPOp>(user); gep && gep.getBase() == value)
      {
        worklist.push_back(gep.getResult());
        continue;
      }
      if (auto store = dyn_cast<mlir::LLVM::StoreOp>(user))
      {
        if (store.getValue() == value)
        {
          return false;
        }
        continue;
      }
      if (isa<mlir::LLVM::LoadOp,
              mlir::LLVM::MemsetOp,
              mlir::LLVM::MemcpyOp,
              mlir::LLVM::MemmoveOp,
              mlir::LLVM::DbgDeclareOp,
              mlir::LLVM::DbgValueOp,
              mlir::LLVM::LifetimeStartOp,
              mlir::LLVM::LifetimeEndOp>(user))
      {
        continue;
      }
      return false;
    }
  }
  return true;
}

// Returns the pointer op writes through, or null if op is not a plain write.
static Value getWrittenPointer(Operation* op)
{
  if (auto store = dyn_cast<mlir::LLVM::StoreOp>(op))
  {
    return store.getAddr();
  }
  if (auto memset = dyn_cast<mlir::LLVM::MemsetOp>(op))
  {
    return memset.getDst();
  }
  if (auto memcpy = dyn_cast<mlir::LLVM::MemcpyOp>(op))
  {
    return memcpy.getDst();
  }
  if (auto memmove = dyn_cast<mlir::LLVM::MemmoveOp>(op))
  {
    return memmove.getDst();
  }
  return {};
}

// Reports whether op may write the memory at src, which a pending aggregate
// copy reads. Debug and lifetime markers write nothing, runtime.alloc only
// returns fresh memory, and a write into a non-escaping stack slot other than
// src's cannot reach src.
static bool mayClobber(Operation* op, Value src)
{
  if (isa<mlir::LLVM::DbgDeclareOp,
          mlir::LLVM::DbgValueOp,
          mlir::LLVM::DbgLabelOp,
          mlir::LLVM::LifetimeStartOp,
          mlir::LLVM::LifetimeEndOp>(op))
  {
    return false;
  }
  if (auto call = dyn_cast<mlir::LLVM::CallOp>(op))
  {
    if (const auto callee = call.getCallee(); callee && *callee == "runtime.alloc")
    {
      return false;
    }
  }
  if (isMemoryEffectFree(op))
  {
    return false;
  }
  if (const Value written = getWrittenPointer(op))
  {
    const Value base = stripGEPs(written);
    if (base != stripGEPs(src) && isNonEscapingAlloca(base))
    {
      return false;
    }
  }
  auto effects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effects)
  {
    return true;
  }
  return effects.hasEffect<MemoryEffects::Write>() || effects.hasEffect<MemoryEffects::Free>();
}

// Rewrites a store of a large aggregate loaded in the same block (and used
// nowhere else) into llvm.memmove. LLVM's instruction selector splits a
// first-class aggregate load or store into one operation per scalar element,
// so copying a struct that holds a big array takes time and memory in
// proportion to the array's length: copying a 128 MiB array this way takes
// tens of GiB.
static void lowerLargeAggregateCopies(ModuleOp module, const DataLayout& dataLayout)
{
  auto* context = module.getContext();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(context);
  const auto lenType =
    mlir::IntegerType::get(context, dataLayout.getTypeSizeInBits(ptrType).getFixedValue());

  SmallVector<mlir::LLVM::StoreOp> stores;
  module.walk([&](mlir::LLVM::StoreOp store) { stores.push_back(store); });
  for (auto store : stores)
  {
    auto load = store.getValue().getDefiningOp<mlir::LLVM::LoadOp>();
    if (!load || !load->hasOneUse() || load->getBlock() != store->getBlock())
    {
      continue;
    }

    const auto type = load.getType();
    if (!isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(type))
    {
      continue;
    }
    if (load.getVolatile_() || store.getVolatile_() ||
        load.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic ||
        store.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
    {
      continue;
    }

    const uint64_t size = dataLayout.getTypeSize(type).getFixedValue();
    if (size < kMinAggregateCopyBytes)
    {
      continue;
    }

    // The copy now happens at the store, so nothing in between may change
    // the source.
    bool clobbered = false;
    for (Operation* op = load->getNextNode(); op != store.getOperation(); op = op->getNextNode())
    {
      if (mayClobber(op, load.getAddr()))
      {
        clobbered = true;
        break;
      }
    }
    if (clobbered)
    {
      continue;
    }

    // memmove rather than memcpy: nothing proves the source and destination
    // do not overlap.
    OpBuilder builder(store);
    const Value len = mlir::LLVM::ConstantOp::create(
      builder, store.getLoc(), lenType, builder.getIntegerAttr(lenType, size));
    mlir::LLVM::MemmoveOp::create(
      builder, store.getLoc(), store.getAddr(), load.getAddr(), len, /*isVolatile=*/false);
    store.erase();
    load.erase();
  }
}

struct LowerToLLVMPass : impl::LowerToLLVMPassBase<LowerToLLVMPass>
{
  using LowerToLLVMPassBase<LowerToLLVMPass>::LowerToLLVMPassBase;

  void runOnOperation() final
  {
    // Get the module that will be lowered to LLVM
    auto module = getOperation();
    auto dataLayout = DataLayout(module);

    LowerToLLVMOptions options(&getContext(), dataLayout);
    if (auto dataLayoutStr = dyn_cast<StringAttr>(module->getAttr("llvm.data_layout"));
        dataLayoutStr)
    {
      llvm::DataLayout llvmDataLayout(dataLayoutStr);
      options.dataLayout = llvmDataLayout;
    }

    LLVMTypeConverter typeConverter(module, options);
    LLVMConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());

    // Target the module for rewriting
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<mlir::LLVM::LLVMDialect>();

    // The Go dialect is illegal
    target.addIllegalDialect<GoDialect>();
    //target.addIllegalOp<mlir::UnrealizedConversionCastOp>();

    // Add the required patterns already in MLIR
    // Without a symbol table collection, func.call lowering finds each callee
    // with a linear scan of the module.
    SymbolTableCollection symbolTables;
    populateFuncToLLVMConversionPatterns(typeConverter, patterns, &symbolTables);
    cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
    populateComplexToLLVMConversionPatterns(typeConverter, patterns);
    arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);

    // Add each of the patterns required to lower the Go dialect operations to their respective
    // LLVM dialect operations.

    populateGoToLLVMConversionPatterns(typeConverter, patterns);

    // Completely lower. One-shot conversion skips the bookkeeping rollback needs,
    // so no pattern may modify IR and then fail to match.
    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(applyFullConversion(module, target, std::move(patterns), config)))
    {
      signalPassFailure();
      return;
    }

    lowerLargeAggregateCopies(module, dataLayout);

    // Lower runtime.callerPC() to return ptrtoint(llvm.returnaddress(0)) so
    // defer wrappers can record the exact return-address region for recover().
    if (auto callerPCFn =
          dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(module.lookupSymbol("runtime.callerPC"));
        callerPCFn && !callerPCFn.isExternal() && !callerPCFn.getBody().empty())
    {
      const auto loc = callerPCFn.getLoc();
      const auto ptrType = mlir::LLVM::LLVMPointerType::get(&getContext());
      const auto i32Type = mlir::IntegerType::get(&getContext(), 32);
      const auto intrFnType = mlir::LLVM::LLVMFunctionType::get(ptrType, { i32Type });
      if (!module.lookupSymbol("llvm.returnaddress.p0"))
      {
        OpBuilder modBuilder(module.getBody(), module.getBody()->begin());
        mlir::LLVM::LLVMFuncOp::create(
          modBuilder,
          modBuilder.getUnknownLoc(),
          "llvm.returnaddress.p0",
          intrFnType,
          mlir::LLVM::Linkage::External);
      }
      callerPCFn.getBody().getBlocks().clear();
      OpBuilder entryBuilder(&getContext());
      Block* entry = callerPCFn.addEntryBlock(entryBuilder);
      OpBuilder fnBuilder(entry, entry->begin());
      Value zero = mlir::LLVM::ConstantOp::create(fnBuilder, loc, i32Type, 0);
      auto callOp = mlir::LLVM::CallOp::create(
        fnBuilder,
        loc,
        intrFnType,
        FlatSymbolRefAttr::get(&getContext(), "llvm.returnaddress.p0"),
        ValueRange{ zero });
      callOp.getProperties().operandSegmentSizes = { { 1, 0 } };
      callOp.getProperties().op_bundle_sizes = fnBuilder.getDenseI32ArrayAttr({});
      Value pc = mlir::LLVM::PtrToIntOp::create(
        fnBuilder, loc, callerPCFn.getFunctionType().getReturnType(), callOp.getResult());
      mlir::LLVM::ReturnOp::create(fnBuilder, loc, ValueRange{ pc });
    }

    // Hoist all constant-size LLVM::AllocaOps in non-entry blocks to the start
    // of each function's entry block so LLVM treats them as static stack slots
    // (avoiding dynamic stack adjustments that fail on ARM Thumb-2 frames and
    // preventing stack leaks in loops or after defer entry-block splitting).
    // Also enable a frame pointer ("frame-pointer"="non-leaf") on functions
    // with large outgoing call frames (>= 1024 bytes) or dynamic allocas to
    // work around an upstream LLVM ARM/Thumb-2 backend bug where
    // !hasReservedCallFrame(MF) (triggered at MaxCallFrameSize >= 2047) leaves
    // hasFP(MF) == false and asserts when RegScavenger accesses its emergency
    // spill slot via SP.
    module.walk(
      [&](mlir::LLVM::LLVMFuncOp funcOp)
      {
        if (auto sectionAttr = funcOp->getAttrOfType<mlir::StringAttr>("go.section"))
        {
          if (!sectionAttr.getValue().empty() && !funcOp.isExternal())
          {
            funcOp.setSection(sectionAttr.getValue());
            funcOp.setNoInline(true);
          }
          funcOp->removeAttr("go.section");
        }

        if (funcOp.isExternal() || funcOp.getBody().empty())
          return;
        Block& entryBlock = funcOp.getBody().front();
        SmallVector<mlir::LLVM::AllocaOp> toHoist;
        bool needsFramePointer = false;

        for (Block& block : funcOp.getBody())
        {
          const bool isEntry = (&block == &entryBlock);
          for (Operation& op : block)
          {
            if (auto allocaOp = dyn_cast<mlir::LLVM::AllocaOp>(&op))
            {
              if (auto sizeConst = allocaOp.getArraySize().getDefiningOp<mlir::LLVM::ConstantOp>())
              {
                (void)sizeConst;
                if (!isEntry)
                  toHoist.push_back(allocaOp);
              }
              else if (!isEntry)
              {
                needsFramePointer = true;
              }
            }
            else if (auto callOp = dyn_cast<mlir::LLVM::CallOp>(&op))
            {
              uint64_t callArgBytes = 0;
              for (Value operand : callOp.getOperands())
              {
                const auto sz = dataLayout.getTypeSize(operand.getType());
                if (!sz.isScalable())
                {
                  callArgBytes = llvm::alignTo(callArgBytes, 8) + sz.getFixedValue();
                }
              }
              if (callArgBytes >= 1024)
              {
                needsFramePointer = true;
              }
            }
          }
        }

        if (needsFramePointer && !funcOp.getFramePointerAttr())
        {
          funcOp.setFramePointerAttr(mlir::LLVM::FramePointerKindAttr::get(
            &getContext(), mlir::LLVM::framePointerKind::FramePointerKind::NonLeaf));
        }

        if (toHoist.empty())
          return;
        OpBuilder builder(&entryBlock, entryBlock.begin());
        for (auto allocaOp : toHoist)
        {
          auto sizeConst = allocaOp.getArraySize().getDefiningOp<mlir::LLVM::ConstantOp>();
          auto newSize = mlir::LLVM::ConstantOp::create(
            builder, allocaOp.getLoc(), sizeConst.getType(), sizeConst.getValue());
          allocaOp.getArraySizeMutable().assign(newSize.getResult());
          allocaOp->moveAfter(newSize);
          builder.setInsertionPointAfter(allocaOp);
        }
      });
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<GoDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<complex::ComplexDialect>();
    registry.insert<cf::ControlFlowDialect>();
    registry.insert<func::FuncDialect>();
    registry.insert<LLVM::LLVMDialect>();
  }
};
} // namespace mlir::go
