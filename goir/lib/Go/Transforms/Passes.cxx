#include "Go/Transforms/Passes.h"

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>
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
#include "Go/Transforms/TypeInfo.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_LOWERTOCOREPASS
#define GEN_PASS_DEF_LOWERTOLLVMPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{
void prepareFreestandingSymbols(ModuleOp module, ArrayAttr rootsAttr)
{
  llvm::DenseSet<StringRef> roots;
  for (Attribute attr : rootsAttr)
  {
    if (auto str = dyn_cast<StringAttr>(attr))
      roots.insert(str.getValue());
  }

  MLIRContext* context = module.getContext();
  const auto internal = mlir::LLVM::LinkageAttr::get(context, mlir::LLVM::Linkage::Internal);
  for (Operation& op : module.getBody()->getOperations())
  {
    if (auto funcOp = dyn_cast<mlir::LLVM::LLVMFuncOp>(op))
    {
      // Nothing unwinds in a freestanding build: panics trap.
      funcOp.setNoUnwind(true);
      if (funcOp.isExternal() || roots.contains(funcOp.getSymName()))
        continue;
      funcOp.setLinkageAttr(internal);
      funcOp.setPrivate();
    }
    else if (auto globalOp = dyn_cast<mlir::LLVM::GlobalOp>(op))
    {
      if (roots.contains(globalOp.getSymName()))
        continue;
      if (!globalOp.getValueOrNull() && !globalOp.getInitializerBlock())
        continue;
      if (globalOp.getLinkage() == mlir::LLVM::Linkage::Appending)
        continue;
      globalOp.setLinkageAttr(internal);
      SymbolTable::setSymbolVisibility(globalOp, SymbolTable::Visibility::Private);
    }
  }
}

// Rewrites direct calls to @runtime.gcWriteBarrier(%slot, %val) into an inline
// store + fast-path check of @runtime.gcWriteBarrierEnabled, branching to
// @runtime.gcWriteBarrierSlow(%val) only while marking is active.
void inlineGCWriteBarriers(ModuleOp module)
{
  if (auto optAttr = module->getAttrOfType<StringAttr>("go.opt_level"))
  {
    if (optAttr.getValue() == "0")
      return;
  }

  auto enabledGlobal =
    dyn_cast_or_null<mlir::LLVM::GlobalOp>(module.lookupSymbol("runtime.gcWriteBarrierEnabled"));
  auto slowFn =
    dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(module.lookupSymbol("runtime.gcWriteBarrierSlow"));
  if (!enabledGlobal || !slowFn)
    return;

  const bool isSMP = module->hasAttr("go.smp");
  MLIRContext* context = module.getContext();
  const auto i32Ty = mlir::IntegerType::get(context, 32);
  const auto slowFnType = slowFn.getFunctionType();
  const auto slowSym = FlatSymbolRefAttr::get(context, "runtime.gcWriteBarrierSlow");

  SmallVector<mlir::LLVM::CallOp> calls;
  module.walk(
    [&](mlir::LLVM::LLVMFuncOp funcOp)
    {
      if (funcOp.isExternal() || funcOp.getSymName() == "runtime.gcWriteBarrier")
        return;
      funcOp.walk(
        [&](mlir::LLVM::CallOp call)
        {
          if (auto callee = call.getCallee();
              callee && *callee == "runtime.gcWriteBarrier" && call.getNumOperands() == 2)
          {
            calls.push_back(call);
          }
        });
    });

  for (mlir::LLVM::CallOp call : calls)
  {
    const Location loc = call.getLoc();
    const Value slot = call.getOperand(0);
    const Value val = call.getOperand(1);

    Block* compareBlock = call->getBlock();
    Block* continueBlock = compareBlock->splitBlock(call->getIterator());
    Block* slowBlock = new Block();
    continueBlock->getParent()->getBlocks().insert(continueBlock->getIterator(), slowBlock);

    OpBuilder b(context);
    b.setInsertionPointToEnd(compareBlock);
    mlir::LLVM::StoreOp::create(b, loc, val, slot);
    Value flagAddr = mlir::LLVM::AddressOfOp::create(b, loc, enabledGlobal);
    Value flag = mlir::LLVM::LoadOp::create(
      b,
      loc,
      i32Ty,
      flagAddr,
      /*alignment=*/4,
      /*isVolatile=*/!isSMP,
      /*isNonTemporal=*/false,
      /*isInvariant=*/false,
      /*isInvariantGroup=*/false,
      isSMP ? mlir::LLVM::AtomicOrdering::acquire : mlir::LLVM::AtomicOrdering::not_atomic);
    Value zero = mlir::LLVM::ConstantOp::create(b, loc, i32Ty, 0);
    Value active =
      mlir::LLVM::ICmpOp::create(b, loc, mlir::LLVM::ICmpPredicate::ne, flag, zero);
    mlir::LLVM::CondBrOp::create(b, loc, active, slowBlock, continueBlock);

    b.setInsertionPointToStart(slowBlock);
    auto slowCall = mlir::LLVM::CallOp::create(b, loc, slowFnType, slowSym, ValueRange{ val });
    slowCall.getProperties().operandSegmentSizes = { { 1, 0 } };
    slowCall.getProperties().op_bundle_sizes = b.getDenseI32ArrayAttr({});
    mlir::LLVM::BrOp::create(b, loc, continueBlock);

    call.erase();
  }
}

// Internalizes non-exported Go functions and globals in whole-program firmware
// builds so LLVM IPSCCP, DeadArgElim, and FunctionAttrs can optimize across
// Go package boundaries (matching whole-program LTO while respecting noinline).
void internalizeWholeProgramSymbols(ModuleOp module)
{
  if (module->hasAttr("go.partitioned"))
  {
    // Strip internal go.exported markers before LLVM translation, but keep
    // symbols externally linkable across cached LLVM object partitions.
    for (Operation& op : module.getBody()->getOperations())
    {
      if (op.hasAttr("go.exported"))
        op.removeAttr("go.exported");
    }
    return;
  }

  const bool wholeProgram = module->hasAttr("go.whole_program");
  MLIRContext* context = module.getContext();
  const auto internal = mlir::LLVM::LinkageAttr::get(context, mlir::LLVM::Linkage::Internal);

  llvm::DenseSet<StringRef> pinned;
  if (wholeProgram)
  {
    for (Operation& op : module.getBody()->getOperations())
    {
      if (auto ctors = dyn_cast<mlir::LLVM::GlobalCtorsOp>(op))
      {
        for (Attribute attr : ctors.getCtors())
        {
          if (auto sym = dyn_cast<FlatSymbolRefAttr>(attr))
            pinned.insert(sym.getValue());
        }
      }
      else if (auto globalOp = dyn_cast<mlir::LLVM::GlobalOp>(op))
      {
        const StringRef name = globalOp.getSymName();
        if (name == "llvm.used" || name == "llvm.compiler.used")
        {
          globalOp.walk(
            [&](mlir::LLVM::AddressOfOp addrOf) { pinned.insert(addrOf.getGlobalName()); });
        }
      }
    }
  }

  for (Operation& op : module.getBody()->getOperations())
  {
    if (auto funcOp = dyn_cast<mlir::LLVM::LLVMFuncOp>(op))
    {
      const bool exported = funcOp->hasAttr("go.exported");
      if (exported)
        funcOp->removeAttr("go.exported");

      if (!wholeProgram)
        continue;

      const StringRef name = funcOp.getSymName();
      const bool isInternalRuntimeBridge =
        name.starts_with("runtime.reflect_") || name.starts_with("runtime.mem_") ||
        name.starts_with("runtime.mapLookup") || name.starts_with("runtime.mapAddr") ||
        name.starts_with("runtime.cond") || name == "runtime.newcoro" ||
        name == "runtime.coroswitch" || name == "runtime.panicdivide" ||
        name == "runtime.panicshift" || name == "runtime.panicslice" ||
        name == "runtime.panicindex" || name == "runtime.panicSliceConvert" ||
        name == "runtime.intToString" || name == "runtime.complex128div" ||
        name == "runtime.rand32" || name == "runtime.rand" || name == "runtime.randn";
      if (funcOp.isExternal() || (exported && !isInternalRuntimeBridge))
        continue;
      if (funcOp.getLinkage() != mlir::LLVM::Linkage::External)
        continue;
      if (funcOp.getSection().has_value() || funcOp->hasAttr("go.section"))
        continue;

      if (
        name == "main" || name == "main.main" || name == "__go_pkg_init" ||
        name == "runtime.panicmem" || name.starts_with("sigo_") || name.starts_with("_") ||
        pinned.contains(name))
      {
        continue;
      }

      funcOp.setLinkageAttr(internal);
      funcOp.setPrivate();
    }
    else if (auto globalOp = dyn_cast<mlir::LLVM::GlobalOp>(op))
    {
      const bool exported = globalOp->hasAttr("go.exported");
      if (exported)
        globalOp->removeAttr("go.exported");

      if (!wholeProgram || exported)
        continue;
      if (!globalOp.getValueOrNull() && !globalOp.getInitializerBlock())
        continue;
      if (globalOp.getLinkage() != mlir::LLVM::Linkage::External)
        continue;

      const StringRef name = globalOp.getSymName();
      if (
        name.starts_with("__") || name.starts_with("sigo_") || name.starts_with("runtime.") ||
        pinned.contains(name))
      {
        continue;
      }
      if (auto sec = globalOp.getSection())
      {
        if (*sec != ".noptrdata" && *sec != ".noptrbss")
          continue;
      }

      globalOp.setLinkageAttr(internal);
      SymbolTable::setSymbolVisibility(globalOp, SymbolTable::Visibility::Private);
    }
  }
}
} // namespace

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
    target.addLegalOp<BoundsCheckOp>();
    target.addLegalOp<func::CallIndirectOp>();
    target.addLegalOp<CallIndirectOp>();
    target.addLegalOp<CCallOp>();
    target.addLegalOp<CBitfieldLoadOp>();
    target.addLegalOp<CBitfieldStoreOp>();
    target.addLegalOp<CByteGEPOp>();
    target.addLegalOp<CGlobalOp>();
    target.addLegalOp<CTrampolineOp>();
    target.addLegalOp<CCStringOp>();
    target.addLegalOp<CVaStartOp>();
    target.addLegalOp<CVaEndOp>();
    target.addLegalOp<CVaCopyOp>();
    target.addLegalOp<CVaArgOp>();
    target.addLegalOp<ChangeInterfaceOp>();
    target.addLegalOp<ChanOfStateOp>();
    target.addLegalOp<ChanRangeOp>();
    target.addLegalOp<ChanRecvOp>();
    target.addLegalOp<ChanSelectOp>();
    target.addLegalOp<ChanSendOp>();
    target.addLegalOp<func::ConstantOp>();
    target.addLegalOp<CmpArrayOp>();
    target.addLegalOp<CmpInterfaceOp>();
    target.addLegalOp<CmpNilOp>();
    target.addLegalOp<CmpStringOp>();
    target.addLegalOp<DeferOp>();
    target.addLegalOp<DivCheckOp>();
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
    target.addLegalOp<InterfaceDataOp>();
    target.addLegalOp<InterfaceTypeOp>();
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
    target.addDynamicallyLegalOp<DebugValueOp>(
      [&](DebugValueOp op) { return typeConverter.isLegal(op.getValue().getType()); });
    target.addLegalOp<PanicOp>();
    target.addLegalOp<PointerToFunctionOp>();
    target.addLegalOp<PtrToIntOp>();
    target.addLegalOp<RecoverOp>();
    target.addLegalOp<RecvOp>();
    target.addLegalOp<RemSIOp>();
    target.addLegalOp<RemUIOp>();
    target.addLegalOp<RunDefersOp>();
    target.addLegalOp<ShiftCheckOp>();
    target.addLegalOp<ShlOp>();
    target.addLegalOp<ShrSIOp>();
    target.addLegalOp<ShrUIOp>();
    target.addLegalOp<SliceAddrOp>();
    target.addLegalOp<SliceOp>();
    target.addLegalOp<SliceOfArrayOp>();
    target.addLegalOp<SliceToArrayCheckOp>();
    target.addLegalOp<SliceToArrayOp>();
    target.addLegalOp<SliceToStringOp>();
    target.addLegalOp<StringAddrOp>();
    target.addLegalOp<StringRangeOp>();
    target.addLegalOp<StringToSliceOp>();
    target.addLegalOp<StoreOp>();
    target.addLegalOp<TypeAssertOp>();
    target.addLegalOp<TypeDescriptorAddrOp>();
    target.addLegalOp<ZeroOp>();

    ConversionConfig config;
    config.allowPatternRollback = false;
    populateGoToCoreConversionPatterns(module.getContext(), typeConverter, patterns);
    if (failed(applyFullConversion(module, target, std::move(patterns), config)))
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

// Aggregates at least this large are copied with llvm.memmove, stored element
// by element and passed to and returned from functions through memory.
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
    if (const auto callee = call.getCallee();
        callee && (*callee == "runtime.alloc" || *callee == "runtime.allocNoscan"))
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

// Reports whether type is an aggregate large enough for the memory-based
// rewrites (copies, stores and the indirect ABI).
static bool isLargeAggregate(Type type, const DataLayout& dataLayout)
{
  return isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(type) &&
    dataLayout.getTypeSize(type).getFixedValue() >= kMinAggregateCopyBytes;
}

static void storeAggregate(OpBuilder& builder,
                           Location loc,
                           Value value,
                           Value dst,
                           const DataLayout& dataLayout);

// Splits a store of a large aggregate built in registers (an insertvalue
// chain, as composite literals produce, or a zero value) into a store per
// element, a memset for zero, so no first-class aggregate of that size is
// stored.
static void splitLargeAggregateStores(ModuleOp module, const DataLayout& dataLayout)
{
  SmallVector<mlir::LLVM::StoreOp> stores;
  module.walk([&](mlir::LLVM::StoreOp store) { stores.push_back(store); });
  for (auto store : stores)
  {
    const Value value = store.getValue();
    if (!isLargeAggregate(value.getType(), dataLayout) || store.getVolatile_() ||
        store.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
    {
      continue;
    }
    if (!value.getDefiningOp<mlir::LLVM::InsertValueOp>() &&
        !value.getDefiningOp<mlir::LLVM::ZeroOp>())
    {
      continue;
    }
    OpBuilder builder(store);
    storeAggregate(builder, store.getLoc(), value, store.getAddr(), dataLayout);
    store.erase();
  }
}

static Value createElementAddress(OpBuilder& builder,
                                  Location loc,
                                  Type aggregateType,
                                  Value ptr,
                                  ArrayRef<int64_t> position);

// Stores value, an aggregate, to dst one scalar element at a time.
static void storeElements(OpBuilder& builder, Location loc, Value value, Value dst)
{
  const Type type = value.getType();
  SmallVector<Type> elements;
  if (auto structType = dyn_cast<mlir::LLVM::LLVMStructType>(type))
  {
    llvm::append_range(elements, structType.getBody());
  }
  else if (auto arrayType = dyn_cast<mlir::LLVM::LLVMArrayType>(type))
  {
    elements.assign(arrayType.getNumElements(), arrayType.getElementType());
  }
  for (const auto& [i, elementType] : llvm::enumerate(elements))
  {
    const int64_t position[] = { static_cast<int64_t>(i) };
    const Value element = mlir::LLVM::ExtractValueOp::create(builder, loc, value, position);
    const Value address = createElementAddress(builder, loc, type, dst, position);
    if (isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(elementType))
    {
      storeElements(builder, loc, element, address);
    }
    else
    {
      mlir::LLVM::StoreOp::create(builder, loc, element, address);
    }
  }
}

// The scalar elements of an aggregate type, in order.
static void scalarElements(Type type, SmallVectorImpl<Type>& out)
{
  if (auto structType = dyn_cast<mlir::LLVM::LLVMStructType>(type))
  {
    for (Type element : structType.getBody())
    {
      scalarElements(element, out);
    }
  }
  else if (auto arrayType = dyn_cast<mlir::LLVM::LLVMArrayType>(type))
  {
    for (unsigned i = 0; i < arrayType.getNumElements(); i++)
    {
      scalarElements(arrayType.getElementType(), out);
    }
  }
  else
  {
    out.push_back(type);
  }
}

// Spills parameters element by element where LLVM would get them wrong. A
// parameter stored whole into a stack slot is an argument copy, which
// instruction selection elides when the argument came on the stack: the slot
// becomes the incoming argument's. An aggregate argument arrives split, each
// scalar element in a stack slot of its own of at least a pointer's size,
// and LLVM checks only the first element's slot against the copy's. An
// aggregate of several elements that fits in that one slot passes the check
// ([4 x i8] on 32-bit ARM: four 4-byte slots, a 4-byte copy), and the
// elided copy holds the first element and the slots' padding: the parameter
// reads wrong at -O0, where nothing else promotes the slot. Clang never
// passes aggregates as such, so it never meets this.
static void splitAggregateArgumentStores(ModuleOp module, const DataLayout& dataLayout)
{
  const uint64_t pointerSize =
    dataLayout.getTypeSize(mlir::LLVM::LLVMPointerType::get(module.getContext())).getFixedValue();
  const auto misElided = [&](Type type)
  {
    if (!isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(type))
    {
      return false;
    }
    SmallVector<Type> scalars;
    scalarElements(type, scalars);
    if (scalars.size() < 2)
    {
      return false;
    }
    const uint64_t firstSlot =
      std::max<uint64_t>(dataLayout.getTypeSize(scalars.front()).getFixedValue(), pointerSize);
    return dataLayout.getTypeSize(type).getFixedValue() <= firstSlot;
  };
  module.walk(
    [&](mlir::LLVM::LLVMFuncOp func)
    {
      if (func.getBody().empty())
      {
        return;
      }
      for (BlockArgument arg : func.getBody().front().getArguments())
      {
        if (!misElided(arg.getType()))
        {
          continue;
        }
        SmallVector<mlir::LLVM::StoreOp> stores;
        for (Operation* user : arg.getUsers())
        {
          auto store = dyn_cast<mlir::LLVM::StoreOp>(user);
          if (store && store.getValue() == arg && !store.getVolatile_() &&
              store.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic)
          {
            stores.push_back(store);
          }
        }
        for (auto store : stores)
        {
          OpBuilder builder(store);
          storeElements(builder, store.getLoc(), arg, store.getAddr());
          store.erase();
        }
      }
    });
}

// Erases aggregate-valued operations the rewrites left without uses, so they
// do not count as uses of the loads the copy lowering pairs with stores.
static void eraseDeadAggregateValues(ModuleOp module)
{
  bool erased = true;
  while (erased)
  {
    erased = false;
    SmallVector<Operation*> dead;
    module.walk(
      [&](Operation* op)
      {
        if (op->getNumResults() != 1 || !op->use_empty() ||
            !isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(
              op->getResult(0).getType()))
        {
          return;
        }
        if (auto load = dyn_cast<mlir::LLVM::LoadOp>(op))
        {
          if (load.getVolatile_() || load.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
          {
            return;
          }
          dead.push_back(op);
          return;
        }
        if (isa<mlir::LLVM::InsertValueOp,
                mlir::LLVM::ExtractValueOp,
                mlir::LLVM::ZeroOp,
                mlir::LLVM::UndefOp,
                mlir::LLVM::PoisonOp>(op))
        {
          dead.push_back(op);
        }
      });
    for (Operation* op : dead)
    {
      op->erase();
      erased = true;
    }
  }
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

// Erases the unrealized conversion casts whose results nothing uses, and
// then the ones that only fed those.
static void eraseDeadUnrealizedCasts(ModuleOp module)
{
  SmallVector<UnrealizedConversionCastOp> casts;
  module.walk([&](UnrealizedConversionCastOp cast) { casts.push_back(cast); });
  bool erased = true;
  while (erased)
  {
    erased = false;
    for (auto& cast : casts)
    {
      if (cast && cast->use_empty())
      {
        cast.erase();
        cast = nullptr;
        erased = true;
      }
    }
  }
}

// How a function type passes its large aggregates: sret is set when the
// result is returned through a hidden first pointer parameter, and byRef[i]
// when parameter i is passed as a pointer to a copy the caller made.
struct IndirectAggregateABI
{
  bool sret = false;
  SmallVector<bool> byRef;
  mlir::LLVM::LLVMFunctionType type;
};

static std::optional<IndirectAggregateABI> getIndirectAggregateABI(
  mlir::LLVM::LLVMFunctionType type, const DataLayout& dataLayout)
{
  if (type.isVarArg())
  {
    return std::nullopt;
  }

  IndirectAggregateABI abi;
  abi.sret = isLargeAggregate(type.getReturnType(), dataLayout);
  bool any = abi.sret;
  for (Type param : type.getParams())
  {
    abi.byRef.push_back(isLargeAggregate(param, dataLayout));
    any = any || abi.byRef.back();
  }
  if (!any)
  {
    return std::nullopt;
  }

  auto* context = type.getContext();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(context);
  SmallVector<Type> params;
  if (abi.sret)
  {
    params.push_back(ptrType);
  }
  for (auto [param, byRef] : llvm::zip(type.getParams(), abi.byRef))
  {
    params.push_back(byRef ? Type(ptrType) : param);
  }
  const Type result =
    abi.sret ? Type(mlir::LLVM::LLVMVoidType::get(context)) : type.getReturnType();
  abi.type = mlir::LLVM::LLVMFunctionType::get(result, params);
  return abi;
}

// Creates a stack slot for a value of type at the start of func's entry block.
static Value createEntryAlloca(mlir::LLVM::LLVMFuncOp func, Type type, const DataLayout& dataLayout)
{
  auto* context = func.getContext();
  Block& entry = func.getBody().front();
  OpBuilder builder(&entry, entry.begin());
  const auto i64Type = mlir::IntegerType::get(context, 64);
  const Value one = mlir::LLVM::ConstantOp::create(
    builder, func.getLoc(), i64Type, builder.getIntegerAttr(i64Type, 1));
  return mlir::LLVM::AllocaOp::create(builder,
                                      func.getLoc(),
                                      mlir::LLVM::LLVMPointerType::get(context),
                                      type,
                                      one,
                                      dataLayout.getTypeABIAlignment(type));
}

// Returns the address of the element of the aggregate at ptr that position
// (as in llvm.extractvalue/insertvalue) names.
static Value createElementAddress(OpBuilder& builder,
                                  Location loc,
                                  Type aggregateType,
                                  Value ptr,
                                  ArrayRef<int64_t> position)
{
  SmallVector<mlir::LLVM::GEPArg> indices{ 0 };
  for (int64_t index : position)
  {
    indices.push_back(static_cast<int32_t>(index));
  }
  return mlir::LLVM::GEPOp::create(builder,
                                   loc,
                                   mlir::LLVM::LLVMPointerType::get(builder.getContext()),
                                   aggregateType,
                                   ptr,
                                   indices);
}

// Writes the aggregate value to dst without building a first-class aggregate
// store where it can be avoided: a chain of insertvalue becomes one store per
// inserted element, a zero value a memset, and an undefined one nothing. A
// value loaded from memory is stored as is; lowerLargeAggregateCopies turns
// that load and store into a memmove.
static void storeAggregate(OpBuilder& builder,
                           Location loc,
                           Value value,
                           Value dst,
                           const DataLayout& dataLayout)
{
  const Type type = value.getType();

  // Peel the insertvalue chain, outermost first.
  SmallVector<mlir::LLVM::InsertValueOp> inserts;
  while (auto insert = value.getDefiningOp<mlir::LLVM::InsertValueOp>())
  {
    inserts.push_back(insert);
    value = insert.getContainer();
  }

  if (value.getDefiningOp<mlir::LLVM::ZeroOp>())
  {
    auto* context = builder.getContext();
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(context);
    const auto lenType =
      mlir::IntegerType::get(context, dataLayout.getTypeSizeInBits(ptrType).getFixedValue());
    const auto i8Type = mlir::IntegerType::get(context, 8);
    const Value zero =
      mlir::LLVM::ConstantOp::create(builder, loc, i8Type, builder.getIntegerAttr(i8Type, 0));
    const Value len = mlir::LLVM::ConstantOp::create(
      builder,
      loc,
      lenType,
      builder.getIntegerAttr(lenType, dataLayout.getTypeSize(type).getFixedValue()));
    mlir::LLVM::MemsetOp::create(builder, loc, dst, zero, len, /*isVolatile=*/false);
  }
  else if (!value.getDefiningOp<mlir::LLVM::UndefOp>() &&
           !value.getDefiningOp<mlir::LLVM::PoisonOp>())
  {
    mlir::LLVM::StoreOp::create(builder, loc, value, dst);
  }

  // Later inserts overwrite earlier ones, so apply them innermost first.
  for (auto insert : llvm::reverse(inserts))
  {
    const Value element = insert.getValue();
    const Value address = createElementAddress(builder, loc, type, dst, insert.getPosition());
    if (isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(element.getType()))
    {
      storeAggregate(builder, loc, element, address, dataLayout);
    }
    else
    {
      mlir::LLVM::StoreOp::create(builder, loc, element, address);
    }
  }
}

// Replaces every use of value, an aggregate of type held in memory at ptr
// from here on, with loads from ptr. Each use reads the memory right where it
// needs the value, so a store or call argument it feeds sits next to its
// load (which lowerLargeAggregateCopies turns into a memmove), and an
// extractvalue loads just the element. ptr's contents only change when the
// operation that defined value runs again, which also redefines value, so a
// later load sees what value holds at that point.
static void replaceWithLoads(Value value, Type type, Value ptr)
{
  SmallVector<OpOperand*> uses;
  for (OpOperand& use : value.getUses())
  {
    uses.push_back(&use);
  }

  for (OpOperand* use : uses)
  {
    Operation* user = use->getOwner();
    OpBuilder builder(user);
    if (auto extract = dyn_cast<mlir::LLVM::ExtractValueOp>(user))
    {
      const Value address =
        createElementAddress(builder, extract.getLoc(), type, ptr, extract.getPosition());
      const Value element =
        mlir::LLVM::LoadOp::create(builder, extract.getLoc(), extract.getType(), address);
      extract.getResult().replaceAllUsesWith(element);
      extract.erase();
      continue;
    }
    use->set(mlir::LLVM::LoadOp::create(builder, user->getLoc(), type, ptr));
  }
}

// Rebuilds call for its callee's indirect-aggregate ABI: a large result comes
// back through a stack slot passed as a hidden first argument, and a large
// argument goes as a pointer to a copy on the caller's stack.
static void rewriteCall(mlir::LLVM::CallOp call,
                        const IndirectAggregateABI& abi,
                        const DataLayout& dataLayout)
{
  auto func = call->getParentOfType<mlir::LLVM::LLVMFuncOp>();
  const auto oldType = call.getCalleeFunctionType();
  const Location loc = call.getLoc();
  OpBuilder builder(call);

  SmallVector<Value> operands;
  const bool direct = call.getCallee().has_value();
  if (!direct)
  {
    // An indirect call's first operand is the callee.
    operands.push_back(call.getCalleeOperands().front());
  }

  Value resultSlot;
  if (abi.sret)
  {
    resultSlot = createEntryAlloca(func, oldType.getReturnType(), dataLayout);
    operands.push_back(resultSlot);
  }
  for (auto [arg, byRef] : llvm::zip(call.getArgOperands(), abi.byRef))
  {
    if (!byRef)
    {
      operands.push_back(arg);
      continue;
    }
    const Value copy = createEntryAlloca(func, arg.getType(), dataLayout);
    storeAggregate(builder, loc, arg, copy, dataLayout);
    operands.push_back(copy);
  }

  mlir::LLVM::CallOp newCall =
    direct ? mlir::LLVM::CallOp::create(builder, loc, abi.type, call.getCalleeAttr(), operands)
           : mlir::LLVM::CallOp::create(builder, loc, abi.type, operands);

  // Keep the call's properties that do not depend on its signature.
  newCall.setCConv(call.getCConv());
  newCall.setNoreturn(call.getNoreturn());
  newCall.setNoUnwind(call.getNoUnwind());
  newCall.setWillReturn(call.getWillReturn());
  newCall.setNoInline(call.getNoInline());
  newCall.setAlwaysInline(call.getAlwaysInline());
  newCall.setInlineHint(call.getInlineHint());
  newCall.setCold(call.getCold());
  newCall.setHot(call.getHot());
  newCall.setConvergent(call.getConvergent());
  for (NamedAttribute attr : call->getDiscardableAttrs())
  {
    newCall->setAttr(attr.getName(), attr.getValue());
  }

  if (abi.sret)
  {
    replaceWithLoads(call.getResult(), oldType.getReturnType(), resultSlot);
  }
  else if (call.getResult())
  {
    call.getResult().replaceAllUsesWith(newCall.getResult());
  }
  call.erase();
}

// Rewrites func's signature and body for its indirect-aggregate ABI: returns
// store through the hidden result pointer, and a large parameter, now a
// pointer to the caller's copy, is read through that pointer.
static void rewriteFunction(mlir::LLVM::LLVMFuncOp func,
                            const IndirectAggregateABI& abi,
                            const DataLayout& dataLayout)
{
  auto* context = func.getContext();
  const auto ptrType = mlir::LLVM::LLVMPointerType::get(context);
  const auto oldType = func.getFunctionType();
  Block& entry = func.getBody().front();
  const unsigned paramOffset = abi.sret ? 1 : 0;

  Value resultPtr;
  if (abi.sret)
  {
    resultPtr = entry.insertArgument(0u, ptrType, func.getLoc());
  }

  for (auto [i, byRef] : llvm::enumerate(abi.byRef))
  {
    if (!byRef)
    {
      continue;
    }
    BlockArgument arg = entry.getArgument(i + paramOffset);
    const Type type = arg.getType();
    // The argument becomes the pointer to the caller's copy; its uses still
    // want the aggregate, so they read it through the pointer.
    arg.setType(ptrType);
    replaceWithLoads(arg, type, arg);
  }

  if (abi.sret)
  {
    SmallVector<mlir::LLVM::ReturnOp> returns;
    func.walk([&](mlir::LLVM::ReturnOp ret) { returns.push_back(ret); });
    for (auto ret : returns)
    {
      OpBuilder builder(ret);
      storeAggregate(builder, ret.getLoc(), ret.getArg(), resultPtr, dataLayout);
      mlir::LLVM::ReturnOp::create(builder, ret.getLoc(), ValueRange{});
      ret.erase();
    }
  }

  func.setFunctionType(abi.type);

  // Shift the parameter attributes past the result pointer and mark it.
  SmallVector<Attribute> argAttrs;
  if (abi.sret)
  {
    NamedAttrList attrs;
    attrs.set(mlir::LLVM::LLVMDialect::getStructRetAttrName(),
              TypeAttr::get(oldType.getReturnType()));
    attrs.set(mlir::LLVM::LLVMDialect::getNoAliasAttrName(), UnitAttr::get(context));
    argAttrs.push_back(attrs.getDictionary(context));
  }
  const ArrayAttr oldArgAttrs = func.getArgAttrsAttr();
  for (unsigned i = 0; i < oldType.getNumParams(); ++i)
  {
    if (abi.byRef[i] || !oldArgAttrs)
    {
      argAttrs.push_back(DictionaryAttr::get(context));
    }
    else
    {
      argAttrs.push_back(oldArgAttrs[i]);
    }
  }
  func.setArgAttrsAttr(ArrayAttr::get(context, argAttrs));
  if (abi.sret)
  {
    func.removeResAttrsAttr();
  }
}

// Passes large aggregate arguments and results through memory. LLVM's
// instruction selector splits a first-class aggregate argument, result, load
// or store into one value per scalar element; for an aggregate of tens of
// thousands of elements that overflows the compiler's stack. Clang never
// emits such values (it uses sret and byval); this gives Go functions the
// same shape. Functions defined in the module and every indirect call take
// the new ABI; external declarations (C and assembly) keep theirs, and so do
// direct calls to them.
static void lowerIndirectAggregates(ModuleOp module, const DataLayout& dataLayout)
{
  SmallVector<mlir::LLVM::CallOp> calls;
  module.walk([&](mlir::LLVM::CallOp call) { calls.push_back(call); });
  for (auto call : calls)
  {
    if (const auto callee = call.getCallee())
    {
      auto func = dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(module.lookupSymbol(*callee));
      if (!func || func.isExternal())
      {
        continue;
      }
    }
    if (const auto abi = getIndirectAggregateABI(call.getCalleeFunctionType(), dataLayout))
    {
      rewriteCall(call, *abi, dataLayout);
    }
  }

  for (auto func : module.getOps<mlir::LLVM::LLVMFuncOp>())
  {
    if (func.isExternal())
    {
      continue;
    }
    if (const auto abi = getIndirectAggregateABI(func.getFunctionType(), dataLayout))
    {
      rewriteFunction(func, *abi, dataLayout);
    }
  }
}

/// constantOffsetFrom returns the byte offset of addr from base when addr is
/// base, or a chain of GEPs from it with only constant indices.
static std::optional<uint64_t> constantOffsetFrom(
  Value addr, Value base, const DataLayout& dataLayout)
{
  uint64_t offset = 0;
  for (unsigned depth = 0; depth < 16; ++depth)
  {
    if (addr == base)
      return offset;
    auto gep = addr.getDefiningOp<GetElementPointerOp>();
    if (!gep || !gep.getDynamicIndices().empty())
      return std::nullopt;

    const ArrayRef<int32_t> indices = gep.getConstIndices();
    if (indices.empty() || indices[0] != 0)
      return std::nullopt;
    Type type = gep.getBaseType();
    for (const int32_t index : indices.drop_front())
    {
      if (index < 0)
        return std::nullopt;
      type = go::baseType(type);
      if (auto structType = go::dyn_cast<GoStructType>(type))
      {
        offset += structType.getFieldOffset(dataLayout, index);
        type = structType.getFieldType(index);
      }
      else if (auto arrayType = go::dyn_cast<ArrayType>(type))
      {
        offset += dataLayout.getTypeSize(arrayType.getElementType()).getFixedValue() * index;
        type = arrayType.getElementType();
      }
      else
        return std::nullopt;
    }
    addr = gep.getValue();
  }
  return std::nullopt;
}

/// isZeroSized reports whether a value of type takes no memory: no access to
/// one happens, so none can fault.
static bool isZeroSized(Type type)
{
  type = go::baseType(type);
  if (auto structType = go::dyn_cast<GoStructType>(type))
  {
    for (size_t i = 0; i < structType.getNumFields(); ++i)
      if (!isZeroSized(structType.getFieldType(i)))
        return false;
    return true;
  }
  if (auto arrayType = go::dyn_cast<ArrayType>(type))
    return arrayType.getLength() == 0 || isZeroSized(arrayType.getElementType());
  return false;
}

/// reachesEffect reports whether one of op's results reaches an operation
/// with an effect (a store, call, terminator, ...), following uses through
/// operations without one. Otherwise dead code elimination would delete op.
static bool reachesEffect(Operation* op);

/// keepNilGuardedLoads makes a load a dropped nil check relies on volatile
/// when its value reaches nothing with an effect (`_ = *p`, `_ = [0]byte(*p)`,
/// whose conversion lowers to nothing): it would be deleted, and the fault
/// with it. Making every such load volatile would cost more than the checks.
static void keepNilGuardedLoads(ModuleOp module)
{
  module.walk(
    [](mlir::LLVM::LoadOp load)
    {
      if (!load->removeAttr(kNilGuardedLoadAttr))
        return;
      if (!reachesEffect(load))
        load.setVolatile_(true);
    });
}

static bool reachesEffect(Operation* op)
{
  SmallVector<Operation*> worklist{ op };
  llvm::SmallPtrSet<Operation*, 16> seen{ op };
  while (!worklist.empty())
  {
    Operation* current = worklist.pop_back_val();
    for (Operation* user : current->getUsers())
    {
      if (!seen.insert(user).second)
        continue;
      if (user->hasTrait<OpTrait::IsTerminator>() || user->getNumRegions() > 0 ||
          !isMemoryEffectFree(user))
        return true;
      worklist.push_back(user);
    }
  }
  return false;
}

/// assignNilCheckOffsets, in a nilguard build (kNilGuardAttr), hands a nil
/// check to the hardware when the access right after it lies wholly in the
/// guard region at address 0: the next operation with any effect in the
/// block is a load or store through the pointer at a constant offset, whose
/// last byte is below the guard size. With a nil pointer that access faults
/// before anything else happens. The check gets the offset of that last
/// byte, which lets runtime.nilcheck skip it, and a load is marked for
/// keepNilGuardedLoads. Checks with
/// no such access (one before &p.f, a call, a store a write barrier
/// replaced, a large copy) keep no offset and are always checked.
static void assignNilCheckOffsets(ModuleOp module, const DataLayout& dataLayout)
{
  const auto guardAttr = module->getAttrOfType<IntegerAttr>(kNilGuardAttr);
  if (!guardAttr)
    return;
  const uint64_t guardSize = guardAttr.getInt();

  module.walk(
    [&](NilPointerCheckOp check)
    {
      const Value ptr = check.getAddr();
      if (check.getOffset() || !go::isa<PointerType>(ptr.getType()))
        return;
      for (Operation* op = check->getNextNode(); op; op = op->getNextNode())
      {
        Value addr;
        Type accessType;
        if (auto load = dyn_cast<LoadOp>(op))
        {
          addr = load.getOperand();
          accessType = load.getType();
        }
        else if (auto store = dyn_cast<StoreOp>(op))
        {
          addr = store.getAddr();
          accessType = store.getValue().getType();
        }
        else if (op->getNumRegions() == 0 && isMemoryEffectFree(op))
          continue;
        else
          return;

        if (isZeroSized(accessType))
          return;
        const auto offset = constantOffsetFrom(addr, ptr, dataLayout);
        const uint64_t size = dataLayout.getTypeSize(accessType).getFixedValue();
        if (!offset || size == 0 || *offset + size > guardSize)
          return;

        check.setOffsetAttr(IntegerAttr::get(
          mlir::IntegerType::get(module.getContext(), 64), *offset + size - 1));
        // keepNilGuardedLoads decides, once lowered, whether this load
        // must be volatile to survive.
        if (isa<LoadOp>(op))
          op->setAttr(kNilGuardedLoadAttr, UnitAttr::get(module.getContext()));
        return;
      }
    });
}

/// inferNoReturn marks the functions that never return, such as
/// runtime.panicmem, whose every path panics: none has an llvm.return. Each
/// call to one is marked noreturn too, and ends its block with unreachable,
/// so the code after it goes even at -O0, where nothing else would remove it.
/// A function whose every path ends in such a call never returns either, so
/// it repeats until nothing changes.
static void inferNoReturn(ModuleOp module)
{
  llvm::DenseSet<mlir::StringAttr> noReturn;
  auto returns = [](mlir::LLVM::LLVMFuncOp funcOp)
  {
    return funcOp
      .walk([](mlir::LLVM::ReturnOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
  };

  for (bool changed = true; changed;)
  {
    changed = false;
    module.walk(
      [&](mlir::LLVM::LLVMFuncOp funcOp)
      {
        if (funcOp.isExternal() || funcOp.getBody().empty() ||
            noReturn.contains(funcOp.getSymNameAttr()) || returns(funcOp))
          return;
        funcOp.setNoreturn(true);
        funcOp.setCold(true);
        noReturn.insert(funcOp.getSymNameAttr());
        changed = true;
      });
    if (!changed)
      break;

    SmallVector<mlir::LLVM::CallOp> calls;
    module.walk(
      [&](mlir::LLVM::CallOp callOp)
      {
        const auto callee = callOp.getCalleeAttr();
        if (callee && noReturn.contains(callee.getAttr()) &&
            !isa<mlir::LLVM::UnreachableOp>(callOp->getNextNode()))
          calls.push_back(callOp);
        else if (callee && noReturn.contains(callee.getAttr()))
        {
          callOp.setNoreturn(true);
          callOp.setCold(true);
        }
      });
    for (mlir::LLVM::CallOp callOp : calls)
    {
      callOp.setNoreturn(true);
      callOp.setCold(true);
      // What followed the call becomes a block without predecessors, which
      // the canonicalizer that runs next erases.
      Block* block = callOp->getBlock();
      block->splitBlock(callOp->getNextNode());
      OpBuilder builder(block, block->end());
      mlir::LLVM::UnreachableOp::create(builder, callOp.getLoc());
    }
  }
}

/// pruneUncalledMethods drops the function from each method record that
/// nothing can call through it, so the linker can remove the method's code.
///
/// A record holds a method of a type that is converted to an interface. It
/// stays, and so do its ID, signature and name: type assertions, Implements
/// and reflect's method lists read those. Only its function pointer is read
/// to call the method, by interface method calls (runtime.interfaceLookUp,
/// with a constant ID) and by reflect's Method values. So, as Go's linker
/// does, a method's code is kept if its ID is called through an interface
/// in code that can run, or if it is exported and reflect.Value.Method or
/// reflect.rtype.Method can run.
///
/// Functions other than methods and their wrappers and closures are taken to
/// run; methods run when code that runs references them or when their record
/// keeps them.
static void setConstantI16Global(ModuleOp module, StringRef symName, uint16_t value)
{
  auto global = dyn_cast_or_null<mlir::LLVM::GlobalOp>(module.lookupSymbol(symName));
  if (!global)
    return;
  const auto i16Type = mlir::IntegerType::get(module.getContext(), 16);
  if (global.getGlobalType() != i16Type)
    return;
  global.setConstant(true);
  global.removeValueAttr();
  global.getInitializerRegion().getBlocks().clear();
  OpBuilder initBuilder(module.getContext());
  auto* initBlock = initBuilder.createBlock(&global.getInitializerRegion());
  initBuilder.setInsertionPointToStart(initBlock);
  Value c = mlir::LLVM::ConstantOp::create(
    initBuilder, global.getLoc(), i16Type, initBuilder.getI16IntegerAttr(value));
  mlir::LLVM::ReturnOp::create(initBuilder, global.getLoc(), c);
}

static void pruneUncalledMethods(
  ModuleOp module,
  const LLVMTypeConverter& typeConverter,
  llvm::StringSet<>& outReached,
  bool& outUnderstood)
{
  struct Record
  {
    mlir::LLVM::AddressOfOp funcPtr;
    uint32_t id;
    StringRef name;
  };

  const bool closedWorld = module->hasAttr("go.whole_program") || isFreestanding(module);
  const auto goStrType = mlir::go::StringType::get(module.getContext());
  const auto errorID = typeConverter.lookupMethodID("Error", {}, { goStrType });
  const auto stringID = typeConverter.lookupMethodID("String", {}, { goStrType });
  outUnderstood = false;

  auto constantID = [](Value value) -> std::optional<uint32_t>
  {
    if (auto constant = value.getDefiningOp<mlir::LLVM::ConstantOp>())
      if (auto integer = dyn_cast<IntegerAttr>(constant.getValue()))
        return static_cast<uint32_t>(integer.getValue().getZExtValue());
    return std::nullopt;
  };

  // Find the method records inside contiguous [M x %_methodDispatch] dispatch
  // table globals and static .rodata @__itab.* globals. Any whose layout is not
  // the expected one leaves every method as it is.
  SmallVector<Record> records;
  llvm::StringSet<> recordSymbols;
  bool understood = true;
  for (auto global : module.getOps<mlir::LLVM::GlobalOp>())
  {
    if (auto itabNamesAttr = global->getAttrOfType<ArrayAttr>(kItabRecordAttrName))
    {
      auto itabIDsAttr = global->getAttrOfType<DenseI32ArrayAttr>(kItabMethodIDsAttrName);
      global->removeAttr(kItabRecordAttrName);
      global->removeAttr(kItabMethodIDsAttrName);
      recordSymbols.insert(global.getSymName());

      Block* init = global.getInitializerBlock();
      if (!init || !itabIDsAttr || static_cast<size_t>(itabIDsAttr.size()) != itabNamesAttr.size())
      {
        understood = false;
        continue;
      }

      // Locate the [N x ptr] fun array inserted at field 2 of the itab struct.
      Value funArrVal;
      for (auto insert : init->getOps<mlir::LLVM::InsertValueOp>())
      {
        if (insert.getType() == global.getGlobalType() && insert.getPosition().size() == 1 &&
            insert.getPosition()[0] == 2)
        {
          funArrVal = insert.getValue();
          break;
        }
      }
      if (!funArrVal)
      {
        understood = false;
        continue;
      }

      const size_t numSlots = itabNamesAttr.size();
      SmallVector<Value> slotValues(numSlots, Value());
      Value cur = funArrVal;
      while (auto ins = cur.getDefiningOp<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getPosition().size() == 1)
        {
          const int64_t idx = ins.getPosition()[0];
          if (idx >= 0 && static_cast<size_t>(idx) < numSlots && !slotValues[idx])
            slotValues[idx] = ins.getValue();
        }
        cur = ins.getContainer();
      }

      const auto ids = itabIDsAttr.asArrayRef();
      for (size_t idx = 0; idx < numSlots; ++idx)
      {
        if (!slotValues[idx])
          continue;
        auto nameAttr = dyn_cast<StringAttr>(itabNamesAttr[idx]);
        auto funcPtr = slotValues[idx].getDefiningOp<mlir::LLVM::AddressOfOp>();
        if (!nameAttr || !funcPtr || !funcPtr->hasOneUse())
        {
          understood = false;
          continue;
        }
        records.push_back(Record{ funcPtr, static_cast<uint32_t>(ids[idx]), nameAttr.getValue() });
      }
      continue;
    }

    auto namesAttr = global->getAttrOfType<ArrayAttr>(kMethodRecordAttrName);
    if (!namesAttr)
      continue;
    global->removeAttr(kMethodRecordAttrName);
    recordSymbols.insert(global.getSymName());

    Block* init = global.getInitializerBlock();
    if (!init)
    {
      understood = false;
      continue;
    }

    const size_t numMethods = namesAttr.size();
    SmallVector<Value> elemValues(numMethods, Value());
    for (auto insert : init->getOps<mlir::LLVM::InsertValueOp>())
    {
      if (insert.getType() != global.getGlobalType() || insert.getPosition().size() != 1)
        continue;
      const int64_t idx = insert.getPosition()[0];
      if (idx >= 0 && static_cast<size_t>(idx) < numMethods)
        elemValues[idx] = insert.getValue();
    }

    for (size_t idx = 0; idx < numMethods; ++idx)
    {
      auto nameAttr = dyn_cast<StringAttr>(namesAttr[idx]);
      if (!nameAttr || !elemValues[idx])
      {
        understood = false;
        continue;
      }

      std::optional<uint32_t> id;
      mlir::LLVM::AddressOfOp funcPtr;
      bool sawFuncPtrField = false;
      Value cur = elemValues[idx];
      while (auto ins = cur.getDefiningOp<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getPosition().size() == 1)
        {
          if (ins.getPosition()[0] == 0)
            id = constantID(ins.getValue());
          else if (ins.getPosition()[0] == 2)
          {
            sawFuncPtrField = true;
            funcPtr = ins.getValue().getDefiningOp<mlir::LLVM::AddressOfOp>();
          }
        }
        cur = ins.getContainer();
      }
      if (!id)
      {
        understood = false;
        continue;
      }
      // Pointer-receiver entries in direct-scalar dispatch tables leave funcPtr null.
      if (!sawFuncPtrField)
        continue;
      if (!funcPtr || !funcPtr->hasOneUse())
      {
        understood = false;
        continue;
      }
      records.push_back(Record{ funcPtr, *id, nameAttr.getValue() });
    }
  }
  // Always strip temporary itab-call method ID and panic-method mask markers
  // even if we bail out early, so no unknown attributes reach LLVM IR export.
  llvm::StringMap<SmallVector<uint32_t>> itabCallLookups;
  llvm::StringMap<uint32_t> panicMethodMasks;
  for (Operation& topOp : module.getBody()->getOperations())
  {
    auto symAttr = topOp.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    topOp.walk(
      [&](Operation* nested)
      {
        if (auto loadOp = dyn_cast<mlir::LLVM::LoadOp>(nested))
        {
          if (auto idAttr = loadOp->getAttrOfType<IntegerAttr>(kItabCallMethodIDAttrName))
          {
            loadOp->removeAttr(kItabCallMethodIDAttrName);
            if (symAttr)
            {
              itabCallLookups[symAttr.getValue()].push_back(
                static_cast<uint32_t>(idAttr.getValue().getZExtValue()));
            }
          }
        }
        else if (auto callOp = dyn_cast<mlir::LLVM::CallOp>(nested))
        {
          if (auto maskAttr = callOp->getAttrOfType<IntegerAttr>(kPanicMethodMaskAttrName))
          {
            callOp->removeAttr(kPanicMethodMaskAttrName);
            if (symAttr)
            {
              panicMethodMasks[symAttr.getValue()] |=
                static_cast<uint32_t>(maskAttr.getValue().getZExtValue());
            }
          }
          else if (auto callee = callOp.getCallee(); callee && *callee == "runtime._panic")
          {
            if (symAttr)
              panicMethodMasks[symAttr.getValue()] |= 3u;
          }
        }
      });
  }

  if (!understood)
  {
    setConstantI16Global(module, "runtime.panicErrorMethodID", errorID.value_or(0));
    setConstantI16Global(module, "runtime.panicStringMethodID", stringID.value_or(0));
    return;
  }

  // Methods, their interface thunks, promoted-method wrappers, and anything
  // named after one of them (closures, generic instances) are not roots.
  llvm::StringSet<> methodLike;
  for (Record& record : records)
    methodLike.insert(record.funcPtr.getGlobalName());
  for (auto func : module.getOps<mlir::LLVM::LLVMFuncOp>())
  {
    if (func->hasAttr("methodId") || func->hasAttr("promotedFrom") ||
        func.getSymName().starts_with("__iface_thunk.") ||
        func.getSymName().starts_with("__iface_val_thunk.") ||
        func.getSymName().starts_with("__iface_direct_thunk.") ||
        func.getSymName().starts_with("__iface_ptr_nilcheck."))
      methodLike.insert(func.getSymName());
  }
  for (auto func : module.getOps<mlir::LLVM::LLVMFuncOp>())
  {
    const StringRef symbol = func.getSymName();
    for (size_t pos = symbol.find('$'); pos != StringRef::npos; pos = symbol.find('$', pos + 1))
    {
      if (methodLike.contains(symbol.take_front(pos)))
      {
        methodLike.insert(symbol);
        break;
      }
    }
  }

  // What each top-level operation references, and the interface method IDs
  // each function calls. A lookup of an ID that is not a constant could
  // call any method, so it leaves them all.
  llvm::StringMap<SmallVector<StringRef>> references;
  llvm::StringMap<SmallVector<uint32_t>> lookups = std::move(itabCallLookups);
  llvm::StringSet<> reached;
  SmallVector<StringRef> worklist;
  auto reach = [&](StringRef symbol)
  {
    if (reached.insert(symbol).second)
      worklist.push_back(symbol);
  };
  SmallVector<StringRef> rootReferences;
  for (Operation& op : module.getBody()->getOperations())
  {
    auto symbolAttr = op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    const StringRef symbol = symbolAttr ? symbolAttr.getValue() : StringRef();
    if (symbolAttr && recordSymbols.contains(symbol))
      continue;

    // A symbol's operations reference what they take the address of or
    // call. Its attributes are left out: a function's Go type names every
    // method of each named type it mentions. Other top-level operations
    // (global constructors) are roots, and all they reference is reached.
    SmallVector<StringRef>& refs = symbolAttr ? references[symbol] : rootReferences;
    if (symbolAttr)
    {
      op.walk(
        [&](Operation* nested)
        {
          if (auto addressOf = dyn_cast<mlir::LLVM::AddressOfOp>(nested))
            refs.push_back(addressOf.getGlobalName());
          else if (auto call = dyn_cast<mlir::LLVM::CallOp>(nested); call && call.getCallee())
            refs.push_back(*call.getCallee());
          else if (auto invoke = dyn_cast<mlir::LLVM::InvokeOp>(nested); invoke && invoke.getCallee())
            refs.push_back(*invoke.getCallee());
        });
    }
    else if (const auto uses = SymbolTable::getSymbolUses(&op))
    {
      for (const SymbolTable::SymbolUse& use : *uses)
        refs.push_back(use.getSymbolRef().getRootReference().getValue());
    }

    bool dynamic = false;
    op.walk(
      [&](mlir::LLVM::CallOp call)
      {
        const auto callee = call.getCallee();
        if (
          (callee != "runtime.interfaceLookUp" && callee != "runtime.interfaceLookUpNonNil") ||
          call.getNumOperands() == 0)
          return;
        if (auto id = constantID(call.getOperands().back()); id && symbolAttr)
          lookups[symbol].push_back(*id);
        else
          dynamic = true;
      });
    if (dynamic)
    {
      setConstantI16Global(module, "runtime.panicErrorMethodID", errorID.value_or(0));
      setConstantI16Global(module, "runtime.panicStringMethodID", stringID.value_or(0));
      return;
    }

    if (symbolAttr && !methodLike.contains(symbol))
    {
      if (!closedWorld || SymbolTable::getSymbolVisibility(&op) != SymbolTable::Visibility::Private)
        reach(symbol);
    }
  }
  for (StringRef symbol : rootReferences)
    reach(symbol);

  // Reach everything that can run, keeping each record's method once its ID
  // is called or reflect can call it, until nothing more is reached.
  llvm::DenseSet<uint32_t> calledIDs;
  bool needPanicError = !closedWorld;
  bool needPanicString = !closedWorld;
  if (needPanicError && errorID)
    calledIDs.insert(*errorID);
  if (needPanicString && stringID)
    calledIDs.insert(*stringID);

  auto exported = [](StringRef name)
  { return !name.empty() && (llvm::isUpper(name[0]) || static_cast<unsigned char>(name[0]) >= 0x80); };
  for (;;)
  {
    while (!worklist.empty())
    {
      const StringRef symbol = worklist.pop_back_val();
      if (const uint32_t pmask = panicMethodMasks.lookup(symbol))
      {
        if ((pmask & 1u) && !needPanicError)
        {
          needPanicError = true;
          if (errorID)
            calledIDs.insert(*errorID);
        }
        if ((pmask & 2u) && !needPanicString)
        {
          needPanicString = true;
          if (stringID)
            calledIDs.insert(*stringID);
        }
      }
      for (uint32_t id : lookups.lookup(symbol))
        calledIDs.insert(id);
      for (StringRef ref : references.lookup(symbol))
        reach(ref);
    }
    const bool reflectCalls =
      reached.contains("reflect.Value.Method") || reached.contains("reflect.rtype.Method");
    for (Record& record : records)
    {
      if (calledIDs.contains(record.id) || (reflectCalls && exported(record.name)))
        reach(record.funcPtr.getGlobalName());
    }
    if (worklist.empty())
      break;
  }
  for (Record& record : records)
  {
    if (reached.contains(record.funcPtr.getGlobalName()))
      continue;
    OpBuilder builder(record.funcPtr);
    Value null =
      mlir::LLVM::ZeroOp::create(builder, record.funcPtr.getLoc(), record.funcPtr.getType());
    record.funcPtr.replaceAllUsesWith(null);
    record.funcPtr.erase();
  }

  setConstantI16Global(
    module, "runtime.panicErrorMethodID", (needPanicError && errorID) ? *errorID : 0);
  setConstantI16Global(
    module, "runtime.panicStringMethodID", (needPanicString && stringID) ? *stringID : 0);
  outReached = std::move(reached);
  outUnderstood = true;
}

static void eraseDeadInitializerOps(Block* block)
{
  if (!block)
    return;
  bool changed = true;
  while (changed)
  {
    changed = false;
    for (auto it = block->rbegin(); it != block->rend();)
    {
      Operation* op = &*it++;
      if (
        isa<mlir::LLVM::InsertValueOp, mlir::LLVM::AddressOfOp, mlir::LLVM::ConstantOp, mlir::LLVM::ZeroOp>(
          op) &&
        op->use_empty())
      {
        op->erase();
        changed = true;
      }
    }
  }
}

static void zeroGlobalInitializer(mlir::LLVM::GlobalOp global)
{
  global.removeValueAttr();
  global.getInitializerRegion().getBlocks().clear();
  OpBuilder initBuilder(global.getContext());
  auto* initBlock = initBuilder.createBlock(&global.getInitializerRegion());
  initBuilder.setInsertionPointToStart(initBlock);
  Value zero = mlir::LLVM::ZeroOp::create(initBuilder, global.getLoc(), global.getGlobalType());
  mlir::LLVM::ReturnOp::create(initBuilder, global.getLoc(), zero);
}

static void bypassInsertAtPosition(Block* block, mlir::Type containerType, int64_t pos)
{
  if (!block)
    return;
  SmallVector<mlir::LLVM::InsertValueOp> toErase;
  for (auto ins : block->getOps<mlir::LLVM::InsertValueOp>())
  {
    if (ins.getType() == containerType && ins.getPosition().size() == 1 && ins.getPosition()[0] == pos)
      toErase.push_back(ins);
  }
  for (auto ins : toErase)
  {
    ins.replaceAllUsesWith(ins.getContainer());
    ins.erase();
  }
}

static void bypassInsertInChain(Value val, int64_t pos)
{
  Value cur = val;
  while (auto ins = cur.getDefiningOp<mlir::LLVM::InsertValueOp>())
  {
    Value prev = ins.getContainer();
    if (ins.getPosition().size() == 1 && ins.getPosition()[0] == pos)
    {
      ins.replaceAllUsesWith(prev);
      ins.erase();
      return;
    }
    cur = prev;
  }
}

static bool hasReachedPkgSymbol(const llvm::StringSet<>& reached, StringRef target)
{
  if (reached.contains(target))
    return true;
  for (const auto& entry : reached)
  {
    const StringRef key = entry.getKey();
    if (key.size() > target.size() && key.ends_with(target) &&
        key[key.size() - target.size() - 1] == '/')
      return true;
  }
  return false;
}

static bool hasReachedPkgPrefix(const llvm::StringSet<>& reached, StringRef prefix)
{
  for (const auto& entry : reached)
  {
    const StringRef key = entry.getKey();
    if (key.starts_with(prefix))
      return true;
    const size_t pos = key.find(prefix);
    if (pos != StringRef::npos && pos > 0 && key[pos - 1] == '/')
      return true;
  }
  return false;
}

static void pruneColdTypeMetadata(
  ModuleOp module,
  const llvm::StringSet<>& reached,
  bool allowPrune)
{
  SmallVector<mlir::LLVM::GlobalOp> namedTypeGlobals;
  SmallVector<mlir::LLVM::GlobalOp> structTypeGlobals;
  SmallVector<std::pair<mlir::LLVM::GlobalOp, DenseBoolArrayAttr>> structFieldArrGlobals;
  SmallVector<mlir::LLVM::GlobalOp> ifaceDataGlobals;
  SmallVector<mlir::LLVM::GlobalOp> ifaceMethodArrGlobals;

  for (auto global : module.getOps<mlir::LLVM::GlobalOp>())
  {
    if (global->hasAttr(kNamedTypeDataAttrName))
    {
      global->removeAttr(kNamedTypeDataAttrName);
      namedTypeGlobals.push_back(global);
    }
    if (global->hasAttr(kStructTypeDataAttrName))
    {
      global->removeAttr(kStructTypeDataAttrName);
      structTypeGlobals.push_back(global);
    }
    if (auto blankAttr = global->getAttrOfType<DenseBoolArrayAttr>(kStructFieldsBlankAttrName))
    {
      global->removeAttr(kStructFieldsBlankAttrName);
      structFieldArrGlobals.emplace_back(global, blankAttr);
    }
    if (global->hasAttr(kInterfaceDataAttrName))
    {
      global->removeAttr(kInterfaceDataAttrName);
      ifaceDataGlobals.push_back(global);
    }
    if (global->hasAttr(kInterfaceMethodsRecordAttrName))
    {
      global->removeAttr(kInterfaceMethodsRecordAttrName);
      ifaceMethodArrGlobals.push_back(global);
    }
  }

  if (!allowPrune)
    return;

  // 1. Cold concrete method reflection metadata (_namedTypeData.metaData, field 2).
  if (!hasReachedPkgSymbol(reached, "internal/abi.Type.Methods"))
  {
    for (auto global : namedTypeGlobals)
    {
      Block* init = global.getInitializerBlock();
      bypassInsertAtPosition(init, global.getGlobalType(), 2);
      eraseDeadInitializerOps(init);
    }
  }

  // 2. Interface method tables (_interfaceData / _interfaceMethodData).
  const bool fullIface = hasReachedPkgSymbol(reached, "internal/abi.Type.InterfaceMethods");
  const bool nameIface = fullIface || reached.contains("runtime.interfaceIsAssignable");
  const bool idIface = nameIface || reached.contains("runtime.interfaceMethods") ||
    hasReachedPkgSymbol(reached, "internal/reflectlite.interfaceTypeData") ||
    hasReachedPkgSymbol(reached, "internal/abi.Type.FirstInterfaceMethodID");
  const bool lenOnlyIface =
    !idIface && hasReachedPkgSymbol(reached, "encoding/json.rtType.hasInterfaceMethods");

  if (!idIface && !lenOnlyIface)
  {
    for (auto global : ifaceDataGlobals)
      zeroGlobalInitializer(global);
  }
  else if (lenOnlyIface)
  {
    for (auto global : ifaceDataGlobals)
    {
      Block* init = global.getInitializerBlock();
      if (!init)
        continue;
      // Clear methodList.data (field 0 of _list inserted at field 0 of _interfaceData).
      for (auto ins : init->getOps<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getType() == global.getGlobalType() && ins.getPosition().size() == 1 &&
            ins.getPosition()[0] == 0)
        {
          bypassInsertInChain(ins.getValue(), 0);
          break;
        }
      }
      eraseDeadInitializerOps(init);
    }
  }
  else if (!fullIface)
  {
    for (auto global : ifaceMethodArrGlobals)
    {
      Block* init = global.getInitializerBlock();
      if (!init)
        continue;
      for (auto ins : init->getOps<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getType() != global.getGlobalType() || ins.getPosition().size() != 1)
          continue;
        Value elem = ins.getValue();
        bypassInsertInChain(elem, 1); // signature *_signatureTypeData
        if (!nameIface)
          bypassInsertInChain(ins.getValue(), 2); // name string
      }
      eraseDeadInitializerOps(init);
    }
  }

  // 3. Struct field tables (_structTypeData / _structFieldData).
  const bool hasJson = hasReachedPkgPrefix(reached, "encoding/json.");
  const bool fullStruct = hasJson || hasReachedPkgSymbol(reached, "internal/abi.Type.StructType") ||
    reached.contains("runtime.runtimeTypesEqual") ||
    hasReachedPkgSymbol(reached, "internal/reflectlite.typesEqual");
  const bool layoutStruct = !fullStruct &&
    (reached.contains("runtime.structTypeData") ||
     hasReachedPkgSymbol(reached, "internal/reflectlite._type.Comparable"));
  const bool countOnlyStruct =
    !fullStruct && !layoutStruct && hasReachedPkgSymbol(reached, "internal/abi.Type.HasStructFields");

  if (!fullStruct && !layoutStruct && !countOnlyStruct)
  {
    for (auto global : structTypeGlobals)
      zeroGlobalInitializer(global);
  }
  else if (countOnlyStruct)
  {
    for (auto global : structTypeGlobals)
    {
      Block* init = global.getInitializerBlock();
      if (!init)
        continue;
      bypassInsertAtPosition(init, global.getGlobalType(), 1); // pkgPath
      for (auto ins : init->getOps<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getType() == global.getGlobalType() && ins.getPosition().size() == 1 &&
            ins.getPosition()[0] == 0)
        {
          bypassInsertInChain(ins.getValue(), 0); // fieldList.data
          break;
        }
      }
      eraseDeadInitializerOps(init);
    }
  }
  else if (layoutStruct)
  {
    for (auto global : structTypeGlobals)
    {
      Block* init = global.getInitializerBlock();
      bypassInsertAtPosition(init, global.getGlobalType(), 1); // pkgPath
      eraseDeadInitializerOps(init);
    }
    for (auto& [global, blankAttr] : structFieldArrGlobals)
    {
      Block* init = global.getInitializerBlock();
      if (!init)
        continue;
      const auto blanks = blankAttr.asArrayRef();
      for (auto ins : init->getOps<mlir::LLVM::InsertValueOp>())
      {
        if (ins.getType() != global.getGlobalType() || ins.getPosition().size() != 1)
          continue;
        const int64_t idx = ins.getPosition()[0];
        if (idx >= 0 && static_cast<size_t>(idx) < blanks.size() && !blanks[idx])
          bypassInsertInChain(ins.getValue(), 2); // name string (keep "_" blank fields)
      }
      eraseDeadInitializerOps(init);
    }
  }
}

static llvm::StringSet<> computeLiveSymbols(ModuleOp module)
{
  llvm::StringMap<SmallVector<StringRef>> references;
  llvm::StringSet<> live;
  SmallVector<StringRef> worklist;
  auto mark = [&](StringRef sym)
  {
    if (live.insert(sym).second)
      worklist.push_back(sym);
  };
  SmallVector<StringRef> rootRefs;
  for (Operation& op : module.getBody()->getOperations())
  {
    auto symAttr = op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    if (symAttr)
    {
      SmallVector<StringRef>& refs = references[symAttr.getValue()];
      op.walk(
        [&](Operation* nested)
        {
          if (auto addressOf = dyn_cast<mlir::LLVM::AddressOfOp>(nested))
            refs.push_back(addressOf.getGlobalName());
          else if (auto call = dyn_cast<mlir::LLVM::CallOp>(nested); call && call.getCallee())
            refs.push_back(*call.getCallee());
          else if (auto invoke = dyn_cast<mlir::LLVM::InvokeOp>(nested); invoke && invoke.getCallee())
            refs.push_back(*invoke.getCallee());
        });
      if (SymbolTable::getSymbolVisibility(&op) != SymbolTable::Visibility::Private)
        mark(symAttr.getValue());
    }
    else if (const auto uses = SymbolTable::getSymbolUses(&op))
    {
      for (const SymbolTable::SymbolUse& use : *uses)
        rootRefs.push_back(use.getSymbolRef().getRootReference().getValue());
    }
  }
  for (StringRef sym : rootRefs)
    mark(sym);
  while (!worklist.empty())
  {
    StringRef sym = worklist.pop_back_val();
    for (StringRef ref : references.lookup(sym))
      mark(ref);
  }
  return live;
}

/// alignConstantGlobals gives each constant global without an explicit
/// alignment the ABI alignment of its type. LLVM otherwise aligns any global
/// over 16 bytes to 16, padding type data, string data and constant arrays
/// that need at most 8.
///
/// Writable globals keep LLVM's choice: code may rely on a buffer being word
/// aligned. Constant data that needs more, such as an embedded file handed to
/// a DMA engine, asks for it with //sigo:align.
static void alignConstantGlobals(ModuleOp module, const DataLayout& dataLayout)
{
  for (auto global : module.getOps<mlir::LLVM::GlobalOp>())
  {
    if (!global.getConstant() || global.getAlignment())
      continue;
    global.setAlignment(dataLayout.getTypeABIAlignment(global.getGlobalType()));
  }
}

/// shareStringData points each string constant whose bytes occur inside a
/// longer one into that one's data instead of storing them again. Go strings
/// need no terminating NUL, so any substring will do. Strings placed in a
/// section or given an alignment, large ones (embedded files) and ones
/// referenced other than by address are left alone.
static void shareStringData(ModuleOp module, const llvm::StringSet<>* liveSymbols)
{
  constexpr size_t kMaxSharedStringSize = 4096;

  // Find each candidate's address-of uses in one walk of the module.
  // Keep every AddressOfOp use so erasing a merged global never leaves a
  // dangling symbol reference inside an unreachable function before SymbolDCE,
  // while tracking live uses separately so dead long strings cannot be chosen
  // as substring containers for live short strings.
  llvm::StringMap<SmallVector<mlir::LLVM::AddressOfOp>> addressUses;
  llvm::StringSet<> hasLiveUse;
  llvm::StringSet<> otherUses;
  if (const auto uses = SymbolTable::getSymbolUses(&module.getBodyRegion()))
  {
    for (const SymbolTable::SymbolUse& use : *uses)
    {
      const StringRef symbol = use.getSymbolRef().getRootReference().getValue();
      if (!symbol.starts_with("cstr_"))
        continue;
      Operation* user = use.getUser();
      bool isLive = true;
      if (liveSymbols)
      {
        Operation* top = user;
        while (top && top->getParentOp() != module.getOperation())
          top = top->getParentOp();
        if (top)
        {
          if (auto topSym = top->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
            isLive = liveSymbols->contains(topSym.getValue());
        }
      }
      if (auto addressOf = dyn_cast<mlir::LLVM::AddressOfOp>(user);
          addressOf && use.getSymbolRef().getNestedReferences().empty())
      {
        addressUses[symbol].push_back(addressOf);
        if (isLive)
          hasLiveUse.insert(symbol);
      }
      else
      {
        otherUses.insert(symbol);
      }
    }
  }

  struct String
  {
    mlir::LLVM::GlobalOp global;
    StringRef data;
  };
  SmallVector<String> strings;
  for (auto global : module.getOps<mlir::LLVM::GlobalOp>())
  {
    const auto value = dyn_cast_or_null<StringAttr>(global.getValueOrNull());
    if (!global.getSymName().starts_with("cstr_") || !global.getConstant() || !value ||
        global.getSection() || global.getAlignment() || value.size() > kMaxSharedStringSize ||
        otherUses.contains(global.getSymName()) || !hasLiveUse.contains(global.getSymName()))
      continue;
    strings.push_back({ global, value.getValue() });
  }

  // Longest first: a string is looked for only in strings that are kept, and
  // whatever a removed string held, the string it went into holds too.
  llvm::stable_sort(
    strings, [](const String& a, const String& b) { return a.data.size() > b.data.size(); });
  SmallVector<const String*> kept;
  for (String& string : strings)
  {
    const String* container = nullptr;
    size_t offset = StringRef::npos;
    for (const String* candidate : kept)
    {
      offset = candidate->data.find(string.data);
      if (offset != StringRef::npos)
      {
        container = candidate;
        break;
      }
    }
    if (!container)
    {
      kept.push_back(&string);
      continue;
    }

    for (auto addressOf : addressUses.lookup(string.global.getSymName()))
    {
      OpBuilder builder(addressOf);
      Value address =
        mlir::LLVM::AddressOfOp::create(builder, addressOf.getLoc(), container->global);
      if (offset != 0)
      {
        address = mlir::LLVM::GEPOp::create(
          builder,
          addressOf.getLoc(),
          addressOf.getType(),
          builder.getI8Type(),
          address,
          ArrayRef<mlir::LLVM::GEPArg>{ static_cast<int32_t>(offset) });
      }
      addressOf.replaceAllUsesWith(address);
      addressOf.erase();
    }
    string.global.erase();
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

    assignNilCheckOffsets(module, dataLayout);

    LLVMTypeConverter typeConverter(module, options);

    // Pre-annotate each PanicOp with a 2-bit method mask (bit 0 = Error,
    // bit 1 = String) while its MakeInterfaceOp operand is still unlowered GoIR.
    {
      const auto i32Type = mlir::IntegerType::get(&getContext(), 32);
      module.walk(
        [&](PanicOp panicOp)
        {
          uint32_t mask = 3u;
          if (auto mk = panicOp.getValue().getDefiningOp<MakeInterfaceOp>())
          {
            Type dt = mk.getDynamicType();
            if (auto ptrT = ::mlir::dyn_cast<PointerType>(dt))
            {
              if (auto elem = ptrT.getElementType())
                dt = *elem;
            }
            if (auto nt = ::mlir::dyn_cast<NamedType>(dt))
            {
              if (mlir::go::isa<InterfaceType>(nt))
              {
                mask = 3u;
              }
              else
              {
                mask = 0u;
                for (Attribute attr : nt.getMethods())
                {
                  auto symAttr = ::mlir::dyn_cast<FlatSymbolRefAttr>(attr);
                  if (!symAttr)
                    continue;
                  StringRef rawSym = symAttr.getValue();
                  StringRef mname;
                  if (const auto* meta = typeConverter.lookupFuncMetadata(rawSym))
                  {
                    if (meta->promotedFrom)
                      mname = meta->promotedFrom.getValue();
                    else if (meta->methodId)
                      mname = meta->methodId.getValue();
                  }
                  if (mname.empty())
                  {
                    const size_t dotPos = rawSym.find_last_of('.');
                    mname = (dotPos != StringRef::npos) ? rawSym.substr(dotPos + 1) : rawSym;
                  }
                  if (mname == "Error")
                    mask |= 1u;
                  else if (mname == "String")
                    mask |= 2u;
                }
              }
            }
            else if (!mlir::go::isa<InterfaceType>(dt))
            {
              mask = 0u;
            }
          }
          panicOp->setAttr(kPanicMethodMaskAttrName, mlir::IntegerAttr::get(i32Type, mask));
        });
    }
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

    // Upgrade any Go functions marked with `"go.cvararg"` (trailing `cgo.VarArgs`)
    // to C-ABI variadic LLVM functions.
    for (auto fnOp : module.getOps<mlir::LLVM::LLVMFuncOp>())
    {
      if (fnOp->hasAttr("go.cvararg"))
      {
        const auto curTy = fnOp.getFunctionType();
        if (!curTy.isVarArg())
        {
          fnOp.setFunctionType(mlir::LLVM::LLVMFunctionType::get(
            curTy.getReturnType(), curTy.getParams(), /*isVarArg=*/true));
        }
        fnOp->removeAttr("go.cvararg");
      }
    }

    // Only the roots of a freestanding build stay public, so the closing
    // SymbolDCE and the linker drop everything else that is unreachable.
    // Functions are marked nounwind, so no unwind tables are emitted.
    if (const ArrayAttr roots = getFreestandingRoots(module))
      prepareFreestandingSymbols(module, roots);
    else
      internalizeWholeProgramSymbols(module);

    // Conversion leaves unrealized casts behind; the ones nothing uses would
    // count as extra uses of the values the aggregate rewrites inspect.
    eraseDeadUnrealizedCasts(module);
    keepNilGuardedLoads(module);
    lowerIndirectAggregates(module, dataLayout);
    splitLargeAggregateStores(module, dataLayout);
    splitAggregateArgumentStores(module, dataLayout);
    eraseDeadAggregateValues(module);
    lowerLargeAggregateCopies(module, dataLayout);
    inlineGCWriteBarriers(module);

    const bool closedWorld = module->hasAttr("go.whole_program") || isFreestanding(module);
    llvm::StringSet<> reached;
    bool understood = false;
    pruneUncalledMethods(module, typeConverter, reached, understood);

    // Populate @runtime.staticItabTable in .rodata with pointers to live
    // compiler-emitted static @__itab.* globals only when runtime.itabLookupSlow
    // is reachable (or in non-closed-world builds).
    const auto allStaticItabs = typeConverter.getStaticItabs();
    SmallVector<mlir::LLVM::GlobalOp> liveStaticItabs;
    if (!allStaticItabs.empty() &&
        (!closedWorld || !understood || reached.contains("runtime.itabLookupSlow")))
    {
      for (auto itabGlobal : allStaticItabs)
      {
        if (!closedWorld || !understood || reached.contains(itabGlobal.getSymName()))
          liveStaticItabs.push_back(itabGlobal);
      }
    }
    if (!liveStaticItabs.empty())
    {
      if (auto tableGlobal =
            dyn_cast_or_null<mlir::LLVM::GlobalOp>(module.lookupSymbol("runtime.staticItabTable")))
      {
        const auto loc = module.getLoc();
        OpBuilder modBuilder(module.getBody(), module.getBody()->begin());
        const auto ptrType = mlir::LLVM::LLVMPointerType::get(&getContext());
        const auto arrType = mlir::LLVM::LLVMArrayType::get(ptrType, liveStaticItabs.size());
        auto arrGlobal = mlir::LLVM::GlobalOp::create(
          modBuilder,
          loc,
          arrType,
          /*isConstant=*/true,
          mlir::LLVM::Linkage::Internal,
          "__sigo_static_itabs",
          Attribute());
        {
          OpBuilder initBuilder(&getContext());
          auto* initBlock = initBuilder.createBlock(&arrGlobal.getInitializerRegion());
          initBuilder.setInsertionPointToStart(initBlock);
          Value arrVal = mlir::LLVM::ZeroOp::create(initBuilder, loc, arrType);
          for (size_t i = 0; i < liveStaticItabs.size(); ++i)
          {
            Value itabAddr = mlir::LLVM::AddressOfOp::create(initBuilder, loc, liveStaticItabs[i]);
            arrVal = mlir::LLVM::InsertValueOp::create(
              initBuilder, loc, arrVal, itabAddr, ArrayRef<int64_t>{ static_cast<int64_t>(i) });
          }
          mlir::LLVM::ReturnOp::create(initBuilder, loc, arrVal);
        }

        tableGlobal.setConstant(true);
        tableGlobal.removeValueAttr();
        tableGlobal.getInitializerRegion().getBlocks().clear();
        {
          OpBuilder initBuilder(&getContext());
          auto* initBlock = initBuilder.createBlock(&tableGlobal.getInitializerRegion());
          initBuilder.setInsertionPointToStart(initBlock);
          const auto listType = mlir::cast<mlir::LLVM::LLVMStructType>(tableGlobal.getGlobalType());
          Value listVal = mlir::LLVM::ZeroOp::create(initBuilder, loc, listType);
          Value arrAddr = mlir::LLVM::AddressOfOp::create(initBuilder, loc, arrGlobal);
          listVal = mlir::LLVM::InsertValueOp::create(
            initBuilder, loc, listVal, arrAddr, ArrayRef<int64_t>{ 0 });
          Value lenVal = mlir::LLVM::ConstantOp::create(
            initBuilder,
            loc,
            listType.getBody()[1],
            initBuilder.getIntegerAttr(
              listType.getBody()[1], static_cast<int64_t>(liveStaticItabs.size())));
          listVal = mlir::LLVM::InsertValueOp::create(
            initBuilder, loc, listVal, lenVal, ArrayRef<int64_t>{ 1 });
          mlir::LLVM::ReturnOp::create(initBuilder, loc, listVal);
        }
      }
    }

    pruneColdTypeMetadata(module, reached, closedWorld && understood);
    if (closedWorld && understood)
    {
      const auto liveAfterPrune = computeLiveSymbols(module);
      shareStringData(module, &liveAfterPrune);
    }
    else
    {
      shareStringData(module, nullptr);
    }
    alignConstantGlobals(module, dataLayout);

    // Lower //go:noinline and //go:inline function attributes to LLVM.
    // noinline always takes precedence over inline.
    module.walk(
      [](mlir::LLVM::LLVMFuncOp funcOp)
      {
        if (funcOp->hasAttr("noinline"))
        {
          funcOp->removeAttr("noinline");
          funcOp.setNoInline(true);
        }
        if (funcOp->hasAttr("inline"))
        {
          funcOp->removeAttr("inline");
          if (!funcOp.getNoInline())
            funcOp.setAlwaysInline(true);
        }
      });
    inferNoReturn(module);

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
      callerPCFn.setNoInline(true);
      callerPCFn.setAlwaysInline(false);
      callerPCFn.setInlineHint(false);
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
            funcOp.setAlwaysInline(false);
            funcOp.setInlineHint(false);
            funcOp.setNoInline(true);
          }
          funcOp->removeAttr("go.section");
        }

        if (funcOp.isExternal() || funcOp.getBody().empty())
          return;

        // Mark direct forwarding calls inside promoted-method trampolines as
        // tail calls so LLVM emits a zero-frame branch when ABI permits.
        if (funcOp->hasAttr("promotedFrom"))
        {
          funcOp.walk(
            [](mlir::LLVM::ReturnOp retOp)
            {
              Operation* prev = retOp->getPrevNode();
              auto callOp = dyn_cast_or_null<mlir::LLVM::CallOp>(prev);
              if (!callOp || callOp.getNumResults() != retOp.getNumOperands())
                return;
              for (unsigned i = 0; i < callOp->getNumResults(); ++i)
              {
                if (callOp->getResult(i) != retOp.getOperand(i))
                  return;
              }
              callOp.setTailCallKind(mlir::LLVM::tailcallkind::TailCallKind::Tail);
            });
        }

        // Any function that reads its own return address (runtime.callerPC or
        // a function calling recover()) must not be inlined by LLVM, or
        // llvm.returnaddress(0) would observe the caller's frame instead of
        // this function's direct caller.
        bool usesReturnAddress = false;
        funcOp.walk(
          [&](mlir::LLVM::CallOp callOp)
          {
            if (auto sym = callOp.getCallee(); sym && *sym == "llvm.returnaddress.p0")
            {
              usesReturnAddress = true;
              return WalkResult::interrupt();
            }
            return WalkResult::advance();
          });
        if (usesReturnAddress)
        {
          funcOp.setNoInline(true);
          funcOp.setAlwaysInline(false);
          funcOp.setInlineHint(false);
        }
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
