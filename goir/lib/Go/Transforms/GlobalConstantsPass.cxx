#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/IRMapping.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Transforms/Util.h"
#include "Go/Util.h"
#include <Go/IR/GoTypes.h>

namespace mlir::go
{
#define GEN_PASS_DEF_GLOBALCONSTANTSPASS
#include "Go/Transforms/Passes.h.inc"

struct GlobalConstantsPass : public impl::GlobalConstantsPassBase<GlobalConstantsPass>
{
  using GlobalConstantsPassBase<GlobalConstantsPass>::GlobalConstantsPassBase;

  void runOnOperation() final
  {
    auto module = getOperation();
    mlir::DataLayout dataLayout(module);

    // Create the builder
    OpBuilder builder(module.getBodyRegion());

    mlir::LowerToLLVMOptions options(&getContext(), dataLayout);
    if (auto dataLayoutStr = dyn_cast<StringAttr>(module->getAttr("llvm.data_layout"));
        dataLayoutStr)
    {
      llvm::DataLayout llvmDataLayout(dataLayoutStr);
      options.dataLayout = llvmDataLayout;
    }

    mlir::go::LLVMTypeConverter converter(module, options);

    auto _stringType = converter.convertType(converter.lookupRuntimeType("string"));

    // Fold all constants with a reference or a body and then replace the operation.
    module.walk(
      [&](ConstantOp op)
      {
        if ((!op.getSymRef() && op.getBody().empty()) || op.getValue())
        {
          return;
        }

        SmallVector<OpFoldResult, 4> foldResults;
        if (failed(op->fold(foldResults)) || foldResults.empty())
        {
          op->emitOpError("failed to fold constant");
          signalPassFailure();
          return;
        }

        const auto foldedValue = mlir::dyn_cast<mlir::Attribute>(foldResults[0]);
        if (!foldedValue)
        {
          op->emitOpError("fold did not produce an attribute");
          signalPassFailure();
          return;
        }

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(op);

        // Create a new constant operation returning the folded value.
        auto newConstOp =
          ConstantOp::create(builder, op.getLoc(), op.getType(), foldedValue, StringAttr());

        // Replace the old operation.
        op->replaceAllUsesWith(newConstOp);

        // Remove the old operation.
        op.erase();
      });

    // Promote stack allocas that solely back compile-time constant non-pointer
    // interface values (e.g. `err = ErrConst` inside an ISR) into immutable
    // module globals in .rodata so they neither heap-allocate nor dangle.
    //
    // Every box of the same constant shares one global: an interface's data
    // pointer can't be observed, and the data is never written. Each global
    // has its type's own alignment, and is unnamed_addr so LLVM may also
    // merge it with equal constants elsewhere.
    {
      const auto& mlirDataLayout = converter.getMLIRDataLayout();
      llvm::DenseMap<std::pair<mlir::Type, mlir::Attribute>, mlir::StringAttr> ifaceConsts;

      SmallVector<AllocaOp> candidateAllocas;
      module.walk(
        [&](AllocaOp allocaOp)
        {
          if (
            !allocaOp.getHeapAttr() && !allocaOp->hasAttr("isArgument") &&
            allocaOp.getNumElements() == 1)
          {
            candidateAllocas.push_back(allocaOp);
          }
        });

      llvm::StringSet<> existingSymbols;
      for (Operation& topOp : *module.getBody())
      {
        if (auto symOp = dyn_cast<SymbolOpInterface>(&topOp))
        {
          existingSymbols.insert(symOp.getName());
        }
      }

      size_t ifaceConstCounter = 0;
      const unsigned ptrBitWidth = converter.getPointerBitwidth();

      std::function<bool(Value, unsigned)> isConstBoxValue = [&](Value v, unsigned depth) -> bool
      {
        if (depth > 16 || !v)
        {
          return false;
        }
        Operation* def = v.getDefiningOp();
        if (!def)
        {
          return false;
        }
        if (isa<ZeroOp, LiteralOp, NilOp>(def))
        {
          return true;
        }
        if (auto constOp = dyn_cast<ConstantOp>(def))
        {
          return constOp.getValue().has_value() && !constOp.getSymRef() &&
            constOp.getBody().empty();
        }
        if (auto insertOp = dyn_cast<InsertOp>(def))
        {
          return isConstBoxValue(insertOp.getValue(), depth + 1) &&
            isConstBoxValue(insertOp.getAggregate(), depth + 1);
        }
        if (auto complexOp = dyn_cast<ComplexOp>(def))
        {
          return isConstBoxValue(complexOp.getReal(), depth + 1) &&
            isConstBoxValue(complexOp.getImag(), depth + 1);
        }
        if (auto castOp = dyn_cast<BitcastOp>(def))
        {
          return isConstBoxValue(castOp.getValue(), depth + 1);
        }
        if (auto addrOp = dyn_cast<AddressOfOp>(def))
        {
          if (auto* symOp = module.lookupSymbol(addrOp.getSymbol()))
          {
            if (auto gOp = dyn_cast<GlobalOp>(symOp))
              return gOp->hasAttr("go.immutable");
            if (auto lgOp = dyn_cast<mlir::LLVM::GlobalOp>(symOp))
              return lgOp.getConstant();
          }
          return false;
        }
        return false;
      };

      std::function<Value(OpBuilder&, Value, DenseMap<Value, Value>&)> cloneConstBoxValue =
        [&](OpBuilder& b, Value v, DenseMap<Value, Value>& cloned) -> Value
      {
        if (auto it = cloned.find(v); it != cloned.end())
        {
          return it->second;
        }
        Operation* def = v.getDefiningOp();
        IRMapping mapping;
        for (Value operand : def->getOperands())
        {
          mapping.map(operand, cloneConstBoxValue(b, operand, cloned));
        }
        Operation* clonedOp = b.clone(*def, mapping);
        Value res = clonedOp->getResult(0);
        cloned[v] = res;
        return res;
      };

      for (AllocaOp allocaOp : candidateAllocas)
      {
        StoreOp singleStore = nullptr;
        SmallVector<NilPointerCheckOp, 2> nilChecks;
        SmallVector<MakeInterfaceOp, 2> makeOps;
        bool valid = true;

        for (Operation* user : allocaOp->getUsers())
        {
          if (auto nilChk = dyn_cast<NilPointerCheckOp>(user))
          {
            if (nilChk.getAddr() != allocaOp.getResult())
            {
              valid = false;
              break;
            }
            nilChecks.push_back(nilChk);
          }
          else if (auto storeOp = dyn_cast<StoreOp>(user))
          {
            if (
              singleStore || storeOp.getAddr() != allocaOp.getResult() ||
              storeOp.getValue() == allocaOp.getResult())
            {
              valid = false;
              break;
            }
            singleStore = storeOp;
          }
          else if (auto makeOp = dyn_cast<MakeInterfaceOp>(user))
          {
            if (
              makeOp.getValue() != allocaOp.getResult() ||
              go::isa<go::PointerType>(go::baseType(makeOp.getDynamicType())))
            {
              valid = false;
              break;
            }
            makeOps.push_back(makeOp);
          }
          else
          {
            valid = false;
            break;
          }
        }

        if (!valid || !singleStore || makeOps.empty())
        {
          continue;
        }

        const Value storedVal = singleStore.getValue();
        const auto loc = allocaOp.getLoc();
        const auto elemType = allocaOp.getElement();

        // Direct-in-word scalar boxing (Phase 3): pack scalars whose width <= ptrBitWidth
        // directly into the interface's value word and eliminate the stack/heap box alloca.
        bool allDirectScalars = llvm::all_of(
          makeOps,
          [&](MakeInterfaceOp mOp)
          {
            return !mOp->hasAttr(kDirectIfaceAttr) &&
              isDirectIfaceScalar(mOp.getDynamicType(), ptrBitWidth) &&
              mOp->getBlock() == singleStore->getBlock() &&
              singleStore->isBeforeInBlock(mOp.getOperation());
          });
        if (allDirectScalars && isDirectIfaceScalar(storedVal.getType(), ptrBitWidth))
        {
          mlir::OpBuilder::InsertionGuard fnGuard(builder);
          builder.setInsertionPoint(singleStore);
          Value packed = packDirectIfaceScalar(builder, loc, storedVal, ptrBitWidth);
          for (MakeInterfaceOp mOp : makeOps)
          {
            mOp.getValueMutable().set(packed);
            mOp->setAttr(kDirectIfaceAttr, builder.getUnitAttr());
          }
          singleStore.erase();
          for (NilPointerCheckOp nilChk : nilChecks)
          {
            nilChk.erase();
          }
          allocaOp.erase();
          continue;
        }

        // Non-direct constant interface boxes (structs, strings, arrays, 64-bit scalars on 32-bit):
        // promote to immutable .rodata globals so HeapEscapePass never heap-allocates them.
        const bool anyDirectScalar = llvm::any_of(
          makeOps,
          [&](MakeInterfaceOp mOp)
          { return isDirectIfaceScalar(mOp.getDynamicType(), ptrBitWidth); });
        if (!anyDirectScalar && isConstBoxValue(storedVal, 0))
        {
          Operation* valDefOp = storedVal.getDefiningOp();
          // Deduplicate 0-operand leaf constants directly.
          const bool keyable = valDefOp->getNumOperands() == 0 &&
            llvm::all_of(valDefOp->getRegions(), [](mlir::Region& r) { return r.empty(); });
          const auto key = std::make_pair(
            elemType,
            mlir::Attribute(builder.getArrayAttr({
              builder.getStringAttr(valDefOp->getName().getStringRef()),
              mlir::TypeAttr::get(valDefOp->getResult(0).getType()),
              valDefOp->getAttrDictionary(),
            })));

          if (auto existing = keyable ? ifaceConsts.lookup(key) : mlir::StringAttr())
          {
            mlir::OpBuilder::InsertionGuard fnGuard(builder);
            builder.setInsertionPoint(allocaOp);
            auto addrOf = AddressOfOp::create(builder, loc, allocaOp.getType(), existing);
            allocaOp.replaceAllUsesWith(addrOf.getResult());
            singleStore.erase();
            for (NilPointerCheckOp nilChk : nilChecks)
            {
              nilChk.erase();
            }
            allocaOp.erase();
            continue;
          }

          std::string symName;
          do
          {
            symName = "__go_iface_const_" + std::to_string(ifaceConstCounter++);
          } while (existingSymbols.contains(symName));
          existingSymbols.insert(symName);
          if (keyable)
          {
            ifaceConsts[key] = builder.getStringAttr(symName);
          }

          {
            mlir::OpBuilder::InsertionGuard modGuard(builder);
            builder.setInsertionPointToStart(module.getBody());
            const Location globalLoc = builder.getUnknownLoc();

            auto globalOp = GlobalOp::create(
              builder,
              globalLoc,
              mlir::TypeAttr::get(elemType),
              builder.getStringAttr(symName),
              mlir::StringAttr(),
              builder.getI64IntegerAttr(static_cast<int64_t>(
                mlirDataLayout.getTypeABIAlignment(converter.convertType(elemType)))));
            globalOp->setAttr(
              "llvm.linkage",
              mlir::LLVM::LinkageAttr::get(&getContext(), mlir::LLVM::Linkage::Internal));
            globalOp->setAttr("go.immutable", mlir::UnitAttr::get(&getContext()));
            globalOp->setAttr("go.unnamed_addr", mlir::UnitAttr::get(&getContext()));

            auto* initBlock = builder.createBlock(&globalOp.getInitializerRegion());
            builder.setInsertionPointToStart(initBlock);
            DenseMap<Value, Value> cloned;
            Value rootVal = cloneConstBoxValue(builder, storedVal, cloned);
            YieldOp::create(builder, globalLoc, rootVal);
          }

          {
            mlir::OpBuilder::InsertionGuard fnGuard(builder);
            builder.setInsertionPoint(allocaOp);
            auto addrOf =
              AddressOfOp::create(builder, loc, allocaOp.getType(), builder.getStringAttr(symName));
            allocaOp.replaceAllUsesWith(addrOf.getResult());
          }

          singleStore.erase();
          for (NilPointerCheckOp nilChk : nilChecks)
          {
            nilChk.erase();
          }
          allocaOp.erase();
          continue;
        }
      }

      // Pack any remaining direct-scalar MakeInterfaceOp whose operand was not a
      // single-use stack alloca (e.g. a shared alloca, global address, or cross-block store)
      // by loading the scalar and packing it into the interface word directly.
      module.walk(
        [&](MakeInterfaceOp makeOp)
        {
          if (makeOp->hasAttr(kDirectIfaceAttr))
          {
            return;
          }
          const mlir::Type dynType = makeOp.getDynamicType();
          if (!isDirectIfaceScalar(dynType, ptrBitWidth))
          {
            return;
          }
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(makeOp);
          const Location loc = makeOp.getLoc();
          auto typedPtrT = go::PointerType::get(&getContext(), dynType);
          Value ptr = makeOp.getValue();
          if (ptr.getType() != typedPtrT)
          {
            ptr = BitcastOp::create(builder, loc, typedPtrT, ptr);
          }
          Value loaded = LoadOp::create(builder, loc, dynType, ptr, UnitAttr{}, UnitAttr{});
          Value packed = packDirectIfaceScalar(builder, loc, loaded, ptrBitWidth);
          makeOp.getValueMutable().set(packed);
          makeOp->setAttr(kDirectIfaceAttr, builder.getUnitAttr());
        });
    }

    // Collect debug metadata from package-level constant declarations before erasing them.
    SmallVector<mlir::Attribute> scalarConstDebugExprs;
    llvm::StringMap<SmallVector<mlir::Attribute>> stringConstDebugExprs;
    module.walk(
      [&](GlobalConstantOp op)
      {
        if (
          const auto fusedLoc =
            op.getLoc()->findInstanceOf<mlir::FusedLocWith<mlir::LLVM::DIGlobalVariableExpressionAttr>>())
        {
          const auto diGlobalExprAttr = fusedLoc.getMetadata();
          if (const auto strAttr = op->getAttrOfType<mlir::StringAttr>("go.const_string_value"))
          {
            stringConstDebugExprs[strAttr.getValue()].push_back(diGlobalExprAttr);
          }
          else
          {
            scalarConstDebugExprs.push_back(diGlobalExprAttr);
          }
        }
        op.erase();
      });

    if (!scalarConstDebugExprs.empty() && !module.lookupSymbol("__go_debug_constants"))
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(&module.getBodyRegion().front());
      mlir::LLVM::GlobalOp::create(
        builder,
        module.getLoc(),
        builder.getI8Type(),
        /*isConstant=*/true,
        mlir::LLVM::Linkage::External,
        "__go_debug_constants",
        Attribute(),
        /*alignment=*/0,
        /*addrSpace=*/0,
        /*dsoLocal=*/false,
        /*thread_local_=*/false,
        /*comdat=*/mlir::SymbolRefAttr(),
        /*attrs=*/llvm::ArrayRef<mlir::NamedAttribute>(),
        /*dbgExprs=*/scalarConstDebugExprs);
    }

    // Collect the values that globals will be created from.
    llvm::StringMap<mlir::Location> globalStringMap;
    llvm::StringMap<uint64_t> stringAlignments;
    SmallVector<std::tuple<std::string, std::string, mlir::Location>> globalStrings;
    module.walk(
      [&](ConstantOp constOp)
      {
        const auto baseT = mlir::go::baseType(constOp.getType());
        const bool isStringConst = go::isa<go::StringType>(baseT) ||
          (go::isa<go::UntypedType>(baseT) &&
           go::cast<go::UntypedType>(baseT).getBasicKind().getValue() ==
             go::UntypedBasicKind::String);
        if (isStringConst && constOp.getValue())
        {
          if (const auto strAttr = mlir::dyn_cast<mlir::StringAttr>(*constOp.getValue()))
          {
            // A //sigo:align on an embedded file's variable aligns its bytes.
            uint64_t alignment = 0;
            if (auto alignAttr = constOp->getAttrOfType<mlir::IntegerAttr>("go.alignment"))
              alignment = alignAttr.getValue().getZExtValue();

            // Has this string already been encountered? Every use shares
            // one copy, aligned for the use that needs the most.
            auto [it, inserted] = globalStringMap.try_emplace(strAttr.getValue(), constOp.getLoc());
            if (inserted)
            {
              std::string section;
              if (constOp->hasAttrOfType<mlir::StringAttr>("go.section"))
              {
                section = constOp->getAttrOfType<mlir::StringAttr>("go.section").getValue();
              }
              stringAlignments[strAttr.getValue()] = alignment;
              globalStrings.push_back(
                std::make_tuple(strAttr.getValue().str(), section, constOp.getLoc()));
            }
            else
            {
              uint64_t& existing = stringAlignments[strAttr.getValue()];
              existing = std::max(existing, alignment);
            }
          }
        }
      });

    // Create the global constant strings
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(&module.getBodyRegion().front());
      for (const auto& [str, section, loc] : globalStrings)
      {
        const auto strHash = stableHash(str);

        // Create the global Go-string
        std::string name = "gostr_" + std::to_string(strHash);
        mlir::LLVM::GlobalOp globalGoStrOp;
        globalGoStrOp = mlir::LLVM::GlobalOp::create(builder, 
          loc, _stringType, true, mlir::LLVM::Linkage::External, name, Attribute(), 0);
        if (const auto dbgIt = stringConstDebugExprs.find(str); dbgIt != stringConstDebugExprs.end())
        {
          globalGoStrOp.setDbgExprsAttr(
            mlir::ArrayAttr::get(&getContext(), dbgIt->second));
        }

        // Init block
        {
          mlir::OpBuilder::InsertionGuard guard(builder);

          // Create the initializer block
          auto initBlock = builder.createBlock(&globalGoStrOp.getInitializerRegion());

          // Position the build inside the init block
          builder.setInsertionPointToStart(initBlock);

          // Create the global C-string
          name = "cstr_" + std::to_string(strHash);
          auto globalCStr =
            mlir::go::createGlobalString(
              loc, builder, name, str, section, mlir::LLVM::Linkage::External,
              stringAlignments.lookup(str));

          // Position the global after the C-string
          builder.setInsertionPointAfterValue(globalCStr);

          // Create the string length constant value
          mlir::Value lenVal = mlir::LLVM::ConstantOp::create(builder, 
            loc, builder.getI32Type(), builder.getI32IntegerAttr(str.length()));

          // Create the struct
          mlir::Value structValue = mlir::LLVM::UndefOp::create(builder, loc, _stringType);
          structValue = mlir::LLVM::InsertValueOp::create(builder, loc, structValue, globalCStr, ArrayRef<int64_t>{0});
          structValue = mlir::LLVM::InsertValueOp::create(builder, loc, structValue, lenVal, ArrayRef<int64_t>{1});
          mlir::LLVM::ReturnOp::create(builder, loc, structValue);
        }
      }
    }

    // Declare all other globals
    createGlobals(module, converter, builder);
  }

  void
  createGlobals(mlir::ModuleOp module, const LLVMTypeConverter& typeConverter, OpBuilder& builder)
  {
    mlir::OpBuilder::InsertionGuard guard(builder);
    llvm::StringSet<> definedSymbols;
    for (Operation& topOp : *module.getBody())
    {
      if (auto symOp = dyn_cast<SymbolOpInterface>(&topOp))
      {
        definedSymbols.insert(symOp.getName());
      }
    }

    DenseMap<StringRef, GlobalOp> globalOps;

    // Find all globals. The resulting set is de-duplicated by symbol name.
    module.walk(
      [&](GlobalOp op)
      {
        const auto symbol = op.getSymName();

        // Avoid redefinitions.
        if (definedSymbols.contains(symbol))
          return;

        // De-duplicate by symbol name - first occurrence wins.
        globalOps.try_emplace(symbol, op);
      });

    // Declare each of the globals.
    builder.setInsertionPointToStart(module.getBody());
    for (auto [symbol, op] : globalOps)
    {
      auto type = go::cast<PointerType>(op.getType());
      auto resultType = typeConverter.convertType(*type.getElementType());

      // TODO: Alignment needs to be specified to avoid issues on platforms that do not allow
      // unaligned memory access.
      const bool isImmutable = op->hasAttr("go.immutable");
      auto globalOp = mlir::LLVM::GlobalOp::create(builder,
        op.getLoc(),
        resultType,
        isImmutable,
        mlir::LLVM::Linkage::External,
        op.getSymName(),
        Attribute());

      if (op->hasAttr("llvm.debug.global_expr"))
      {
        auto globalExpr =
          mlir::cast<LLVM::DIGlobalVariableExpressionAttr>(op->getAttr("llvm.debug.global_expr"));
        globalOp.setDbgExprsAttr(
          mlir::ArrayAttr::get(module->getContext(), SmallVector<mlir::Attribute>{ globalExpr }));
      }

      bool shouldInitialize = true;

      if (op->hasAttr("llvm.linkage"))
      {
        if (auto linkage = mlir::cast<LLVM::LinkageAttr>(op->getAttr("llvm.linkage"));
            linkage.getLinkage() == LLVM::Linkage::External)
        {
          // Explicit external global should not be considered for initialization as externally
          // linked objects are expected to satisfy this dependency.
          shouldInitialize = false;
        }
      }

      // Create the init block only if the global should be initialized
      if (shouldInitialize)
      {
        mlir::OpBuilder::InsertionGuard guard(builder);

        // Create the initializer block
        auto initBlock = builder.createBlock(&globalOp.getInitializerRegion());

        // Position the build inside the init block
        builder.setInsertionPointToStart(initBlock);

        // Zero initialize the global for now
        // TODO: The usages of the global should be analyzed. The package init methods contain
        // initializers
        //       for these globals and the foldable and materializable operations could be moved
        //       here in theory.

        mlir::Value zeroValue = mlir::LLVM::ZeroOp::create(builder, op.getLoc(), resultType);
        mlir::LLVM::ReturnOp::create(builder, op.getLoc(), zeroValue);
      }
    }
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<GoDialect>();
    registry.insert<mlir::LLVM::LLVMDialect>();
  }
};

} // namespace mlir::go
