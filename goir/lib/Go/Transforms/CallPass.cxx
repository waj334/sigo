#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/raw_ostream.h>

#include <mlir/Conversion/LLVMCommon/Pattern.h>
#include <mlir/Dialect/Ptr/IR/PtrOpsDialect.h.inc>
#include <mlir/Pass/Pass.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_CALLPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct CallPass : ::mlir::go::impl::CallPassBase<CallPass>
{
  llvm::SmallDenseMap<llvm::hash_code, std::string> m_thunkSymbols;
  llvm::SmallDenseMap<uint64_t, std::string> m_wrapperSymbols;
  llvm::SmallDenseMap<uint64_t, std::string> m_deferWrapperSymbols;

  std::pair<mlir::FlatSymbolRefAttr, mlir::Value> createDirectCallWrapper(
    mlir::OpBuilder& builder,
    mlir::ModuleOp module,
    const mlir::Location loc,
    mlir::go::FuncOp calleeFunc,
    mlir::ValueRange args,
    bool isDefer = false)
  {
    const auto ptrType = builder.getType<mlir::go::PointerType>(std::nullopt);
    const auto fnSig = calleeFunc.getFunctionType();
    const mlir::TypeRange resultTypes = fnSig.getResults();
    const StringRef calleeSym = calleeFunc.getSymName();

    std::string wrapperKey;
    llvm::raw_string_ostream keyStream(wrapperKey);
    keyStream << (isDefer ? "direct_defer" : "direct_call") << ';' << calleeSym << ';'
              << args.size() << ';';

    SmallVector<std::tuple<mlir::StringAttr, mlir::Type, mlir::StringAttr>> ctxStructTypes;
    ctxStructTypes.reserve(args.size());
    for (const auto& arg : args)
    {
      arg.getType().print(keyStream);
      keyStream << ',';
      ctxStructTypes.emplace_back(
        builder.getStringAttr(""), arg.getType(), builder.getStringAttr(""));
    }
    const uint64_t keyHash = stableHash(wrapperKey);

    mlir::go::GoStructType ctxStructType;
    mlir::Value ctxValue;
    if (!args.empty())
    {
      ctxStructType = mlir::go::GoStructType::getLiteral(builder.getContext(), ctxStructTypes);
      ctxValue = mlir::go::ZeroOp::create(builder, loc, ctxStructType);
      for (size_t i = 0; i < args.size(); ++i)
      {
        ctxValue = mlir::go::InsertOp::create(builder, loc, ctxStructType, args[i], i, ctxValue);
      }
    }

    auto& wrapperMap = isDefer ? this->m_deferWrapperSymbols : this->m_wrapperSymbols;
    std::string symbol;
    if (const auto it = wrapperMap.find(keyHash); it == wrapperMap.end())
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(module.getBody());

      symbol = (isDefer ? "_defer_wrapper_" : "_call_wrapper_") + std::to_string(keyHash) + "$" +
               calleeSym.str();
      auto signature = builder.getType<mlir::go::FunctionType>(
        mlir::SmallVector<mlir::Type>{ ptrType }, resultTypes);

      const mlir::Location wrapperLoc = builder.getUnknownLoc();
      auto funcOp = FuncOp::create(builder, wrapperLoc, symbol, signature);
      auto entryBlock = funcOp.addEntryBlock();

      mlir::OpBuilder::InsertionGuard guard2(builder);
      builder.setInsertionPointToStart(entryBlock);
      const mlir::Value closureValue = entryBlock->getArgument(0);

      SmallVector<Value> callArgs(args.size());
      for (int32_t i = 0; i < static_cast<int32_t>(args.size()); ++i)
      {
        const auto argType = args[i].getType();
        Value callArgPtr = GetElementPointerOp::create(
          builder,
          wrapperLoc,
          ptrType,
          closureValue,
          ctxStructType,
          ValueRange{},
          SmallVector<int32_t>{ 0, i },
          SmallVector<bool>{ false, false });
        callArgs[i] = LoadOp::create(builder, wrapperLoc, argType, callArgPtr, UnitAttr(), UnitAttr());
      }

      mlir::Value prevDeferPC;
      if (isDefer)
      {
        const auto uintPtrType =
          mlir::go::IntegerType::get(builder.getContext(), mlir::go::IntegerType::Uintptr);
        mlir::Value wrapperPC = CallOp::create(
                                  builder,
                                  wrapperLoc,
                                  SmallVector<mlir::Type>{ uintPtrType },
                                  "runtime.callerPC",
                                  ValueRange{})
                                  .getResult(0);
        prevDeferPC = CallOp::create(
                        builder,
                        wrapperLoc,
                        SmallVector<mlir::Type>{ uintPtrType },
                        "runtime.deferBegin",
                        ValueRange{ wrapperPC })
                        .getResult(0);
      }

      auto results =
        CallOp::create(builder, wrapperLoc, resultTypes, calleeSym, callArgs).getResults();

      if (isDefer)
      {
        CallOp::create(
          builder, wrapperLoc, SmallVector<mlir::Type>{}, "runtime.deferEnd", ValueRange{ prevDeferPC });
      }

      mlir::go::ReturnOp::create(builder, wrapperLoc, results);
      wrapperMap[keyHash] = symbol;
    }
    else
    {
      symbol = it->second;
    }

    return std::make_pair(builder.getAttr<mlir::FlatSymbolRefAttr>(symbol), ctxValue);
  }

  std::pair<mlir::FlatSymbolRefAttr, mlir::Value> createCallWrapper(
    mlir::OpBuilder& builder,
    mlir::ModuleOp module,
    const mlir::Location loc,
    mlir::Value callee,
    mlir::ValueRange args,
    mlir::StringAttr method = mlir::StringAttr(),
    bool isDefer = false)
  {
    const auto ptrType = builder.getType<mlir::go::PointerType>(std::nullopt);

    SmallVector<mlir::Value> calleeArgs;
    mlir::Value calleeValue;
    bool isInterface = false;
    mlir::Type interfaceType;

    mlir::TypeRange resultTypes;
    mlir::TypeSwitch<mlir::Type>(mlir::go::baseType(callee.getType()))
      .Case(
        [&](const InterfaceType& type)
        {
          isInterface = true;
          calleeValue = callee;
          interfaceType = type;

          const auto methodSignature =
            mlir::cast<mlir::go::FunctionType>(type.getMethods()[method.str()]);
          resultTypes = methodSignature.getResults();
        })
      .Case(
        [&](const PointerType& type)
        {
          calleeValue = callee;
          const auto calleeType = *type.getElementType();
          const auto calleeSignature =
            mlir::dyn_cast_or_null<mlir::go::FunctionType>(mlir::go::baseType(calleeType));
          resultTypes = calleeSignature.getResults();
        })
      .Case(
        [&](const GoStructType& type)
        {
          // TODO: Probably should represent this one by some closure type.
          calleeValue = ExtractOp::create(builder, loc, ptrType, 0, callee);
          mlir::Value argsPtrValue = ExtractOp::create(builder, loc, ptrType, 1, callee);

          // Prepend the previous arguments pointer value to the argument list.
          calleeArgs.push_back(argsPtrValue);
        })
      .Default([&](const mlir::Type&) { assert(false && "unhandled callee type"); });

    // Append the incoming call arguments.
    calleeArgs.append(args.begin(), args.end());

    // The wrapper's key: its kind and the types it passes. Printed, not the
    // types' storage pointers, so the wrapper's name is the same every build.
    std::string wrapperKey;
    llvm::raw_string_ostream keyStream(wrapperKey);
    keyStream << (isDefer ? "defer" : "call") << ';' << (isInterface ? method.str() : "") << ';';
    calleeValue.getType().print(keyStream);
    keyStream << ';' << calleeArgs.size() << ';' << resultTypes.size() << ';';

    SmallVector<std::tuple<mlir::StringAttr, mlir::Type, mlir::StringAttr>> ctxStructTypes;
    ctxStructTypes.emplace_back(
      builder.getStringAttr(""), calleeValue.getType(), builder.getStringAttr(""));

    // Add the argument value types.
    for (const auto& arg : calleeArgs)
    {
      arg.getType().print(keyStream);
      keyStream << ',';
      ctxStructTypes.emplace_back(
        builder.getStringAttr(""), arg.getType(), builder.getStringAttr(""));
    }

    keyStream << ';';
    for (const auto& resType : resultTypes)
    {
      resType.print(keyStream);
      keyStream << ',';
    }
    const uint64_t argsHash = stableHash(wrapperKey);

    // Create a struct type for these call arguments.
    const auto ctxStructType =
      mlir::go::GoStructType::getLiteral(builder.getContext(), ctxStructTypes);

    // Create the context struct value.
    mlir::Value ctxValue = mlir::go::ZeroOp::create(builder, loc, ctxStructType);
    ctxValue = mlir::go::InsertOp::create(builder, loc, ctxStructType, calleeValue, 0, ctxValue);
    for (size_t i = 0; i < calleeArgs.size(); i++)
    {
      ctxValue =
        mlir::go::InsertOp::create(builder, loc, ctxStructType, calleeArgs[i], i + 1, ctxValue);
    }

    auto& wrapperMap = isDefer ? this->m_deferWrapperSymbols : this->m_wrapperSymbols;
    std::string symbol;
    if (const auto it = wrapperMap.find(argsHash); it == wrapperMap.end())
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(module.getBody());

      // Format the wrapper symbol name.
      symbol = (isDefer ? "_defer_wrapper_" : "_call_wrapper_") + std::to_string(argsHash);

      // Create the signature for this function.
      auto signature = builder.getType<mlir::go::FunctionType>(
        mlir::SmallVector<mlir::Type>{ ptrType }, resultTypes);

      // Create a new call wrapper function. Use an unknown location so the
      // synthetic wrapper never inherits the caller op's DIScopeAttr.
      {
        const mlir::Location wrapperLoc = builder.getUnknownLoc();
        auto funcOp = FuncOp::create(builder, wrapperLoc, symbol, signature);
        auto entryBlock = funcOp.addEntryBlock();

        mlir::OpBuilder::InsertionGuard guard2(builder);
        builder.setInsertionPointToStart(entryBlock);
        const mlir::Value closureValue = entryBlock->getArgument(0);

        // Unpack the call arguments.
        SmallVector<Value> callArgs(calleeArgs.size());
        for (int32_t i = 0; i < static_cast<int32_t>(callArgs.size()); ++i)
        {
          const auto argType = calleeArgs[i].getType();
          Value callArgPtr = GetElementPointerOp::create(builder, 
            wrapperLoc,
            ptrType,
            closureValue,
            ctxStructType,
            ValueRange{},
            SmallVector<int32_t>{ 0, i + 1 },
            SmallVector<bool>{ false, false });
          callArgs[i] = LoadOp::create(builder, wrapperLoc, argType, callArgPtr, UnitAttr(), UnitAttr());
        }

        mlir::Value interfaceValue;
        mlir::Value funcPtr;
        if (isInterface)
        {
          // Unpack the interface receiver value.
          interfaceValue =
            LoadOp::create(builder, wrapperLoc, interfaceType, closureValue, UnitAttr(), UnitAttr());
        }
        else
        {
          // Unpack the callee function pointer and nil-check it.
          funcPtr = LoadOp::create(builder, wrapperLoc, ptrType, closureValue, UnitAttr(), UnitAttr());
          NilPointerCheckOp::create(builder, wrapperLoc, funcPtr);
        }

        // For defer wrappers, record the wrapper PC immediately before the direct
        // deferred call so runtime._recover can distinguish direct deferred calls
        // from nested helper calls.
        mlir::Value prevDeferPC;
        if (isDefer)
        {
          const auto uintPtrType =
            mlir::go::IntegerType::get(builder.getContext(), mlir::go::IntegerType::Uintptr);
          mlir::Value wrapperPC = CallOp::create(
                                    builder,
                                    wrapperLoc,
                                    SmallVector<mlir::Type>{ uintPtrType },
                                    "runtime.callerPC",
                                    ValueRange{})
                                    .getResult(0);
          prevDeferPC = CallOp::create(
                          builder,
                          wrapperLoc,
                          SmallVector<mlir::Type>{ uintPtrType },
                          "runtime.deferBegin",
                          ValueRange{ wrapperPC })
                          .getResult(0);
        }

        mlir::ValueRange results;
        if (isInterface)
        {
          // Call the function being wrapped.
          results =
            InterfaceCallOp::create(builder, wrapperLoc, resultTypes, method, interfaceValue, callArgs)
              .getResults();
        }
        else
        {
          // Call the function being wrapped.
          results =
            CallIndirectOp::create(builder, wrapperLoc, resultTypes, funcPtr, callArgs).getResults();
        }

        if (isDefer)
        {
          CallOp::create(
            builder, wrapperLoc, SmallVector<mlir::Type>{}, "runtime.deferEnd", ValueRange{ prevDeferPC });
        }

        // Create return operation.
        mlir::go::ReturnOp::create(builder, wrapperLoc, results);
      }

      // Cache this wrapper symbol.
      wrapperMap[argsHash] = symbol;
    }
    else
    {
      symbol = it->second;
    }
    return std::make_pair(builder.getAttr<mlir::FlatSymbolRefAttr>(symbol), ctxValue);
  }

  void runOnOperation() final
  {
    auto context = &this->getContext();
    auto module = getOperation();

    mlir::DataLayout dataLayout(module);
    mlir::LowerToLLVMOptions options(&getContext(), dataLayout);
    if (auto dataLayoutStr = dyn_cast<StringAttr>(module->getAttr("llvm.data_layout"));
        dataLayoutStr)
    {
      llvm::DataLayout llvmDataLayout(dataLayoutStr);
      options.dataLayout = llvmDataLayout;
    }

    auto typeConverter = mlir::go::LLVMTypeConverter(module, options);
    const auto ptrType = PointerType::get(context, std::nullopt);
    const auto funcType = typeConverter.lookupRuntimeType("func");
    const auto ifaceRuntimeType = typeConverter.lookupRuntimeType("interface");

    // Walk all defer calls and make sure all return paths in the parent function run defers before
    // exiting.
    mlir::DenseSet<mlir::Operation*> visitedFuncs;
    module.walk(
      [&](mlir::Operation* op)
      {
        mlir::TypeSwitch<mlir::Operation*>(op)
          .Case([&](mlir::go::CallOp op) { this->processCallOp(module, op, ptrType, funcType); })
          .Case(
            [&](mlir::go::DeferOp op)
            {
              // Insert RunDefersOp while we know what this operation's parent is.
              // NOTE: This MUST be done before the following call to processSpecialCallOp because
              //       this defer operation may be removed by it.
              auto parentOp = op->getParentOfType<mlir::go::FuncOp>();
              if (visitedFuncs.insert(parentOp.getOperation()).second)
              {
                const auto resultTypes = parentOp.getFunctionType().getResults();
                mlir::SmallVector<AllocaOp> namedByIdx(resultTypes.size(), nullptr);
                bool hasNamedReturns = false;
                parentOp.walk(
                  [&](AllocaOp allocaOp)
                  {
                    if (auto idxAttr = allocaOp->getAttrOfType<IntegerAttr>("go.named_return_index"))
                    {
                      const int64_t idx = idxAttr.getInt();
                      if (idx >= 0 && static_cast<size_t>(idx) < namedByIdx.size())
                      {
                        namedByIdx[idx] = allocaOp;
                        hasNamedReturns = true;
                      }
                    }
                  });

                parentOp.walk(
                  [&](mlir::go::ReturnOp returnOp)
                  {
                    OpBuilder builder(returnOp);
                    mlir::go::RunDefersOp::create(builder, returnOp.getLoc());
                    if (hasNamedReturns && returnOp.getNumOperands() == resultTypes.size())
                    {
                      for (size_t i = 0; i < resultTypes.size(); ++i)
                      {
                        if (namedByIdx[i])
                        {
                          mlir::Value reloaded = LoadOp::create(
                            builder,
                            returnOp.getLoc(),
                            resultTypes[i],
                            namedByIdx[i].getResult(),
                            UnitAttr(),
                            UnitAttr());
                          returnOp.setOperand(i, reloaded);
                        }
                      }
                    }
                  });
              }

              this->processSpecialCallOp(
                module, op, ptrType, funcType, ifaceRuntimeType, /*isDefer=*/true);
            })
          .Case(
            [&](mlir::go::GoOp op)
            {
              this->processSpecialCallOp(
                module, op, ptrType, funcType, ifaceRuntimeType, /*isDefer=*/false);
            });
      });
  }

  static void
  processCallOp(mlir::ModuleOp module, mlir::go::CallOp op, mlir::Type ptrType, mlir::Type funcType)
  {
    OpBuilder builder(op);
    const auto loc = op.getLoc();
    auto callOperands = op.getCallOperands();

    if (const auto callee = op.getCalleeValue(); callee && callee.getType() == funcType)
    {
      // Create an indirect call from the closure value.
      const mlir::Value fptr = mlir::go::ExtractOp::create(builder, loc, ptrType, 0, callee);
      const mlir::Value args = mlir::go::ExtractOp::create(builder, loc, ptrType, 1, callee);

      mlir::go::NilPointerCheckOp::create(builder, loc, fptr);

      mlir::SmallVector<mlir::Value> allArgs;
      allArgs.push_back(args);
      allArgs.insert(allArgs.end(), callOperands.begin(), callOperands.end());

      auto callIndirectOp =
        mlir::go::CallIndirectOp::create(builder, loc, op.getResultTypes(), fptr, allArgs);
      op->replaceAllUsesWith(callIndirectOp);
      op->erase();
    }
  }

  template<typename T>
  void processSpecialCallOp(
    mlir::ModuleOp module,
    T op,
    mlir::Type ptrType,
    mlir::Type funcType,
    mlir::Type ifaceRuntimeType,
    bool isDefer)
  {
    const auto loc = op.getLoc();
    std::optional<std::pair<mlir::FlatSymbolRefAttr, mlir::Value>> wrappedCallee;
    OpBuilder builder(op);
    mlir::go::FunctionType signature;
    if (op.getSymName())
    {
      auto funcOp = mlir::cast<mlir::go::FuncOp>(module.lookupSymbol(*op.getSymName()));
      signature = funcOp.getFunctionType();
      wrappedCallee =
        createDirectCallWrapper(builder, module, loc, funcOp, op.getCalleeOperands(), isDefer);
    }
    else if (op.getCalleeValue())
    {
      signature = mlir::cast<mlir::go::FunctionType>(*op.getSignature());
      if (isDefer || op.getCalleeOperands().size() > 0)
      {
        // Always wrap deferred calls so deferBegin/deferEnd bracket the direct
        // deferred invocation (and nil function values are nil-checked).
        wrappedCallee = createCallWrapper(
          builder, module, op.getLoc(), op.getCalleeValue(), op.getCalleeOperands(), StringAttr(), isDefer);
      }
    }
    else if (op.getIfaceValue())
    {
      if (ifaceRuntimeType)
      {
        const auto ifaceStructType = mlir::go::cast<mlir::go::GoStructType>(ifaceRuntimeType);
        const mlir::Value ifaceStruct =
          BitcastOp::create(builder, loc, ifaceRuntimeType, op.getIfaceValue());
        const mlir::Value typePtr =
          ExtractOp::create(builder, loc, ifaceStructType.getFieldType(1), 1, ifaceStruct);
        NilPointerCheckOp::create(builder, loc, typePtr);
      }
      wrappedCallee = createCallWrapper(
        builder,
        module,
        op.getLoc(),
        op.getIfaceValue(),
        op.getCalleeOperands(),
        op.getMethodNameAttr(),
        isDefer);
      const auto ifaceType = mlir::go::cast<mlir::go::InterfaceType>(op.getIfaceValue().getType());
      signature =
        mlir::cast<mlir::go::FunctionType>(ifaceType.getMethods().at(op.getMethodName()->str()));
    }
    else
    {
      assert(false && "unhandled");
    }

    assert(signature && "signature is nullptr");

    if (wrappedCallee.has_value())
    {
      const auto symbol = wrappedCallee.value().first;
      const auto args = wrappedCallee.value().second;

      // Get the call wrapper function by symbol.
      Value funcPtr = AddressOfOp::create(builder, loc, ptrType, symbol);

      // Allocate memory to store the call args when non-empty; 0-arg direct
      // wrappers don't dereference the closure pointer and need no heap alloc.
      Value argsPtr;
      if (args)
      {
        argsPtr = AllocaOp::create(builder, 
          loc, ptrType, args.getType(), 1, builder.getUnitAttr(), StringAttr());
        StoreOp::create(builder, loc, args, argsPtr, UnitAttr(), UnitAttr());
      }
      else
      {
        argsPtr = ZeroOp::create(builder, loc, ptrType);
      }

      // Create the func value.
      mlir::Value funcValue = ZeroOp::create(builder, loc, funcType);
      funcValue = InsertOp::create(builder, loc, funcType, funcPtr, 0, funcValue);
      funcValue = InsertOp::create(builder, loc, funcType, argsPtr, 1, funcValue);

      // Replace the defer op call.
      const auto signatureAttr = mlir::TypeAttr::get(signature);
      T::create(builder, loc, signatureAttr, funcValue);
      op->erase();
    }
  }
};

} // namespace
} // namespace mlir::go
