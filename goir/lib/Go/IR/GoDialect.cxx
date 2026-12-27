#include "Go/IR/GoDialect.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/TypeSwitch.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Complex/IR/Complex.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/DLTI/DLTI.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/DialectImplementation.h>
#include <mlir/IR/OpImplementation.h>
#include <mlir/IR/Types.h>
#include <mlir/Transforms/InliningUtils.h>

#include "Go/IR/GoAttrs.h"
#include "Go/IR/GoEnums.cpp.inc"
#include "Go/IR/GoInterfaces.h"
#include "Go/IR/GoOps.h"
#include "Go/IR/GoOpsDialect.cpp.inc"
#include "Go/IR/GoTypes.h"
#include "Go/IR/Types/Pointer.h"
#include "Go/IR/Types/Struct.h"

// Custom directives of the type assembly formats in GoTypes.cpp.inc.
namespace
{
/// Parses a possibly empty, comma-separated list of types, as the parameters
/// and results of a function type are printed: () has none.
mlir::ParseResult parseGoTypeList(mlir::AsmParser& parser, llvm::SmallVector<mlir::Type>& types)
{
  llvm::SmallVector<mlir::Type> result;
  mlir::Type type;
  const mlir::OptionalParseResult first = parser.parseOptionalType(type);
  if (first.has_value())
  {
    if (failed(*first))
    {
      return mlir::failure();
    }
    result.push_back(type);
    while (succeeded(parser.parseOptionalComma()))
    {
      if (parser.parseType(type))
      {
        return mlir::failure();
      }
      result.push_back(type);
    }
  }
  types = std::move(result);
  return mlir::success();
}

void printGoTypeList(mlir::AsmPrinter& printer, llvm::ArrayRef<mlir::Type> types)
{
  llvm::interleaveComma(types, printer);
}
} // namespace

#define GET_TYPEDEF_CLASSES

#include "Go/IR/GoTypes.cpp.inc"

#define GET_ATTRDEF_CLASSES

#include <stack>

#include "Go/IR/GoAttrDefs.cpp.inc"
#include "Go/IR/GoAttrInterfaces.cpp.inc"
#include "Go/IR/GoOpInterfaces.cpp.inc"
#include "Go/IR/GoTypeInterfaces.cpp.inc"

namespace mlir::go
{
namespace
{
/// Parses the direction keywords, in and out, of an asm constraint.
AsmConstraintDirectionAttr parseAsmConstraintDirection(AsmParser& parser)
{
  MLIRContext* context = parser.getContext();
  const UnitAttr input = succeeded(parser.parseOptionalKeyword("in")) ? UnitAttr::get(context) : UnitAttr();
  const UnitAttr output = succeeded(parser.parseOptionalKeyword("out")) ? UnitAttr::get(context) : UnitAttr();
  return AsmConstraintDirectionAttr::get(context, input, output);
}

void printAsmConstraintDirection(AsmPrinter& printer, AsmConstraintDirectionAttr direction)
{
  if (direction.getInput())
  {
    printer << "in";
  }
  if (direction.getOutput())
  {
    printer << (direction.getInput() ? " out" : "out");
  }
}
} // namespace

Attribute AsmConstraintDirectionAttr::parse(AsmParser& parser, Type)
{
  AsmConstraintDirectionAttr direction;
  if (parser.parseLess() || !(direction = parseAsmConstraintDirection(parser)) || parser.parseGreater())
  {
    return {};
  }
  return direction;
}

void AsmConstraintDirectionAttr::print(AsmPrinter& printer) const
{
  printer << "<";
  printAsmConstraintDirection(printer, *this);
  printer << ">";
}

Attribute AsmConstraintAttr::parse(AsmParser& parser, Type)
{
  MLIRContext* context = parser.getContext();
  std::string registerClass;
  if (parser.parseLess() || parser.parseString(&registerClass))
  {
    return {};
  }
  const AsmConstraintDirectionAttr direction = parseAsmConstraintDirection(parser);

  StringAttr alias;
  if (succeeded(parser.parseOptionalKeyword("alias")))
  {
    std::string name;
    if (parser.parseString(&name))
    {
      return {};
    }
    alias = StringAttr::get(context, name);
  }

  IntegerAttr operandIndex;
  if (succeeded(parser.parseOptionalKeyword("index")))
  {
    int32_t index;
    if (parser.parseInteger(index))
    {
      return {};
    }
    operandIndex = IntegerAttr::get(::mlir::IntegerType::get(context, 32), index);
  }

  const UnitAttr reserve =
    succeeded(parser.parseOptionalKeyword("reserve")) ? UnitAttr::get(context) : UnitAttr();
  if (parser.parseGreater())
  {
    return {};
  }
  return AsmConstraintAttr::get(
    context, StringAttr::get(context, registerClass), direction, alias, operandIndex, reserve);
}

void AsmConstraintAttr::print(AsmPrinter& printer) const
{
  printer << "<";
  printer.printString(getRegisterClass().getValue());
  if (getDirection().getInput() || getDirection().getOutput())
  {
    printer << " ";
    printAsmConstraintDirection(printer, getDirection());
  }
  if (getAlias())
  {
    printer << " alias ";
    printer.printString(getAlias().getValue());
  }
  if (getOperandIndex())
  {
    printer << " index " << getOperandIndex().getInt();
  }
  if (getReserve())
  {
    printer << " reserve";
  }
  printer << ">";
}
} // namespace mlir::go

//===----------------------------------------------------------------------===//
// Go dialect.
//===----------------------------------------------------------------------===//

namespace
{
/// Parses the ODS type Ts whose mnemonic, already consumed, is mnemonic.
/// (generatedTypeParser cannot be used once the mnemonic is consumed: it
/// parses the mnemonic itself.)
template<typename T, typename = void>
struct HasODSParse : std::false_type
{
};
template<typename T>
struct HasODSParse<T, std::void_t<decltype(T::parse(std::declval<mlir::AsmParser&>()))>>
  : std::true_type
{
};

template<typename T>
mlir::Type parseODSTypeBody(mlir::AsmParser& parser)
{
  if constexpr (HasODSParse<T>::value)
    return T::parse(parser);
  else
    return T::get(parser.getContext()); // No parameters: the mnemonic is all.
}

template<typename... Ts>
mlir::OptionalParseResult parseODSType(
  mlir::AsmParser& parser,
  llvm::StringRef mnemonic,
  mlir::Type& value)
{
  mlir::OptionalParseResult result = std::nullopt;
  (void)((mnemonic == Ts::getMnemonic()
            ? (value = parseODSTypeBody<Ts>(parser), result = mlir::success(!!value), true)
            : false) ||
         ...);
  return result;
}
} // namespace

namespace
{
struct GoOpAsmDialectInterface : public mlir::OpAsmDialectInterface
{
  using OpAsmDialectInterface::OpAsmDialectInterface;

  virtual AliasResult getAlias(mlir::Type type, llvm::raw_ostream& os) const override
  {
    return llvm::TypeSwitch<::mlir::Type, AliasResult>(type)
      .Case<mlir::go::NamedType>(
        [&](auto T)
        {
          if (auto structType = mlir::go::dyn_cast<mlir::go::GoStructType>(T))
          {
            if (!structType.isLiteral())
            {
              // Check if this struct contains a recursive self-reference.
              llvm::SmallDenseSet<mlir::go::GoStructType> encountered;
              std::stack<mlir::go::GoStructType> stack;
              stack.push(structType);
              while (!stack.empty())
              {
                auto S = stack.top();
                stack.pop();
                encountered.insert(S);

                for (auto& fieldType : S.getFieldTypes())
                {
                  mlir::go::GoStructType nestedStruct;
                  if (auto memberPointer = mlir::go::dyn_cast<mlir::go::PointerType>(fieldType))
                  {
                    if (memberPointer.getElementType().has_value())
                    {
                      if (
                        auto ptrStruct = mlir::go::dyn_cast<mlir::go::GoStructType>(
                          *memberPointer.getElementType()))
                      {
                        nestedStruct = ptrStruct;
                      }
                    }
                  }
                  else if (
                    auto memberStruct = mlir::go::dyn_cast<mlir::go::GoStructType>(fieldType))
                  {
                    nestedStruct = memberStruct;
                  }

                  if (nestedStruct)
                  {
                    // Check if the struct member has the same identifier as the outer struct.
                    if (!nestedStruct.isLiteral() && nestedStruct.getId() == structType.getId())
                    {
                      // This struct is recursive.
                      return AliasResult::NoAlias;
                    }

                    // Check this struct next.
                    if (!encountered.contains(nestedStruct))
                    {
                      stack.push(nestedStruct);
                    }
                  }
                }
              }
            }
          }

          os << T.getName().str();
          return AliasResult::OverridableAlias;
        })
      .Default([](mlir::Type) { return AliasResult::NoAlias; });
  }
};

struct GoInlinerInterface final : public mlir::DialectInlinerInterface
{
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(mlir::Operation* call, mlir::Operation* callable, bool wouldBeCloned)
    const final
  {
    auto callOp = mlir::dyn_cast<mlir::go::CallOp>(call);
    auto funcOp = mlir::dyn_cast<mlir::go::FuncOp>(callable);
    return callOp && funcOp && callOp.getCallee().has_value() && !callOp.getCalleeValue();
  }

  bool isLegalToInline(
    mlir::Region* dest,
    mlir::Region* src,
    bool wouldBeCloned,
    mlir::IRMapping& valueMapping) const final
  {
    return true;
  }

  bool isLegalToInline(
    mlir::Operation* op,
    mlir::Region* dest,
    bool wouldBeCloned,
    mlir::IRMapping& valueMapping) const final
  {
    if (mlir::isa<mlir::go::DeferOp, mlir::go::RunDefersOp, mlir::go::RecoverOp, mlir::go::PanicOp>(
          op))
    {
      return false;
    }
    if (auto builtin = mlir::dyn_cast<mlir::go::BuiltInCallOp>(op))
    {
      if (builtin.getCallee() == "recover")
      {
        return false;
      }
    }
    return true;
  }

  void handleTerminator(mlir::Operation* op, mlir::Block* newDest) const final
  {
    auto returnOp = mlir::dyn_cast<mlir::go::ReturnOp>(op);
    if (!returnOp)
    {
      return;
    }
    mlir::OpBuilder builder(returnOp);
    llvm::SmallVector<mlir::Value> operands;
    operands.reserve(returnOp.getNumOperands());
    for (auto [val, arg] : llvm::zip(returnOp.getOperands(), newDest->getArguments()))
    {
      if (val.getType() != arg.getType())
      {
        val = mlir::go::BitcastOp::create(builder, returnOp.getLoc(), arg.getType(), val);
      }
      operands.push_back(val);
    }
    mlir::go::BranchOp::create(builder, returnOp.getLoc(), operands, newDest);
    returnOp.erase();
  }

  void handleTerminator(mlir::Operation* op, mlir::ValueRange valuesToRepl) const final
  {
    auto returnOp = mlir::dyn_cast<mlir::go::ReturnOp>(op);
    if (!returnOp)
    {
      return;
    }
    assert(returnOp.getNumOperands() == valuesToRepl.size());
    mlir::OpBuilder builder(returnOp);
    for (auto [res, val] : llvm::zip(valuesToRepl, returnOp.getOperands()))
    {
      if (val.getType() != res.getType())
      {
        val = mlir::go::BitcastOp::create(builder, returnOp.getLoc(), res.getType(), val);
      }
      res.replaceAllUsesWith(val);
    }
    // Note: inlineRegion erases `op` immediately after handleTerminator returns.
  }
};
} // namespace

namespace mlir::go
{
void GoDialect::initialize()
{
  // Add dependent dialect
  this->getContext()->getOrLoadDialect<mlir::arith::ArithDialect>();
  this->getContext()->getOrLoadDialect<mlir::complex::ComplexDialect>();
  this->getContext()->getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  this->getContext()->getOrLoadDialect<mlir::DLTIDialect>();
  this->getContext()->getOrLoadDialect<mlir::func::FuncDialect>();
  this->getContext()->getOrLoadDialect<mlir::LLVM::LLVMDialect>();

  addOperations<
#define GET_OP_LIST

#include "Go/IR/GoOps.cpp.inc"

    >();

  addAttributes<
#define GET_ATTRDEF_LIST

#include "Go/IR/GoAttrDefs.cpp.inc"

    >();

  addTypes<
    mlir::go::InterfaceType,
    mlir::go::GoStructType,
    mlir::go::PointerType,
#define GET_TYPEDEF_LIST

#include "Go/IR/GoTypes.cpp.inc"

    >();

  // Print type aliases and enable GoIR inlining.
  addInterface<GoOpAsmDialectInterface>();
  addInterface<GoInlinerInterface>();

  this->declarePromisedInterface<RuntimeTypeModuleOpInterface, mlir::ModuleOp>();
  mlir::ModuleOp::attachInterface<mlir::go::RuntimeTypeModuleOpInterface>(*this->getContext());
}

::mlir::Type GoDialect::parseType(::mlir::DialectAsmParser& parser) const
{
  ::llvm::SMLoc typeLoc = parser.getCurrentLocation();
  ::llvm::StringRef mnemonic;
  ::mlir::Type value;

  // auto parseResult = ::generatedTypeParser(parser, &mnemonic, value);

  mlir::OptionalParseResult result =
    mlir::AsmParser::KeywordSwitch<::mlir::OptionalParseResult>(parser, &mnemonic)
      .Case(
        IntegerType::getMnemonic(),
        [&](llvm::StringRef, llvm::SMLoc)
        {
          value = IntegerType::parse(parser);
          return success(!!value);
        })
      .Case(
        InterfaceType::getMnemonic(),
        [&](llvm::StringRef, llvm::SMLoc)
        {
          value = InterfaceType::parse(parser);
          return success(!!value);
        })
      .Case(
        GoStructType::getMnemonic(),
        [&](llvm::StringRef, llvm::SMLoc)
        {
          value = GoStructType::parse(parser);
          return success(!!value);
        })
      .Case(
        PointerType::getMnemonic(),
        [&](llvm::StringRef, llvm::SMLoc)
        {
          value = PointerType::parse(parser);
          return success(!!value);
        })
      .Default(
        [&](llvm::StringRef keyword, llvm::SMLoc) -> ::mlir::OptionalParseResult
        {
          // Integer types print as a bare keyword: si, si32, ui8, uiptr.
          if (const auto intType = IntegerType::fromKeyword(getContext(), keyword))
          {
            value = intType;
            return success();
          }
          return parseODSType<
#define GET_TYPEDEF_LIST
#include "Go/IR/GoTypes.cpp.inc"
            >(parser, keyword, value);
        });

  if (result.has_value())
  {
    return value;
  }

  parser.emitError(typeLoc) << "unknown  type `" << mnemonic << "` in dialect `" << getNamespace()
                            << "`";
  return {};
}

/// Print a type registered to this dialect.
void GoDialect::printType(::mlir::Type type, ::mlir::DialectAsmPrinter& printer) const
{
  (void)::llvm::TypeSwitch<::mlir::Type, ::mlir::LogicalResult>(type)
    .Case(
      [&](const IntegerType t)
      {
        t.print(printer);
        return success();
      })
    .Case(
      [&](const InterfaceType t)
      {
        printer << ::mlir::go::InterfaceType::getMnemonic();
        t.print(printer);
        return ::mlir::success();
      })
    .Case(
      [&](const GoStructType t)
      {
        printer << GoStructType::getMnemonic();
        t.print(printer);
        return success();
      })
    .Case(
      [&](const PointerType t)
      {
        printer << PointerType::getMnemonic();
        t.print(printer);
        return success();
      })
    .Default([&](auto t) { return ::generatedTypePrinter(t, printer); });
}

Operation*
GoDialect::materializeConstant(OpBuilder& builder, Attribute value, Type type, Location loc)
{
  // Materialization only receives concrete attribute values (never sym_ref),
  // so it is safe to create the direct-value form of ConstantOp here.
  // The ConstantLike concern only applies to the sym_ref form.
  if (mlir::isa<mlir::IntegerAttr>(value) && mlir::go::isa<mlir::go::IntegerType>(type))
  {
    // Normalize the IntegerAttr to the GoIR integer type width before
    // creating the op, since fold results carry builtin i32/i64 attrs.
    const auto intAttr = mlir::cast<mlir::IntegerAttr>(value);
    const auto goIntType = mlir::go::cast<mlir::go::IntegerType>(type);
    size_t targetWidth;
    if (const auto width = goIntType.getWidth(); width.has_value())
    {
      targetWidth = *width;
    }
    else
    {
      const auto dataLayout = mlir::DataLayout::closest(builder.getInsertionBlock()->getParentOp());
      targetWidth = dataLayout.getTypeSizeInBits(type);
    }
    auto apval = intAttr.getValue().zextOrTrunc(targetWidth);
    auto normalizedAttr =
      mlir::IntegerAttr::get(mlir::IntegerType::get(builder.getContext(), targetWidth), apval);
    return LiteralOp::create(builder, loc, type, normalizedAttr);
  }
  else if (mlir::isa<mlir::BoolAttr>(value))
  {
    return LiteralOp::create(builder, loc, type, value);
  }
  else if (mlir::isa<mlir::IntegerAttr>(value) && mlir::isa<mlir::go::UntypedType>(type))
  {
    return LiteralOp::create(builder, loc, type, value);
  }
  else if (mlir::isa<mlir::FloatAttr>(value))
  {
    return LiteralOp::create(builder, loc, type, value);
  }
  return nullptr;
}

IntegerType IntegerType::get(
  mlir::MLIRContext* context,
  SignednessSemantics signedness,
  std::optional<unsigned> width)
{
  return Base::get(context, signedness, width);
}

IntegerType IntegerType::getChecked(
  ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
  ::mlir::MLIRContext* context,
  IntegerType::SignednessSemantics signedness,
  std::optional<unsigned> width)
{
  if (succeeded(verify(emitError, signedness, width)))
  {
    return get(context, signedness, width);
  }
  return {};
}

FunctionType FunctionType::get(
  mlir::MLIRContext* context,
  mlir::TypeRange inputs,
  mlir::TypeRange results,
  std::optional<mlir::Type> receiver)
{
  Type receiverType;
  if (receiver.has_value())
  {
    receiverType = receiver.value();
  }
  return Base::get(
    context, receiverType, SmallVector<Type>{ inputs }, SmallVector<Type>{ results });
}

} // namespace mlir::go
