#include <mlir/Interfaces/FunctionImplementation.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"

namespace mlir::go
{

void FuncOp::build(
  ::mlir::OpBuilder& odsBuilder,
  ::mlir::OperationState& odsState,
  StringRef name,
  FunctionType type,
  ArrayRef<NamedAttribute> attrs)
{
  odsState.addAttribute(SymbolTable::getSymbolAttrName(), odsBuilder.getStringAttr(name));
  odsState.addAttribute(getFunctionTypeAttrName(odsState.name), TypeAttr::get(type));
  odsState.attributes.append(attrs.begin(), attrs.end());
  odsState.addRegion();
}

// The assembly format, a definition and a declaration:
//
//   go.func [%recv : !T] @name(%a : !A, %b : !B) -> (!R, !S) attributes {...} {
//     ...
//   }
//   go.func [!T] @name(!A, !B) -> !R attributes {...}
//
// The receiver is optional. A single result that is not a function type is
// printed without parentheses. Every attribute but the symbol name and the
// function type is printed in the dictionary, so a dump reads back to the
// same function.
::mlir::ParseResult FuncOp::parse(::mlir::OpAsmParser& p, ::mlir::OperationState& result)
{
  StringAttr symbolNameAttr;
  SmallVector<OpAsmParser::Argument> args;
  std::optional<Type> receiverType;
  SmallVector<Type> inputTypes;
  SmallVector<Type> resultTypes;

  // An argument with a name, %a : !A, in a definition, or its type alone in
  // a declaration.
  const auto parseArg = [&](Type& type) -> ParseResult
  {
    OpAsmParser::Argument arg;
    const OptionalParseResult named = p.parseOptionalArgument(arg, /*allowType=*/true);
    if (named.has_value())
    {
      if (failed(*named))
      {
        return failure();
      }
    }
    else if (p.parseType(arg.type))
    {
      return failure();
    }
    type = arg.type;
    args.push_back(arg);
    return success();
  };

  if (succeeded(p.parseOptionalLSquare()))
  {
    Type type;
    if (parseArg(type) || p.parseRSquare())
    {
      return failure();
    }
    receiverType = type;
  }

  if (p.parseSymbolName(symbolNameAttr))
  {
    return failure();
  }

  if (p.parseCommaSeparatedList(
        OpAsmParser::Delimiter::Paren,
        [&]() -> ParseResult
        {
          Type type;
          if (parseArg(type))
          {
            return failure();
          }
          inputTypes.push_back(type);
          return success();
        }))
  {
    return failure();
  }

  // A definition names all of its arguments; a declaration none.
  const bool named = !args.empty() && !args.front().ssaName.name.empty();
  for (const auto& arg : args)
  {
    if (arg.ssaName.name.empty() == named)
    {
      return p.emitError(p.getCurrentLocation())
        << "function arguments must be all named or all unnamed";
    }
  }

  if (succeeded(p.parseOptionalArrow()))
  {
    if (succeeded(p.parseOptionalLParen()))
    {
      if (failed(p.parseOptionalRParen()) && (p.parseTypeList(resultTypes) || p.parseRParen()))
      {
        return failure();
      }
    }
    else
    {
      Type type;
      if (p.parseType(type))
      {
        return failure();
      }
      resultTypes.push_back(type);
    }
  }

  if (p.parseOptionalAttrDictWithKeyword(result.attributes))
  {
    return failure();
  }

  // The optional body.
  auto* body = result.addRegion();
  const llvm::SMLoc bodyLoc = p.getCurrentLocation();
  if (const OptionalParseResult parsed = p.parseOptionalRegion(*body, args, false); parsed.has_value())
  {
    if (failed(*parsed))
    {
      return failure();
    }
    if (body->empty())
    {
      return p.emitError(bodyLoc) << "expected non-empty function body";
    }
    if (!named && !args.empty())
    {
      return p.emitError(bodyLoc) << "a function with a body must name its arguments";
    }
  }

  const auto fnT = FunctionType::get(p.getContext(), inputTypes, resultTypes, receiverType);
  result.addAttribute(getFunctionTypeAttrName(result.name), mlir::TypeAttr::get(fnT));
  result.addAttribute(SymbolTable::getSymbolAttrName(), symbolNameAttr);
  return success();
}

void FuncOp::print(::mlir::OpAsmPrinter& p)
{
  const auto fnT = this->getFunctionType();
  const auto resultTypes = fnT.getResults();
  Region& body = this->getRegion();
  const bool hasBody = !body.empty();

  // The arguments of a definition are its entry block's: their names are
  // printed, and the body refers to them.
  unsigned argIndex = 0;
  const auto printArg = [&](Type type)
  {
    if (hasBody)
    {
      p.printRegionArgument(body.getArgument(argIndex));
    }
    else
    {
      p << type;
    }
    argIndex++;
  };

  p << " ";
  if (const auto receiver = fnT.getReceiver())
  {
    p << "[";
    printArg(receiver);
    p << "] ";
  }

  p.printSymbolName(this->getSymName());

  p << "(";
  for (size_t i = 0; i < fnT.getNumInputs(); i++)
  {
    if (i != 0)
    {
      p << ", ";
    }
    printArg(fnT.getInput(i));
  }
  p << ")";

  if (!resultTypes.empty())
  {
    p << " -> ";
    const bool wrapped =
      !llvm::hasSingleElement(resultTypes) || llvm::isa<FunctionType>(*resultTypes.begin());
    if (wrapped)
    {
      p << '(';
    }
    llvm::interleaveComma(resultTypes, p);
    if (wrapped)
    {
      p << ')';
    }
  }

  p.printOptionalAttrDictWithKeyword(
    this->getOperation()->getAttrs(),
    {getFunctionTypeAttrName(), SymbolTable::getSymbolAttrName()});

  if (hasBody)
  {
    p << ' ';
    p.printRegion(body, /*printEntryBlockArgs=*/false, /*printBlockTerminators=*/true);
  }
}

LogicalResult FuncOp::verify()
{
  return success();
}

::mlir::LogicalResult FuncOp::verifyBody()
{
  return success();
}

} // namespace mlir::go