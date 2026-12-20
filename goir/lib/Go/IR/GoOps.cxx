#include "Go/IR/GoOps.h"

#include <mlir/IR/OpImplementation.h>

#include "Go/IR/GoDialect.h"

namespace mlir::go
{

/// Return the type of the same shape (scalar, vector or tensor) containing i1.
static ::mlir::Type getI1SameShape(::mlir::Type type)
{
  auto i1Type = ::mlir::go::BooleanType::get(type.getContext());
  return i1Type;
}

ParseResult parseGEPIndices(
  OpAsmParser& parser,
  SmallVectorImpl<OpAsmParser::UnresolvedOperand>& dynamicIndices,
  DenseI32ArrayAttr& constIndicesAttr,
  DenseBoolArrayAttr& indexFlagsAttr)
{
  SmallVector<bool> indexFlags;
  SmallVector<int32_t> constantIndices;
  if (parser.parseCommaSeparatedList(
        [&]() -> ParseResult
        {
          int32_t constValue;
          OptionalParseResult parsedInteger = parser.parseOptionalInteger(constValue);
          if (parsedInteger.has_value())
          {
            if (failed(parsedInteger.value()))
            {
              return failure();
            }

            // The operand is a constant.
            constantIndices.push_back(constValue);
            indexFlags.push_back(false);
            return success();
          }

          // The operand is a value.
          indexFlags.push_back(true);
          return parser.parseOperand(dynamicIndices.emplace_back());
        }))
  {
    return failure();
  }

  indexFlagsAttr = DenseBoolArrayAttr::get(parser.getContext(), indexFlags);
  constIndicesAttr = DenseI32ArrayAttr::get(parser.getContext(), constantIndices);
  return success();
}

void printGEPIndices(
  OpAsmPrinter& printer,
  GetElementPointerOp gepOp,
  const OperandRange dynamicIndices,
  const DenseI32ArrayAttr constIndicesAttr,
  const DenseBoolArrayAttr indexFlagsAttr)
{
  size_t valuesIndex = 0;
  size_t constsIndex = 0;
  llvm::interleaveComma(
    indexFlagsAttr.asArrayRef(),
    printer,
    [&](const bool isValue)
    {
      if (isValue)
      {
        printer.printOperand(dynamicIndices[valuesIndex++]);
      } else
      {
        printer << constIndicesAttr[constsIndex++];
      }
    });
}

// An optional symbol, such as the callee of call_defer and call_go when they
// call a function by name. Only @ starts it: an optional attribute parser
// would read what follows a missing symbol, the ( of an argument list or the
// { of an attribute dictionary, as an attribute.
ParseResult parseOptionalSymbol(OpAsmParser& parser, FlatSymbolRefAttr& callee)
{
  StringAttr name;
  if (succeeded(parser.parseOptionalSymbolName(name)))
  {
    callee = FlatSymbolRefAttr::get(name);
  }
  return success();
}

void printOptionalSymbol(OpAsmPrinter& printer, Operation*, FlatSymbolRefAttr callee)
{
  if (callee)
  {
    printer.printAttributeWithoutType(callee);
  }
}

ParseResult parseOptionalSymbol(OpAsmParser& parser, StringAttr& name)
{
  (void)parser.parseOptionalSymbolName(name);
  return success();
}

void printOptionalSymbol(OpAsmPrinter& printer, Operation*, StringAttr name)
{
  if (name)
  {
    printer.printSymbolName(name.getValue());
  }
}

// A possibly empty, comma-separated list of operand types: a call without
// arguments prints : (). (parseTypeList needs at least one type.)
ParseResult parseOperandTypes(OpAsmParser& parser, SmallVectorImpl<Type>& types)
{
  Type type;
  const OptionalParseResult first = parser.parseOptionalType(type);
  if (!first.has_value())
  {
    return success();
  }
  if (failed(*first))
  {
    return failure();
  }
  types.push_back(type);
  while (succeeded(parser.parseOptionalComma()))
  {
    if (parser.parseType(type))
    {
      return failure();
    }
    types.push_back(type);
  }
  return success();
}

void printOperandTypes(OpAsmPrinter& printer, Operation*, TypeRange types)
{
  llvm::interleaveComma(types, printer);
}

} // namespace mlir::go

#define GET_OP_CLASSES

#include "Go/IR/GoOps.cpp.inc"
