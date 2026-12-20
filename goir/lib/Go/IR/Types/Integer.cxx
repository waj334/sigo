#include <Go/IR/GoTypes.h>
#include <mlir/IR/OpImplementation.h>

namespace mlir::go
{

// NOTE: the get methods are in GoDialect.cxx since those can't compile here without including the
//       implementation.

IntegerType IntegerType::fromKeyword(MLIRContext* context, StringRef keyword)
{
  if (keyword == "uiptr")
  {
    return get(context, SignednessSemantics::Uintptr);
  }

  SignednessSemantics semantics;
  if (keyword.consume_front("si"))
  {
    semantics = SignednessSemantics::Signed;
  }
  else if (keyword.consume_front("ui"))
  {
    semantics = SignednessSemantics::Unsigned;
  }
  else
  {
    return {};
  }

  // No width: the target's int or uint.
  if (keyword.empty())
  {
    return get(context, semantics);
  }
  unsigned width;
  if (keyword.getAsInteger(10, width) || width == 0)
  {
    return {};
  }
  return get(context, semantics, width);
}

// The type prints as the single keyword fromKeyword reads; this reads it after
// the integer mnemonic: !go.integer<si32>.
mlir::Type IntegerType::parse(::mlir::AsmParser& p)
{
  StringRef keyword;
  const llvm::SMLoc loc = p.getCurrentLocation();
  if (p.parseLess() || p.parseKeyword(&keyword))
  {
    return {};
  }
  const IntegerType type = fromKeyword(p.getContext(), keyword);
  if (!type)
  {
    p.emitError(loc) << "unknown integer type `" << keyword << "`";
    return {};
  }
  if (p.parseGreater())
  {
    return {};
  }
  return type;
}

void IntegerType::print(::mlir::AsmPrinter& p) const
{
  switch (this->getSignedness())
  {
    case SignednessSemantics::Signed:
      p << "si";
      break;
    case SignednessSemantics::Unsigned:
      p << "ui";
      break;
    case SignednessSemantics::Uintptr:
      p << "uiptr";
      return;
  }

  if (auto width = this->getWidth())
  {
    p << *width;
  }
}

LogicalResult IntegerType::verify(
  ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
  SignednessSemantics signedness,
  std::optional<unsigned> width)
{
  if (signedness == SignednessSemantics::Uintptr && width.has_value())
  {
    return emitError() << "Uintptr must not specify any width";
  }
  return success();
}

} // namespace mlir::go