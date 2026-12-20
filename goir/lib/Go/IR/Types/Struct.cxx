#include "Go/IR/Types/Struct.h"

#include <llvm/ADT/TypeSwitch.h>

#include <mlir/IR/OpImplementation.h>

#include <optional>
#include <string>

namespace mlir::go
{
GoStructType GoStructType::get(MLIRContext* context, IdTy id)
{
  assert(!id.empty() && "id must not be empty string");
  return Base::get(context, std::move(id), FieldsTy());
}

namespace
{
/// Returns fields with absent names and tags as empty strings rather than null
/// attributes: both mean "none", and one spelling keeps literal structs that
/// differ only in it the same type, and their printed form parseable back to it.
SmallVector<GoStructType::FieldTy> canonicalFields(MLIRContext* context, GoStructType::FieldsTy fields)
{
  const StringAttr empty = StringAttr::get(context, "");
  SmallVector<GoStructType::FieldTy> result;
  result.reserve(fields.size());
  for (const auto& [name, type, tags] : fields)
  {
    result.emplace_back(name ? name : empty, type, tags ? tags : empty);
  }
  return result;
}
} // namespace

GoStructType GoStructType::getBasic(MLIRContext* context, mlir::ArrayRef<Type> fieldTypes)
{
  SmallVector<FieldTy> fields;
  fields.reserve(fieldTypes.size());
  for (const Type& fieldType : fieldTypes)
  {
    fields.emplace_back(StringAttr(), fieldType, StringAttr());
  }
  return getLiteral(context, fields);
}

GoStructType GoStructType::getLiteral(MLIRContext* context, FieldsTy fields)
{
  return Base::get(context, IdTy(), canonicalFields(context, fields));
}

size_t GoStructType::getNumFields() const
{
  return this->getImpl()->m_fields.size();
}

Type GoStructType::getFieldType(size_t index) const
{
  const auto member = this->getImpl()->m_fields[index];
  return std::get<1>(member);
}

SmallVector<mlir::Type> GoStructType::getFieldTypes() const
{
  SmallVector<mlir::Type> fields;
  fields.reserve(this->getNumFields());
  for (auto field : this->getFields())
  {
    fields.push_back(std::get<1>(field));
  }
  return fields;
}

GoStructType::FieldsTy GoStructType::getFields() const
{
  return this->getImpl()->getFields();
}

LogicalResult GoStructType::setFields(FieldsTy members)
{
  return this->mutate(canonicalFields(this->getContext(), members));
}

GoStructType::IdTy GoStructType::getId() const
{
  return this->getImpl()->getId();
}

bool GoStructType::isLiteral() const
{
  return this->getImpl()->m_id.empty();
}

// The printed form is <"id" {("name" type "tags"), ...}> for a named struct
// and <{...}> for a literal one. The id, names and tags are escaped strings,
// left out when empty: Go package paths, and the control bytes that encode
// embedded and unexported fields in tags, are not keywords. A named struct
// referenced from inside its own body prints as <"id">.
mlir::Type GoStructType::parse(mlir::AsmParser& p)
{
  MLIRContext* context = p.getContext();
  if (p.parseLess().failed())
  {
    return {};
  }

  // A named struct: reading its body completes it. The cyclic parse guard
  // lives until the body has been read.
  GoStructType named;
  std::optional<FailureOr<AsmParser::CyclicParseReset>> cyclicParse;
  const llvm::SMLoc idLoc = p.getCurrentLocation();
  if (std::string id; p.parseOptionalString(&id).succeeded())
  {
    if (id.empty())
    {
      p.emitError(idLoc) << "struct identifier must not be empty";
      return {};
    }
    named = GoStructType::get(context, id);
    cyclicParse.emplace(p.tryStartCyclicParse(named));
    if (failed(*cyclicParse) || p.parseOptionalGreater().succeeded())
    {
      // A reference to the struct, from inside its own body or without one.
      if (failed(*cyclicParse) && p.parseGreater().failed())
      {
        return {};
      }
      return named;
    }
  }

  SmallVector<FieldTy> fields;
  const llvm::SMLoc bodyLoc = p.getCurrentLocation();
  if (p.parseCommaSeparatedList(
         AsmParser::Delimiter::Braces,
         [&]() -> ParseResult
         {
           std::string name;
           std::string tags;
           Type type;
           if (p.parseLParen().failed())
           {
             return failure();
           }
           (void)p.parseOptionalString(&name);
           if (p.parseType(type).failed())
           {
             return failure();
           }
           (void)p.parseOptionalString(&tags);
           if (p.parseRParen().failed())
           {
             return failure();
           }
           fields.emplace_back(StringAttr::get(context, name), type, StringAttr::get(context, tags));
           return success();
         })
        .failed() ||
      p.parseGreater().failed())
  {
    return {};
  }

  if (!named)
  {
    return GoStructType::getLiteral(context, fields);
  }

  // The body of a named struct is printed wherever the struct is used, so
  // all but its first reading find it complete already.
  if (named.getImpl()->m_complete)
  {
    if (named.getFields() != ArrayRef<FieldTy>(fields))
    {
      p.emitError(bodyLoc) << "struct " << named.getId() << " redefined with a different body";
      return {};
    }
    return named;
  }
  if (named.setFields(fields).failed())
  {
    p.emitError(bodyLoc) << "failed to complete struct " << named.getId();
    return {};
  }
  return named;
}

void GoStructType::print(mlir::AsmPrinter& p) const
{
  const auto id = this->getId();
  const auto members = this->getFields();
  auto cyclicPrint = p.tryStartCyclicPrint(*this);

  p << "<";
  if (!id.empty())
  {
    p.printString(id);
  }

  // Print the members, unless this is a reference from inside them.
  if (succeeded(cyclicPrint))
  {
    if (!id.empty())
    {
      p << " ";
    }
    p << "{";
    for (size_t i = 0; i < members.size(); i++)
    {
      const auto& [name, type, tags] = members[i];
      if (i != 0)
      {
        p << ", ";
      }
      p << "(";
      if (name && !name.getValue().empty())
      {
        p.printString(name.getValue());
        p << " ";
      }
      p << type;
      if (tags && !tags.getValue().empty())
      {
        p << " ";
        p.printString(tags.getValue());
      }
      p << ")";
    }
    p << "}";
  }
  p << ">";
}

llvm::TypeSize GoStructType::getTypeSize(
  const mlir::DataLayout& dataLayout,
  mlir::DataLayoutEntryListRef params) const
{
  assert(this->getImpl()->m_complete && "struct type must be complete");

  unsigned size = 0;
  llvm::Align alignment;
  for (size_t i = 0; i < this->getNumFields(); i++)
  {
    const auto memberType = this->getFieldType(i);
    const auto memberTypeAlignment = dataLayout.getTypeABIAlignment(memberType);
    const llvm::Align memberAlignment(memberTypeAlignment);

    if (!llvm::isAligned(memberAlignment, size))
    {
      // Account for padding of this member.
      size = llvm::alignTo(size, memberAlignment);
    }

    // Track the maximum alignment for this struct type.
    alignment = std::max(memberAlignment, alignment);

    // Add the size of the member to the overall struct size value.
    const auto memberSize = dataLayout.getTypeSize(memberType).getFixedValue();
    size += memberSize;
  }

  // Account for padding at the end of the struct.
  if (!llvm::isAligned(alignment, size))
  {
    size = llvm::alignTo(size, alignment);
  }

  return llvm::TypeSize::getFixed(size);
}

llvm::TypeSize GoStructType::getTypeSizeInBits(
  const DataLayout& dataLayout,
  DataLayoutEntryListRef params) const
{
  return this->getTypeSize(dataLayout, params) * 8;
}

uint64_t GoStructType::getABIAlignment(const DataLayout& dataLayout, DataLayoutEntryListRef params)
  const
{
  assert(this->getImpl()->m_complete && "struct type must be complete");

  llvm::Align alignment;
  for (size_t i = 0; i < this->getNumFields(); i++)
  {
    const auto memberType = this->getFieldType(i);
    const llvm::Align memberAlignment(dataLayout.getTypeABIAlignment(memberType));
    alignment = std::max(memberAlignment, alignment);
  }
  return alignment.value();
}

uint64_t GoStructType::getPreferredAlignment(
  const DataLayout& dataLayout,
  DataLayoutEntryListRef params) const
{
  return this->getABIAlignment(dataLayout, params);
}

uint64_t GoStructType::getFieldOffset(const DataLayout& dataLayout, unsigned idx) const
{
  assert(this->getImpl()->m_complete && "struct type must be complete");
  assert(idx < this->getNumFields() && "index out of bounds");

  // Fast path.
  if (idx == 0)
  {
    return 0;
  }

  unsigned offset = 0;
  for (size_t i = 0; i < idx; i++)
  {
    const auto memberType = this->getFieldType(i);
    const llvm::Align memberAlignment(dataLayout.getTypeABIAlignment(memberType));
    if (!llvm::isAligned(memberAlignment, offset))
    {
      // Account for padding of this member.
      offset = llvm::alignTo(offset, memberAlignment);
    }

    // Add the size of the member to the offset value.
    offset += dataLayout.getTypeSize(memberType);
  }

  // Apply final alignment.
  const auto fieldT = this->getFieldType(idx);
  const llvm::Align fieldAlignment(dataLayout.getTypeABIAlignment(fieldT));
  offset = llvm::alignTo(offset, fieldAlignment);
  return offset;
}
} // namespace mlir::go

MLIR_DEFINE_EXPLICIT_TYPE_ID(::mlir::go::GoStructType)
