#include "Go-c/mlir/Types.h"

#include <mlir/CAPI/IR.h>
#include <mlir/CAPI/Support.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/BuiltinDialect.h>
#include <mlir/IR/Types.h>

#include "Go/IR/GoTypes.h"
#include "Go/Util.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/Support/ErrorHandling.h>

MlirType mlirGoCreateUntypedType(MlirContext context, enum mlirGoBasicType basicType)
{
  auto _context = unwrap(context);
  mlir::go::UntypedBasicKind _basicType = {};
  switch (basicType)
  {
    case mlirGoBasicTypeComplex:
      _basicType = mlir::go::UntypedBasicKind::Complex;
      break;
    case mlirGoBasicTypeBoolean:
      _basicType = mlir::go::UntypedBasicKind::Boolean;
      break;
    case mlirGoBasicTypeFloat:
      _basicType = mlir::go::UntypedBasicKind::Float;
      break;
    case mlirGoBasicTypeInteger:
      _basicType = mlir::go::UntypedBasicKind::Integer;
      break;
    case mlirGoBasicTypeNil:
      _basicType = mlir::go::UntypedBasicKind::Nil;
      break;
    case mlirGoBasicTypeRune:
      _basicType = mlir::go::UntypedBasicKind::Rune;
      break;
    case mlirGoBasicTypeString:
      _basicType = mlir::go::UntypedBasicKind::String;
      break;
  }
  return wrap(mlir::go::UntypedType::get(_context, _basicType));
}

enum mlirGoBasicType mlirGoUntypedTypeGetHBasicKind(MlirType type)
{
  switch (const auto _type = mlir::cast<mlir::go::UntypedType>(unwrap(type));
          _type.getBasicKind().getValue())
  {
    case mlir::go::UntypedBasicKind::Complex:
      return mlirGoBasicType::mlirGoBasicTypeComplex;
    case mlir::go::UntypedBasicKind::Boolean:
      return mlirGoBasicType::mlirGoBasicTypeBoolean;
    case mlir::go::UntypedBasicKind::Float:
      return mlirGoBasicType::mlirGoBasicTypeFloat;
    case mlir::go::UntypedBasicKind::Integer:
      return mlirGoBasicType::mlirGoBasicTypeInteger;
    case mlir::go::UntypedBasicKind::Nil:
      return mlirGoBasicType::mlirGoBasicTypeNil;
    case mlir::go::UntypedBasicKind::Rune:
      return mlirGoBasicType::mlirGoBasicTypeRune;
    case mlir::go::UntypedBasicKind::String:
      return mlirGoBasicType::mlirGoBasicTypeString;
  }
  llvm_unreachable("unknown untyped basic kind");
}

MlirType mlirGoCreateNamedType(MlirType underlying, MlirStringRef name, MlirAttribute methods)
{
  const auto _underlying = unwrap(underlying);
  const auto ctx = _underlying.getContext();
  const auto _name = mlir::StringAttr::get(ctx, unwrap(name));
  const auto _methods = mlir::cast<mlir::ArrayAttr>(unwrap(methods));
  assert(llvm::all_of(_methods, llvm::IsaPred<mlir::FlatSymbolRefAttr>));
  return wrap(mlir::go::NamedType::get(ctx, _underlying, _name, _methods));
}

MlirType mlirGoGetUnderlyingType(MlirType type)
{
  const auto _type = unwrap(type);
  return wrap(mlir::go::underlyingType(_type));
}

MlirType mlirGoGetBaseType(MlirType type)
{
  const auto _type = unwrap(type);
  return wrap(mlir::go::baseType(_type));
}

bool mlirGoTypeIsAPointer(MlirType type)
{
  auto _type = unwrap(type);
  return mlir::go::isa<mlir::go::PointerType>(_type);
}

bool mlirGoTypeIsAInterface(MlirType type)
{
  auto _type = unwrap(type);
  return mlir::go::isa<mlir::go::InterfaceType>(_type);
}

MlirType mlirGoCreateArrayType(MlirType elementType, int length)
{
  auto _elementType = unwrap(elementType);
  return wrap(mlir::go::ArrayType::get(_elementType.getContext(), _elementType, length));
}

MlirType mlirGoCreateChanType(MlirType elementType, enum mlirGoChanDirection direction)
{
  ::mlir::go::ChanDirection dir = {};
  auto _elementType = unwrap(elementType);
  switch (direction)
  {
    case mlirGoChanDirection_SendRecv:
      dir = ::mlir::go::ChanDirection::SendRecv;
      break;
    case mlirGoChanDirection_SendOnly:
      dir = ::mlir::go::ChanDirection::SendOnly;
      break;
    case mlirGoChanDirection_RecvOnly:
      dir = ::mlir::go::ChanDirection::RecvOnly;
      break;
  }
  return wrap(mlir::go::ChanType::get(_elementType.getContext(), _elementType, dir));
}

MlirType mlirGoCreateInterfaceType(
  MlirContext context,
  int nMethodNames,
  MlirStringRef* methodNames,
  int nMethods,
  MlirType* methods)
{
  auto _context = unwrap(context);

  ::llvm::SmallVector<::mlir::StringRef> _methodNames;
  (void)unwrapList(nMethodNames, methodNames, _methodNames);

  ::llvm::SmallVector<::mlir::Type> _methods;
  (void)unwrapList(nMethods, methods, _methods);

  // Assert that all methods are functions
  assert(
    llvm::all_of(_methods, llvm::IsaPred<mlir::go::FunctionType>) && "type must be a function");

  // Assert that all methods have a corresponding name
  assert(_methodNames.size() == _methods.size());

  // Populate the method map
  mlir::go::detail::InterfaceTypeStorage::FunctionMap _methodsMap;
  for (int i = 0; i < nMethodNames; i++)
  {
    _methodsMap[_methodNames[i].str()] = mlir::cast<mlir::go::FunctionType>(_methods[i]);
  }

  // Return the interface type
  return wrap(mlir::go::InterfaceType::get(_context, _methodsMap));
}

MlirType mlirGoCreateNamedInterfaceType(MlirContext context, MlirStringRef name)
{
  auto _context = unwrap(context);
  auto _name = unwrap(name);

  assert(!_name.empty());
  return wrap(::mlir::go::InterfaceType::getNamed(_context, _name.str()));
}

void mlirGoSetNamedInterfaceMethods(
  MlirContext context,
  MlirType interface,
  int nMethodNames,
  MlirStringRef* methodNames,
  int nMethods,
  MlirType* methods)
{
  auto _interface = mlir::cast<mlir::go::InterfaceType>(unwrap(interface));

  ::llvm::SmallVector<::mlir::StringRef> _methodNames;
  (void)unwrapList(nMethodNames, methodNames, _methodNames);

  ::llvm::SmallVector<::mlir::Type> _methods;
  (void)unwrapList(nMethods, methods, _methods);

  // Assert that all methods are functions
  assert(
    llvm::all_of(_methods, llvm::IsaPred<mlir::go::FunctionType>) && "type must be a Go function");

  // Assert that all methods have a corresponding name
  assert(_methodNames.size() == _methods.size());

  // Populate the method map
  mlir::go::detail::InterfaceTypeStorage::FunctionMap _methodsMap;
  for (int i = 0; i < nMethodNames; i++)
  {
    _methodsMap[_methodNames[i].str()] = mlir::cast<mlir::go::FunctionType>(_methods[i]);
  }

  [[maybe_unused]] const auto result = _interface.setMethods(_methodsMap);
  assert(succeeded(result));
}

MlirType mlirGoCreateMapType(MlirType keyType, MlirType valueType)
{
  auto _keyType = unwrap(keyType);
  auto _valueType = unwrap(valueType);
  assert(
    (_keyType.getContext() == _valueType.getContext()) &&
    "key and value types must originate from the same context");

  return wrap(mlir::go::MapType::get(_keyType.getContext(), _keyType, _valueType));
}

MlirType mlirGoCreatePointerType(MlirType elementType)
{
  auto _elementType = unwrap(elementType);
  return wrap(mlir::go::PointerType::get(_elementType.getContext(), _elementType));
}

MlirType mlirGoPointerTypeGetElementType(MlirType type)
{
  const auto _type = mlir::cast<mlir::go::PointerType>(unwrap(type));
  if (const auto _elementType = _type.getElementType(); _elementType.has_value())
  {
    return wrap(*_elementType);
  }
  return wrap(mlir::Type());
}

MlirType mlirGoCreateUnsafePointerType(MlirContext context)
{
  const auto _context = unwrap(context);
  return wrap(mlir::go::PointerType::get(_context, {}));
}

MlirType mlirGoCreateDeferredPointerType(MlirContext context, MlirStringRef id)
{
  auto* ctx = unwrap(context);
  const auto _id = unwrap(id);
  return wrap(mlir::go::PointerType::getDeferred(ctx, _id));
}

void mlirGoSetPointerElementType(MlirType pointerType, MlirType elementType)
{
  auto ptr = mlir::cast<mlir::go::PointerType>(unwrap(pointerType));
  [[maybe_unused]] const auto result = ptr.setElementType(unwrap(elementType));
  assert(succeeded(result));
}

MlirType mlirGoCreateSliceType(MlirType elementType)
{
  auto _elementType = unwrap(elementType);
  return wrap(mlir::go::SliceType::get(_elementType.getContext(), _elementType));
}

MlirType mlirGoCreateStringType(MlirContext context)
{
  return wrap(::mlir::go::StringType::get(unwrap(context)));
}

MlirType mlirGoCreateBasicStructType(MlirContext context, int nFields, MlirType* fields)
{
  auto _context = unwrap(context);

  mlir::SmallVector<::mlir::Type> _fieldTypes;
  (void)unwrapList(nFields, fields, _fieldTypes);

  return wrap(mlir::go::GoStructType::getBasic(_context, _fieldTypes));
}

MlirType mlirGoCreateLiteralStructType(
  MlirContext context,
  int nNames,
  MlirAttribute* names,
  int nFields,
  MlirType* fields,
  int nTags,
  MlirAttribute* tags)
{
  auto _context = unwrap(context);

  mlir::SmallVector<mlir::StringAttr> _fieldNames;
  _fieldNames.reserve(nNames);

  mlir::SmallVector<mlir::StringAttr> _fieldTags;
  _fieldTags.reserve(nTags);

  mlir::SmallVector<::mlir::Attribute> tmp;

  // Unwrap field names.
  (void)unwrapList(nNames, names, tmp);
  for (auto attr : tmp)
  {
    if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr))
    {
      _fieldNames.push_back(strAttr);
    }
    else
    {
      assert(false && "unsupported attribute type");
    }
  }

  // Unwrap field tags.
  tmp.clear();
  (void)unwrapList(nTags, tags, tmp);
  for (auto attr : tmp)
  {
    if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr))
    {
      _fieldTags.push_back(strAttr);
    }
    else
    {
      assert(false && "unsupported attribute type");
    }
  }

  mlir::SmallVector<::mlir::Type> _fieldTypes;
  (void)unwrapList(nFields, fields, _fieldTypes);

  assert(_fieldNames.size() == _fieldTypes.size() && _fieldTags.size() == _fieldTypes.size());

  mlir::SmallVector<mlir::go::GoStructType::FieldTy> _fields;
  _fields.reserve(nFields);
  for (int i = 0; i < nFields; i++)
  {
    _fields.emplace_back(_fieldNames[i], _fieldTypes[i], _fieldTags[i]);
  }

  return wrap(mlir::go::GoStructType::getLiteral(_context, _fields));
}

MlirType mlirGoCreateNamedStructType(MlirContext context, MlirStringRef name)
{
  auto _name = unwrap(name);
  auto _context = unwrap(context);
  return wrap(mlir::go::GoStructType::get(_context, _name));
}

void mlirGoSetStructTypeBody(
  MlirType type,
  int nNames,
  MlirAttribute* names,
  int nFields,
  MlirType* fields,
  int nTags,
  MlirAttribute* tags)
{
  std::vector<mlir::Type> body;
  auto _type = unwrap(type);

  mlir::SmallVector<mlir::StringAttr> _fieldNames;
  _fieldNames.reserve(nNames);

  mlir::SmallVector<mlir::StringAttr> _fieldTags;
  _fieldTags.reserve(nTags);

  mlir::SmallVector<::mlir::Attribute> tmp;

  // Unwrap field names.
  (void)unwrapList(nNames, names, tmp);
  for (auto attr : tmp)
  {
    if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr))
    {
      _fieldNames.push_back(strAttr);
    }
    else
    {
      assert(false && "unsupported attribute type");
    }
  }

  // Unwrap field tags.
  tmp.clear();
  (void)unwrapList(nTags, tags, tmp);
  for (auto attr : tmp)
  {
    if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr))
    {
      _fieldTags.push_back(strAttr);
    }
    else
    {
      assert(false && "unsupported attribute type");
    }
  }

  mlir::SmallVector<::mlir::Type> _fieldTypes;
  (void)unwrapList(nFields, fields, _fieldTypes);

  assert(_fieldNames.size() == _fieldTypes.size() && _fieldTags.size() == _fieldTypes.size());

  mlir::SmallVector<mlir::go::GoStructType::FieldTy> _fields;
  _fieldNames.reserve(nFields);
  for (int i = 0; i < nFields; i++)
  {
    _fields.emplace_back(_fieldNames[i], _fieldTypes[i], _fieldTags[i]);
  }

  (void)mlir::dyn_cast<mlir::go::GoStructType>(_type).setFields(_fields);
}

MlirType mlirGoStructTypeGetFieldType(MlirType type, int index)
{
  auto _type = mlir::cast<mlir::go::GoStructType>(unwrap(type));
  return wrap(_type.getFieldType(index));
}

MlirType mlirGoCreateBooleanType(MlirContext ctx)
{
  auto _ctx = unwrap(ctx);
  return wrap(mlir::go::BooleanType::get(_ctx));
}

bool mlirGoTypeIsBoolean(MlirType type)
{
  return mlir::go::isa<mlir::go::BooleanType>(unwrap(type));
}

MlirType mlirGoCreateSignedIntType(MlirContext ctx, int width)
{
  auto _ctx = unwrap(ctx);
  if (width > 0)
  {
    return wrap(mlir::go::IntegerType::get(_ctx, mlir::go::IntegerType::Signed, width));
  }
  return wrap(mlir::go::IntegerType::get(_ctx, mlir::go::IntegerType::Signed));
}

MlirType mlirGoCreateUnsignedIntType(MlirContext ctx, int width)
{
  auto _ctx = unwrap(ctx);
  if (width > 0)
  {
    return wrap(mlir::go::IntegerType::get(_ctx, mlir::go::IntegerType::Unsigned, width));
  }
  return wrap(mlir::go::IntegerType::get(_ctx, mlir::go::IntegerType::Unsigned));
}

MlirType mlirGoCreateUintptrType(MlirContext ctx)
{
  auto _ctx = unwrap(ctx);
  return wrap(mlir::go::IntegerType::get(_ctx, mlir::go::IntegerType::Uintptr));
}

bool mlirGoTypeIsInteger(MlirType type)
{
  return mlir::TypeSwitch<mlir::Type, bool>(unwrap(type))
    .Case([&](mlir::go::IntegerType) { return true; })
    .Default([&](auto) { return false; });
}

bool mlirGoTypeIsUntyped(MlirType type)
{
  return mlir::go::isa<mlir::go::UntypedType>(unwrap(type));
}

bool mlirGoIntegerTypeIsSigned(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::IntegerType>(unwrap(type));
  return _type.isSigned();
}

bool mlirGoIntegerTypeIsUnsigned(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::IntegerType>(unwrap(type));
  return _type.isUnsigned();
}

bool mlirGoIntegerTypeIsUintptr(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::IntegerType>(unwrap(type));
  return _type.isUnsignedInteger();
}

int mlirGoIntegerTypeGetWidth(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::IntegerType>(unwrap(type));
  const auto width = _type.getWidth();
  if (width.has_value())
  {
    return *width;
  }
  return 0;
}

MlirType mlirGoCreateFunctionType(
  MlirContext ctx,
  MlirType receiver,
  int nInputs,
  MlirType* inputs,
  int nResults,
  MlirType* results)
{
  const auto _ctx = unwrap(ctx);
  std::optional<mlir::Type> _receiver;
  if (!mlirTypeIsNull(receiver))
  {
    _receiver = unwrap(receiver);
  }

  mlir::SmallVector<mlir::Type> _inputs;
  (void)unwrapList(nInputs, inputs, _inputs);

  mlir::SmallVector<mlir::Type> _results;
  (void)unwrapList(nResults, results, _results);

  return wrap(mlir::go::FunctionType::get(_ctx, _inputs, _results, _receiver));
}

bool mlirGoFunctionTypeHasReceiver(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  if (_type.getReceiver())
  {
    return true;
  }
  return false;
}

bool mlirGoTypeIsAFunctionType(MlirType type)
{
  const auto _type = unwrap(type);
  return mlir::go::isa<mlir::go::FunctionType>(_type);
}

MlirType mlirGoFunctionTypeGetReceiver(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  return wrap(_type.getReceiver());
}

int mlirGoFunctionTypeGetNumInputs(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  return _type.getNumInputs();
}

MlirType mlirGoFunctionTypeGetInput(MlirType type, int index)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  return wrap(_type.getInput(index));
}

int mlirGoFunctionTypeGetNumResults(MlirType type)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  return _type.getNumResults();
}

MlirType mlirGoFunctionTypeGetResult(MlirType type, int index)
{
  const auto _type = mlir::go::cast<mlir::go::FunctionType>(unwrap(type));
  return wrap(_type.getResult(index));
}
