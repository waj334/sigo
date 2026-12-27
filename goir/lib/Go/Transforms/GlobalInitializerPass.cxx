#include <algorithm>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Pass/Pass.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSwitch.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_GLOBALINITIALIZERPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// ---------------------------------------------------------------------------
// Unused global elimination
//
// Every Go package-level variable with an initializer becomes a `_ctor`
// function that __go_pkg_init calls unconditionally, so the linker can never
// drop it, or anything it references, even when no code reads the variable.
// Package unicode is the extreme case: ~530 RangeTable constructors (over
// 200 KB of code on Cortex-M) kept alive by the Categories/Scripts/... maps,
// in programs that only call IsUpper.
//
// Go itself drops such initializers. Here a global is removed before its
// constructor is created when
//   1. nothing that is kept refers to it (functions are always kept, since
//      their reachability is only known after lowering), and
//   2. its initializer has no side effects: it only builds a value from
//      constants, other globals and memory it allocates itself.
// Removing one global can leave the globals its initializer referenced
// unused too, so liveness is computed as reachability from the kept
// operations.
// ---------------------------------------------------------------------------

// Operations an initializer may contain and still be free of side effects.
// go.store, go.load and go.check.nilPtr are further restricted by
// isInitializerLocalAddress, and go.make.slice by its constant operands.
bool isPureInitializerOpName(llvm::StringRef name)
{
  return llvm::StringSwitch<bool>(name)
    .Cases({ "go.constant", "go.literal", "go.zero", "go.yield" }, true)
    .Cases({ "go.insert", "go.extract", "go.bitcast", "go.inttoptr", "go.ptrtoint", "go.zext", "go.itrunc" }, true)
    .Cases({ "go.addressOf", "go.load", "go.store", "go.check.nilPtr" }, true)
    .Cases({ "go.alloca", "go.make.slice", "go.make.map", "go.make.interface" }, true)
    .Cases({ "go.slice.addr", "go.map.addr" }, true)
    .Default(false);
}

bool isDefinedBy(Value value, llvm::StringRef opName, Block* block)
{
  Operation* def = value.getDefiningOp();
  return def && def->getBlock() == block && def->getName().getStringRef() == opName;
}

// Constants are go.constant when emitted and go.literal after GlobalConstantsPass.
bool isConstantIn(Value value, Block* block)
{
  return isDefinedBy(value, "go.constant", block) || isDefinedBy(value, "go.literal", block);
}

// Reports whether addr is the address of memory the initializer itself
// allocated, or, when reading, of a global (never nil). Accessing it can then
// neither fault nor change state outside the value being built.
bool isInitializerLocalAddress(Value addr, Block* block, bool forWrite)
{
  Operation* def = addr.getDefiningOp();
  if (!def)
    return false;
  llvm::StringRef name = def->getName().getStringRef();
  if (name == "go.addressOf")
    return !forWrite;
  if (def->getBlock() != block)
    return false;
  if (name == "go.alloca")
    return true;
  if (name == "go.slice.addr")
  {
    // Element of a slice made here, at a constant index (slice literal).
    return def->getNumOperands() == 2 && isDefinedBy(def->getOperand(0), "go.make.slice", block) &&
      isConstantIn(def->getOperand(1), block);
  }
  if (name == "go.map.addr")
  {
    // Element of a map made here (map literal).
    return def->getNumOperands() >= 1 && isDefinedBy(def->getOperand(0), "go.make.map", block);
  }
  return false;
}

bool hasSideEffectFreeInitializer(GlobalOp globalOp)
{
  Block* block = globalOp.getInitializerBlock();
  if (!block || !globalOp.getInitializerRegion().hasOneBlock())
    return false;

  for (Operation& op : *block)
  {
    llvm::StringRef name = op.getName().getStringRef();
    if (!isPureInitializerOpName(name))
      return false;
    // go.constant keeps composite values in a region; nothing else may nest.
    if (op.getNumRegions() != 0 && name != "go.constant")
      return false;

    if (name == "go.store")
    {
      // go.store %value into %addr
      if (op.getNumOperands() != 2 || !isInitializerLocalAddress(op.getOperand(1), block, /*forWrite=*/true))
        return false;
    }
    else if (name == "go.load" || name == "go.check.nilPtr")
    {
      if (op.getNumOperands() != 1 || !isInitializerLocalAddress(op.getOperand(0), block, /*forWrite=*/false))
        return false;
    }
    else if (name == "go.make.map")
    {
      // Inserting an interface key hashes its dynamic value, which panics
      // for an uncomparable one ([]T, map, func), so keep such literals.
      auto mapType = dyn_cast<MapType>(baseType(op.getResult(0).getType()));
      if (!mapType || isa<InterfaceType>(baseType(mapType.getKeyType())))
        return false;
    }
    else if (name == "go.make.slice")
    {
      // Constant length and capacity cannot panic (slice literal).
      for (Value operand : op.getOperands())
        if (!isConstantIn(operand, block))
          return false;
    }
  }
  return true;
}

// Globals that must stay even when no Go code refers to them.
bool isRootGlobal(GlobalOp globalOp)
{
  llvm::StringRef name = globalOp.getSymName();
  return globalOp->hasAttr("go.exported")  // //sigo:export
    || globalOp.getSection().has_value()   // //sigo:section
    || !name.contains('.')                 // linkname to a C/assembly-visible name
    || name.starts_with("runtime.");       // lowering may refer to runtime state
}

// ---------------------------------------------------------------------------
// Static slice and pointer literals
//
// An initializer builds a slice literal on the heap, element by element
// (go.make.slice, then go.slice.addr, go.check.nilPtr and go.store for each
// element), and &T{...} with go.alloca heap and one go.store. As a
// constructor that is about 20 bytes of code per element, besides the heap
// copy: strconv's isPrint tables took 25 KB of code for 3.6 KB of data.
//
// When every element is a static value, the backing array (or the T) becomes
// a private global of its own with a static initializer, and the literal its
// address: go.slice.ofArray of it, or go.addressOf. That global stays
// writable, as Go code may write through the slice or pointer (the GC scans
// .data for roots). A load of an unwritten global whose initializer is
// static is replaced by that initializer's value, so tables of tables
// (unicode's) become static too. An initializer left side-effect free gets
// no constructor, and if nothing writes its global, the global is constant.
// ---------------------------------------------------------------------------

// Reports whether value can be part of a global's static initializer.
bool isStaticValue(Value value, Block* block)
{
  Operation* def = value.getDefiningOp();
  if (!def || def->getBlock() != block)
    return false;
  if (isa<LiteralOp, ZeroOp, AddressOfOp>(def))
    return true;
  if (auto constant = dyn_cast<ConstantOp>(def))
    return go::isa<StringType>(constant.getType());
  if (isa<BitcastOp, IntToPtrOp, SliceOfArrayOp, ChanOfStateOp>(def))
    return isStaticValue(def->getOperand(0), block);
  if (auto insert = dyn_cast<InsertOp>(def))
    return isStaticValue(insert.getAggregate(), block) && isStaticValue(insert.getValue(), block);
  return false;
}

// Clones the operations computing static value into the builder's block.
Value cloneStaticValue(Value value, OpBuilder& builder, IRMapping& mapping)
{
  if (Value mapped = mapping.lookupOrNull(value))
    return mapped;
  Operation* def = value.getDefiningOp();
  for (Value operand : def->getOperands())
    cloneStaticValue(operand, builder, mapping);
  builder.clone(*def, mapping);
  return mapping.lookup(value);
}

std::optional<int64_t> literalInt(Value value)
{
  auto literal = value.getDefiningOp<LiteralOp>();
  if (!literal)
    return std::nullopt;
  auto attr = dyn_cast<IntegerAttr>(literal.getValue());
  if (!attr)
    return std::nullopt;
  return attr.getValue().getSExtValue();
}

// Reports whether every use of value in its block, other than the ops in
// building (which fill it in), comes after all of them.
bool usedOnlyAfter(Value value, ArrayRef<Operation*> building)
{
  Block* block = value.getParentBlock();
  for (Operation* user : value.getUsers())
  {
    if (llvm::is_contained(building, user))
      continue;
    if (user->getBlock() != block)
      return false;
    for (Operation* op : building)
      if (!op->isBeforeInBlock(user))
        return false;
  }
  return true;
}

class StaticLiterals
{
public:
  StaticLiterals(ModuleOp module, const mlir::go::LLVMTypeConverter& converter)
    : module(module), converter(converter), symbols(module)
  {
  }

  void run()
  {
    bool changed = true;
    while (changed)
    {
      changed = false;
      for (GlobalOp globalOp : llvm::to_vector(module.getOps<GlobalOp>()))
      {
        if (!canRewrite(globalOp))
          continue;
        // The rewrites erase the ops that fill a literal in, never another
        // candidate: collect those first.
        SmallVector<Operation*> candidates;
        for (Operation& op : *globalOp.getInitializerBlock())
          if (isa<LoadOp, MakeSliceOp, AllocaOp, BuiltInCallOp>(op))
            candidates.push_back(&op);
        for (Operation* op : candidates)
        {
          bool rewritten = false;
          if (auto load = dyn_cast<LoadOp>(op))
            rewritten = foldLoad(load);
          else if (auto makeSlice = dyn_cast<MakeSliceOp>(op))
            rewritten = staticizeSlice(globalOp, makeSlice);
          else if (auto alloca = dyn_cast<AllocaOp>(op))
            rewritten = staticizeAlloca(globalOp, alloca);
          else if (auto builtIn = dyn_cast<BuiltInCallOp>(op))
            rewritten = staticizeMakeBuiltIn(globalOp, builtIn);
          if (rewritten)
          {
            changed = true;
            rewrittenGlobals.insert(globalOp);
          }
        }
      }
    }

    // A global nothing writes, with a static initializer now, is constant;
    // not a root global, which lowering, assembly or C may still write.
    for (GlobalOp globalOp : rewrittenGlobals)
    {
      if (globalOp->hasAttr("go.unwritten") && !isRootGlobal(globalOp) &&
          succeeded(globalOp.hasValidInitializer()))
        globalOp->setAttr("go.immutable", UnitAttr::get(module.getContext()));
    }
  }

private:
  static bool canRewrite(GlobalOp globalOp)
  {
    // A global in a section of its own (//sigo:section) keeps its constructor.
    return globalOp.getInitializerBlock() && globalOp.getInitializerRegion().hasOneBlock() &&
      !globalOp.getSection().has_value();
  }

  // load(addressOf @g) of an unwritten global with a static initializer:
  // that initializer's value.
  bool foldLoad(LoadOp load)
  {
    Block* block = load->getBlock();
    auto addressOf = load.getOperand().getDefiningOp<AddressOfOp>();
    if (!addressOf)
      return false;
    auto referenced = symbols.lookup<GlobalOp>(addressOf.getSymbol());
    if (!referenced || !referenced->hasAttr("go.unwritten") ||
        referenced->hasAttr("go.exported") || isRootGlobal(referenced) || !canRewrite(referenced) ||
        referenced.getInitializerBlock() == block)
      return false;
    Block* referencedBlock = referenced.getInitializerBlock();
    auto yield = dyn_cast<YieldOp>(referencedBlock->getTerminator());
    if (!yield || !isStaticValue(yield.getInitializerValue(), referencedBlock))
      return false;

    OpBuilder builder(load);
    IRMapping mapping;
    load.getResult().replaceAllUsesWith(
      cloneStaticValue(yield.getInitializerValue(), builder, mapping));
    load.erase();
    if (addressOf->use_empty())
      addressOf.erase();
    return true;
  }

  // A slice literal whose elements are all static: a global array.
  bool staticizeSlice(GlobalOp globalOp, MakeSliceOp makeSlice)
  {
    Block* block = makeSlice->getBlock();
    std::optional<int64_t> length;
    for (Value operand : makeSlice->getOperands())
    {
      std::optional<int64_t> n = literalInt(operand);
      if (!n || *n < 0 || (length && *n != *length))
        return false;
      length = n;
    }
    if (!length)
      return false;

    auto sliceType = go::dyn_cast<SliceType>(makeSlice.getType());
    if (!sliceType)
      return false;
    Type elementType = sliceType.getElementType();

    // Each element is stored once, at a constant index, through an address
    // that nothing else uses.
    SmallVector<Value> elements(*length);
    SmallVector<Operation*> building;
    for (Operation* user : makeSlice->getUsers())
    {
      auto addr = dyn_cast<SliceAddrOp>(user);
      if (!addr || addr.getSlice() != makeSlice.getResult())
        continue;
      std::optional<int64_t> index = literalInt(addr.getIndex());
      if (!index || *index < 0 || *index >= *length || addr->getBlock() != block)
        return false;
      for (Operation* addrUser : addr->getUsers())
      {
        if (isa<NilPointerCheckOp>(addrUser))
        {
          building.push_back(addrUser);
          continue;
        }
        auto store = dyn_cast<StoreOp>(addrUser);
        if (!store || store.getAddr() != addr.getResult() || store.getValue() == addr.getResult() ||
            elements[*index] || !isStaticValue(store.getValue(), block))
          return false;
        elements[*index] = store.getValue();
        building.push_back(store);
      }
      building.push_back(addr);
    }
    if (!usedOnlyAfter(makeSlice.getResult(), building))
      return false;

    auto arrayType = ArrayType::get(module.getContext(), elementType, *length);
    std::string name = createGlobal(globalOp, makeSlice.getLoc(), arrayType, elementType, elements);

    OpBuilder builder(makeSlice);
    Value addr = AddressOfOp::create(
      builder, makeSlice.getLoc(), PointerType::get(module.getContext(), arrayType), name);
    Value slice =
      SliceOfArrayOp::create(builder, makeSlice.getLoc(), makeSlice.getType(), addr, IntegerAttr());
    eraseBuilding(building);
    makeSlice.getResult().replaceAllUsesWith(slice);
    makeSlice.erase();
    return true;
  }

  // Package-level `make([]T, len[, cap])` or `make(chan T[, cap])` with
  // constant bounds: back with a zero-initialized writable `.bss` global so
  // startup needs no constructor and no heap allocation.
  bool staticizeMakeBuiltIn(GlobalOp globalOp, BuiltInCallOp builtIn)
  {
    if (builtIn.getCallee() != "make" || builtIn.getNumResults() != 1)
      return false;

    const Type resType = builtIn.getResult(0).getType();
    if (auto sliceType = go::dyn_cast<SliceType>(baseType(resType)))
      return staticizeMakeSlice(globalOp, builtIn, sliceType);
    if (auto chanType = go::dyn_cast<ChanType>(baseType(resType)))
      return staticizeMakeChan(globalOp, builtIn, chanType);
    return false;
  }

  bool staticizeMakeSlice(GlobalOp globalOp, BuiltInCallOp builtIn, SliceType sliceType)
  {
    std::optional<int64_t> lenOpt;
    std::optional<int64_t> capOpt;
    if (builtIn.getNumOperands() == 1)
    {
      lenOpt = literalInt(builtIn.getOperand(0));
      capOpt = lenOpt;
    }
    else if (builtIn.getNumOperands() == 2)
    {
      lenOpt = literalInt(builtIn.getOperand(0));
      capOpt = literalInt(builtIn.getOperand(1));
    }
    if (!lenOpt || !capOpt || *lenOpt < 0 || *capOpt <= 0 || *lenOpt > *capOpt)
      return false;

    const Type elementType = sliceType.getElementType();
    const auto& dataLayout = converter.getMLIRDataLayout();
    const auto elemSz = dataLayout.getTypeSize(converter.convertType(elementType));
    if (elemSz.isScalable() || elemSz.getFixedValue() == 0)
      return false;

    constexpr uint64_t kMaxStaticBytes = 16ULL * 1024ULL * 1024ULL;
    const uint64_t elemBytes = elemSz.getFixedValue();
    if (static_cast<uint64_t>(*capOpt) > kMaxStaticBytes / elemBytes)
      return false;

    auto arrayType = ArrayType::get(module.getContext(), elementType, *capOpt);
    const int64_t align =
      static_cast<int64_t>(dataLayout.getTypeABIAlignment(converter.convertType(elementType)));
    std::string name = createZeroGlobal(globalOp, builtIn.getLoc(), arrayType, "$lit", align);

    OpBuilder builder(builtIn);
    Value addr = AddressOfOp::create(
      builder, builtIn.getLoc(), PointerType::get(module.getContext(), arrayType), name);
    auto lenAttr = (*lenOpt != *capOpt) ? builder.getI64IntegerAttr(*lenOpt) : IntegerAttr();
    Value slice =
      SliceOfArrayOp::create(builder, builtIn.getLoc(), builtIn.getResult(0).getType(), addr, lenAttr);
    builtIn.getResult(0).replaceAllUsesWith(slice);
    builtIn.erase();
    return true;
  }

  bool staticizeMakeChan(GlobalOp globalOp, BuiltInCallOp builtIn, ChanType chanType)
  {
    int64_t cap = 0;
    if (builtIn.getNumOperands() == 1)
    {
      std::optional<int64_t> capOpt = literalInt(builtIn.getOperand(0));
      if (!capOpt || *capOpt < 0)
        return false;
      cap = *capOpt;
    }
    else if (builtIn.getNumOperands() != 0)
    {
      return false;
    }

    auto chanStructType = go::dyn_cast<GoStructType>(baseType(converter.lookupRuntimeType("chan")));
    if (!chanStructType || chanStructType.getNumFields() < 3)
      return false;
    auto statePtrType = go::dyn_cast<PointerType>(chanStructType.getFieldType(2));
    if (!statePtrType || !statePtrType.getElementType())
      return false;

    const auto& dataLayout = converter.getMLIRDataLayout();
    const Type chanStateLLVMType = converter.convertType(*statePtrType.getElementType());
    const auto chanStateSz = dataLayout.getTypeSize(chanStateLLVMType);
    if (chanStateSz.isScalable())
      return false;
    const uint64_t chanStateSize = chanStateSz.getFixedValue();
    // Must match chanStateBufOffset = (unsafe.Sizeof(_chanState{}) + 7) &^ 7 in src/runtime/chan.go.
    const uint64_t chanStateBufOffset = (chanStateSize + 7ULL) & ~7ULL;

    const auto elemSz = dataLayout.getTypeSize(converter.convertType(chanType.getElementType()));
    if (elemSz.isScalable())
      return false;
    const uint64_t elemSize = elemSz.getFixedValue();

    constexpr uint64_t kMaxStaticChanBytes = 16ULL * 1024ULL * 1024ULL;
    uint64_t bufSize = 0;
    if (elemSize > 0)
    {
      const uint64_t slots = (cap == 0) ? 1ULL : static_cast<uint64_t>(cap);
      if (slots > (kMaxStaticChanBytes - chanStateBufOffset) / elemSize)
        return false;
      bufSize = slots * elemSize;
    }
    const uint64_t totalBytes = (bufSize == 0) ? chanStateSize : (chanStateBufOffset + bufSize);

    auto byteType = IntegerType::get(module.getContext(), IntegerType::Unsigned, 8);
    auto bufArrayType = ArrayType::get(module.getContext(), byteType, static_cast<int64_t>(totalBytes));
    const int64_t align = std::max<int64_t>(
      8, static_cast<int64_t>(dataLayout.getTypeABIAlignment(chanStateLLVMType)));
    std::string name = createZeroGlobal(globalOp, builtIn.getLoc(), bufArrayType, "$chanstate", align);

    OpBuilder builder(builtIn);
    Value stateAddr = AddressOfOp::create(
      builder, builtIn.getLoc(), PointerType::get(module.getContext(), bufArrayType), name);
    Value chanVal = ChanOfStateOp::create(
      builder,
      builtIn.getLoc(),
      builtIn.getResult(0).getType(),
      stateAddr,
      builder.getI64IntegerAttr(cap));
    builtIn.getResult(0).replaceAllUsesWith(chanVal);
    builtIn.erase();
    return true;
  }

  std::string createZeroGlobal(
    GlobalOp owner,
    Location loc,
    Type type,
    StringRef suffix,
    int64_t align)
  {
    MLIRContext* context = module.getContext();
    std::string base = owner.getSymName().str() + suffix.str();
    std::string name = base;
    for (unsigned n = 1; symbols.lookup(name); ++n)
      name = base + std::to_string(n);

    OpBuilder builder(owner);
    auto globalOp = GlobalOp::create(
      builder,
      loc,
      TypeAttr::get(type),
      builder.getStringAttr(name),
      StringAttr(),
      builder.getI64IntegerAttr(align));
    globalOp->setAttr("llvm.linkage", LLVM::LinkageAttr::get(context, LLVM::Linkage::Internal));
    symbols.insert(globalOp);

    Block* init = builder.createBlock(&globalOp.getInitializerRegion());
    builder.setInsertionPointToStart(init);
    Value zero = ZeroOp::create(builder, loc, type);
    YieldOp::create(builder, loc, zero);
    return name;
  }

  // &T{...} with a static value: a global T.
  bool staticizeAlloca(GlobalOp globalOp, AllocaOp alloca)
  {
    if (!alloca.getHeap() || alloca.getNumElements() != 1)
      return false;
    Block* block = alloca->getBlock();
    Value value;
    SmallVector<Operation*> building;
    for (Operation* user : alloca->getUsers())
    {
      if (isa<NilPointerCheckOp>(user))
      {
        building.push_back(user);
        continue;
      }
      auto store = dyn_cast<StoreOp>(user);
      if (!store || store.getAddr() != alloca.getResult())
        continue; // the pointer itself, used after the store (checked below)
      if (value || store.getValue() == alloca.getResult() || !isStaticValue(store.getValue(), block))
        return false;
      value = store.getValue();
      building.push_back(store);
    }
    if (!value || !usedOnlyAfter(alloca.getResult(), building))
      return false;
    // Any other use reads or writes the T in place (a field's address, a
    // load): keep the heap object.
    for (Operation* user : alloca->getUsers())
    {
      if (llvm::is_contained(building, user))
        continue;
      if (isa<LoadOp, GetElementPointerOp, NilPointerCheckOp>(user))
        return false;
      if (auto store = dyn_cast<StoreOp>(user); store && store.getAddr() == alloca.getResult())
        return false;
    }

    Type type = alloca.getElement();
    std::string name = createGlobal(globalOp, alloca.getLoc(), type, Type(), { value });

    OpBuilder builder(alloca);
    Value addr = AddressOfOp::create(builder, alloca.getLoc(), alloca.getType(), name);
    eraseBuilding(building);
    alloca.getResult().replaceAllUsesWith(addr);
    alloca.erase();
    return true;
  }

  // Creates a private global of type, before owner, initialized with values:
  // the elements of an array when elementType is set, else the whole value.
  // Returns its name.
  std::string createGlobal(
    GlobalOp owner,
    Location loc,
    Type type,
    Type elementType,
    ArrayRef<Value> values)
  {
    MLIRContext* context = module.getContext();
    std::string base = owner.getSymName().str() + "$lit";
    std::string name = base;
    for (unsigned n = 1; symbols.lookup(name); ++n)
      name = base + std::to_string(n);

    OpBuilder builder(owner);
    const auto& dataLayout = converter.getMLIRDataLayout();
    auto globalOp = GlobalOp::create(
      builder,
      loc,
      TypeAttr::get(type),
      builder.getStringAttr(name),
      StringAttr(),
      builder.getI64IntegerAttr(static_cast<int64_t>(
        dataLayout.getTypeABIAlignment(converter.convertType(elementType ? elementType : type)))));
    // Internal, not private: the ELF keeps a symbol for the debugger.
    globalOp->setAttr("llvm.linkage", LLVM::LinkageAttr::get(context, LLVM::Linkage::Internal));
    symbols.insert(globalOp);

    Block* init = builder.createBlock(&globalOp.getInitializerRegion());
    builder.setInsertionPointToStart(init);
    IRMapping mapping;
    Value result;
    if (elementType)
    {
      result = ZeroOp::create(builder, loc, type);
      for (auto [index, value] : llvm::enumerate(values))
      {
        if (!value)
          continue; // not given in the literal: zero
        Value element = cloneStaticValue(value, builder, mapping);
        result = InsertOp::create(builder, loc, type, element, index, result);
      }
    }
    else
    {
      result = cloneStaticValue(values.front(), builder, mapping);
    }
    YieldOp::create(builder, loc, result);
    return name;
  }

  static void eraseBuilding(ArrayRef<Operation*> building)
  {
    // Stores and nil checks first: they use the addresses. Pick the
    // addresses out before erasing anything: an erased op's memory is freed,
    // so it cannot be asked what it is afterwards.
    SmallVector<Operation*> addrs;
    for (Operation* op : building)
      if (isa<SliceAddrOp>(op))
        addrs.push_back(op);
    for (Operation* op : building)
      if (!isa<SliceAddrOp>(op))
        op->erase();
    for (Operation* op : addrs)
      op->erase();
  }

  ModuleOp module;
  const mlir::go::LLVMTypeConverter& converter;
  SymbolTable symbols;
  llvm::SetVector<GlobalOp> rewrittenGlobals;
};

} // namespace

// Erases unused globals with side-effect-free initializers. Returns how many.
static unsigned eraseUnusedGlobals(ModuleOp module)
{
  llvm::StringMap<GlobalOp> candidates;
  SmallVector<Operation*> worklist;
  llvm::DenseSet<Operation*> live;

  for (Operation& op : module.getBody()->getOperations())
  {
    if (auto globalOp = dyn_cast<GlobalOp>(op))
    {
      if (globalOp.getInitializerBlock() && !isRootGlobal(globalOp) &&
          hasSideEffectFreeInitializer(globalOp))
      {
        candidates[globalOp.getSymName()] = globalOp;
        continue;
      }
    }
    live.insert(&op);
    worklist.push_back(&op);
  }
  if (candidates.empty())
    return 0;

  auto markReferenced = [&](SymbolRefAttr ref)
  {
    auto it = candidates.find(ref.getRootReference().getValue());
    if (it == candidates.end())
      return;
    Operation* globalOp = it->second.getOperation();
    if (live.insert(globalOp).second)
      worklist.push_back(globalOp);
  };

  while (!worklist.empty())
  {
    Operation* root = worklist.pop_back_val();
    root->walk([&](Operation* op) { op->getAttrDictionary().walk(markReferenced); });
  }

  unsigned erased = 0;
  for (auto& entry : candidates)
  {
    if (!live.contains(entry.second.getOperation()))
    {
      entry.second.erase();
      ++erased;
    }
  }
  return erased;
}

struct GlobalInitializerPass : impl::GlobalInitializerPassBase<GlobalInitializerPass>
{
  using GlobalInitializerPassBase<GlobalInitializerPass>::GlobalInitializerPassBase;

  SmallVector<Operation*> opsToRemove;

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() final
  {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    // Drop unused globals before they get constructors (see above).
    eraseUnusedGlobals(module);

    const bool freestanding = isFreestanding(module);

    // Move static slice and pointer literals into globals of their own.
    if (!freestanding)
    {
      mlir::DataLayout dataLayout(module);
      mlir::LowerToLLVMOptions options(context, dataLayout);
      if (auto dataLayoutStr = dyn_cast_or_null<StringAttr>(module->getAttr("llvm.data_layout")))
        options.dataLayout = llvm::DataLayout(dataLayoutStr);
      mlir::go::LLVMTypeConverter converter(module, options);
      StaticLiterals(module, converter).run();
    }

    OpBuilder builder(context);
    builder.setInsertionPointToStart(module.getBody());

    struct InitEntry
    {
      int32_t priority;
      size_t seq;
      std::string symbol;
    };
    SmallVector<InitEntry> entries;

    // Walk all global operations in the module.
    module->walk(
      [&](GlobalOp globalOp)
      {
        if (
          !globalOp.getInitializerBlock() || succeeded(globalOp.hasValidInitializer())
          //|| globalOp->hasAttr("go.immutable")
        )
        {
          // Do not create a ctor function for this global.
          return;
        }

        if (canMaterializeAsGlobalInitializer(globalOp))
        {
          // Do not create ctor.
          // Let the global-lowering path emit llvm.mlir.global constant
          // with either an attribute initializer or initializer region.
          globalOp->setAttr("go.global.preserveBody", mlir::UnitAttr::get(context));
          return;
        }

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(globalOp);

        if (freestanding)
        {
          // Initialization never runs in a freestanding build: the global
          // starts zeroed, and the freestanding check rejects any use of it.
          Region& region = globalOp.getInitializerRegion();
          region.dropAllReferences();
          region.getBlocks().clear();
          builder.createBlock(&region);
          Value zero = ZeroOp::create(builder, globalOp.getLoc(), globalOp.getGlobalType());
          YieldOp::create(builder, globalOp.getLoc(), zero);
          globalOp->setAttr(kNeedsInitAttr, mlir::UnitAttr::get(context));
          return;
        }

        auto ctorSymbol = globalOp.getSymName().str() + "_ctor";
        auto fnT = mlir::go::FunctionType::get(builder.getContext(), {}, {});

        // Create a constructor function from this global.
        auto ctorFn = mlir::go::FuncOp::create(builder, globalOp.getLoc(), ctorSymbol.c_str(), fnT);
        int32_t priority = 0;
        if (auto priorityAttr = globalOp->getAttrOfType<IntegerAttr>("go.ctor.priority"))
        {
          priority = static_cast<int32_t>(priorityAttr.getInt());
          ctorFn->setAttr("go.ctor.priority", priorityAttr);
        }

        // Guarantee that initializers do not have any write-barriers inserted.
        ctorFn->setAttr("nowritebarrier", mlir::UnitAttr::get(context));

        // Insert into the ordered initializer list.
        entries.push_back(InitEntry{ priority, entries.size(), ctorSymbol });

        // Copy blocks from the global over to the new function.
        IRMapping mapping;
        globalOp.getInitializerRegion().cloneInto(&ctorFn.getBody(), mapping);

        // Find and replace the yield operation.
        auto yieldOps = ctorFn.getBody().getOps<YieldOp>();
        if (!yieldOps.empty())
        {
          YieldOp yieldOp = *yieldOps.begin();
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(yieldOp);
          auto addrType =
            PointerType::get(&this->getContext(), yieldOp.getInitializerValue().getType());

          // Get the address of the global where the yielded value should be stored.
          Value addr =
            AddressOfOp::create(builder, globalOp.getLoc(), addrType, globalOp.getSymName());

          // Store the yielded value at the global address.
          StoreOp::create(
            builder,
            globalOp.getLoc(),
            yieldOp.getInitializerValue(),
            addr,
            UnitAttr(),
            UnitAttr());

          // Insert a void return.
          mlir::go::ReturnOp::create(builder, globalOp->getLoc());

          // Remove the yield operation.
          yieldOp.erase();
        }

        // Clone the global operation without its original regions.
        auto newGlobal = globalOp.cloneWithoutRegions();
        builder.insert(newGlobal);

        // Zero initialize this global.
        {
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.createBlock(&newGlobal.getInitializerRegion());
          Value zero = ZeroOp::create(builder, newGlobal.getLoc(), newGlobal.getGlobalType());
          YieldOp::create(builder, newGlobal.getLoc(), zero);
        }

        // Erase the original global.
        globalOp.erase();
      });

    // Add all package initializers to the unified ordered initializer list.
    module.walk(
      [&](mlir::go::FuncOp funcOp)
      {
        if (funcOp->hasAttr("package_initializer"))
        {
          int32_t priority = 0;
          if (const auto priorityAttr = funcOp->getAttrOfType<IntegerAttr>("priority"))
          {
            priority = static_cast<int32_t>(priorityAttr.getInt());
          }
          entries.push_back(InitEntry{ priority, entries.size(), funcOp.getSymName().str() });
        }
      });

    // A freestanding build has no constructor list: nothing would run it.
    if (freestanding)
      return;

    if (entries.empty())
    {
      GlobalCtorsOp::create(
        builder,
        builder.getUnknownLoc(),
        builder.getArrayAttr({}),
        builder.getI32ArrayAttr({}));
      return;
    }

    // Sort strictly by (priority, seq) so every package's global var
    // initializers and func init() functions run in exact Go spec order
    // without exceeding ELF 16-bit .init_array priority limits.
    std::stable_sort(
      entries.begin(),
      entries.end(),
      [](const InitEntry& a, const InitEntry& b)
      {
        if (a.priority != b.priority)
        {
          return a.priority < b.priority;
        }
        return a.seq < b.seq;
      });

    auto loc = builder.getUnknownLoc();
    auto fnT = mlir::go::FunctionType::get(context, {}, {});
    auto masterFn = mlir::go::FuncOp::create(builder, loc, "__go_pkg_init", fnT);
    auto* entryBlock = masterFn.addEntryBlock();
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(entryBlock);
      for (const auto& entry : entries)
      {
        mlir::go::CallOp::create(builder, loc, TypeRange{}, entry.symbol, ValueRange{});
      }
      mlir::go::ReturnOp::create(builder, loc);
    }

    SmallVector<Attribute> symbols = { FlatSymbolRefAttr::get(context, "__go_pkg_init") };
    SmallVector<int32_t> priorities = { 65535 };

    // Register the single master initializer in LLVM global_ctors.
    GlobalCtorsOp::create(
      builder,
      loc,
      builder.getArrayAttr(symbols),
      builder.getI32ArrayAttr(priorities));
  }
}; // namespace mlir::go

} // namespace mlir::go
