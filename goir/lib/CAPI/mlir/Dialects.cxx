#include "Go-c/mlir/Dialects.h"

#include <fstream>
#include <iostream>

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/DebugInfo/DWARF/DWARFCompileUnit.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Module.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Transforms/IPO/ThinLTOBitcodeWriter.h>

#include <mlir/Bytecode/BytecodeWriter.h>
#include <mlir/CAPI/Registration.h>
#include <mlir/Dialect/DLTI/DLTI.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/LLVMIR/Transforms/Passes.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Import.h>
#include <mlir/Target/LLVMIR/ModuleTranslation.h>
#include <mlir/Transforms/Passes.h>

#include "Go/IR/GoAttrs.h"
#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeInfo.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Go, go, mlir::go::GoDialect)

struct IRPrinterConfig : public mlir::PassManager::IRPrinterConfig
{
  IRPrinterConfig(const llvm::StringRef dir)
    : mlir::PassManager::IRPrinterConfig(
        true,
        false,
        false,
        mlir::OpPrintingFlags().printGenericOpForm(false).enableDebugInfo())
    , m_dir(dir)
  {
    // Does nothing.
  }

  static auto New(const llvm::StringRef dir) { return std::make_unique<IRPrinterConfig>(dir); }

  void printBeforeIfEnabled(
    mlir::Pass* pass,
    mlir::Operation* operation,
    PrintCallbackFn printCallback) override
  {
    std::string fname = m_dir.str() + "/" + pass->getArgument().str() + ".before.mlir";
    std::ofstream os(fname);
    if (!os.is_open())
    {
      llvm::errs() << "Error opening file for writing: " << fname << "\n";
      return;
    }

    llvm::raw_os_ostream out(os);
    printCallback(out);
    os.close();
  }

  void printAfterIfEnabled(
    mlir::Pass* pass,
    mlir::Operation* operation,
    PrintCallbackFn printCallback) override
  {
    std::string fname = m_dir.str() + "/" + pass->getArgument().str() + ".after.mlir";
    std::ofstream os(fname);
    if (!os.is_open())
    {
      llvm::errs() << "Error opening file for writing: " << fname << "\n";
      return;
    }

    llvm::raw_os_ostream out(os);
    printCallback(out);
    os.close();
  }

private:
  const llvm::StringRef m_dir;
};

void mlirGoInitializeContext(MlirContext context) {}

MlirDialectHandle mlirGoDialectHandleGet()
{
  return mlirGetDialectHandle__go__();
}

MlirStringRef mlirModuleDump(MlirModule module)
{
  auto _module = unwrap(module);

  std::string result;
  llvm::raw_string_ostream out(result);

  _module.print(out, mlir::OpPrintingFlags().printGenericOpForm(false));

  // Allocate a buffer to copy the IR into
  char* buf = static_cast<char*>(malloc(result.size() + 1));
  strcpy(buf, result.data());

  // Return a string reference using the buffer
  return mlirStringRefCreate(buf, result.size());
}

bool mlirModuleDumpToFile(MlirModule module, MlirStringRef fname)
{
  auto _module = unwrap(module);
  auto _fname = unwrap(fname);

  std::error_code EC;
  ::llvm::raw_fd_ostream dest(_fname, EC, llvm::sys::fs::OF_Text);
  if (EC)
  {
    llvm::errs() << EC.message() << "\n";
    return false;
  }

  const auto flags = mlir::OpPrintingFlags().printGenericOpForm(false).enableDebugInfo();
  _module.print(dest, flags);
  dest.close();

  if (dest.has_error())
  {
    llvm::errs() << EC.message() << "\n";
    return false;
  }

  return true;
}

void mlirStringRefDestroy(MlirStringRef* ref)
{
  // Attempt to free the buffer referenced by the string reference
  free((void*)ref->data);
}

int mlirTypeHash(MlirType type)
{
  auto _type = unwrap(type);
  return mlir::hash_value(_type);
}

MlirAttribute mlirGoCreateTypeMetadata(MlirType type, MlirAttribute dict)
{
  const auto _type = mlir::TypeAttr::get(unwrap(type));
  const auto _dict = mlir::cast<mlir::DictionaryAttr>(unwrap(dict));
  return wrap(mlir::go::TypeMetadataAttr::get(_type.getContext(), _type, _dict));
}

MlirStringRef mlirGoGetTypeInfoSymbol(MlirType type, MlirStringRef prefix)
{
  return wrap(mlir::go::typeInfoSymbol(unwrap(type), unwrap(prefix).str()));
}

MlirOperation mlirCreateUnrealizedConversionCastOp(
  MlirContext context,
  MlirType type,
  MlirValue value,
  MlirLocation location)
{
  auto _context = unwrap(context);
  auto _type = unwrap(type);
  auto _value = unwrap(value);
  auto _location = unwrap(location);

  mlir::OpBuilder builder(_context);
  mlir::Operation* op = mlir::UnrealizedConversionCastOp::create(builder, _location, _type, _value);
  return wrap(op);
}

void mlirGoBindRuntimeType(MlirModule module, MlirStringRef mnemonic, MlirType runtimeType)
{
  const auto _module = unwrap(module);
  const auto _mnemonic = unwrap(mnemonic);
  const auto _runtimeType = unwrap(runtimeType);

  llvm::SmallVector<mlir::NamedAttribute> entries;
  if (_module->hasAttr("go.runtimeTypes"))
  {
    const auto map = mlir::dyn_cast<mlir::DictionaryAttr>(_module->getAttr("go.runtimeTypes"));
    for (auto entry : map)
    {
      entries.emplace_back(entry.getName(), entry.getValue());
    }
  }

  entries.emplace_back(
    mlir::StringAttr::get(_module->getContext(), _mnemonic), mlir::TypeAttr::get(_runtimeType));
  auto result = mlir::DictionaryAttr::get(_module->getContext(), entries);
  _module->setAttr("go.runtimeTypes", result);
}

void mlirGoBindRuntimeTypeToType(MlirModule module, MlirType primitiveType, MlirType runtimeType)
{
  const auto _module = unwrap(module);
  const auto _primitiveType = unwrap(primitiveType);
  const auto _runtimeType = unwrap(runtimeType);
  const auto _ctx = _module->getContext();

  mlir::DenseSet<mlir::Type> types;

  std::vector<mlir::DataLayoutEntryInterface> dltiEntries;
  if (
    auto originalSpec =
      _module->getAttrOfType<mlir::DataLayoutSpecAttr>(mlir::DLTIDialect::kDataLayoutAttrName))
  {
    dltiEntries = originalSpec.getEntries().vec();
    for (const auto& entry : dltiEntries)
    {
      if (auto type = llvm::dyn_cast_if_present<mlir::Type>(entry.getKey()))
      {
        types.insert(type);
      }
    }
  }

  // Prevent duplicates. (Although this should be unreachable).
  if (!types.insert(_primitiveType).second)
  {
    // There is already an entry for this type.
    return;
  }

  // Create a spec entry for this runtime type that is bound to the primitive type.
  const auto primitiveTypeAttr = mlir::TypeAttr::get(_primitiveType);
  const auto runtimeTypeAttr = mlir::TypeAttr::get(_runtimeType);
  dltiEntries.emplace_back(
    mlir::go::RuntimeTypeEntryAttr::get(_ctx, primitiveTypeAttr, runtimeTypeAttr));

  // Update the data layout spec.
  const auto spec = mlir::DataLayoutSpecAttr::get(_ctx, dltiEntries);
  _module->setAttr(mlir::DLTIDialect::kDataLayoutAttrName, spec);
}

void mlirGoSetTargetDataLayout(MlirModule module, LLVMTargetDataRef layout)
{
  auto _module = unwrap(module);
  auto _layout = llvm::unwrap(layout);
  _module->setAttr(
    "llvm.data_layout",
    ::mlir::StringAttr::get(_module->getContext(), _layout->getStringRepresentation()));

  auto ctx = _module->getContext();

  // Also import this data layout and apply it to the module
  auto spec = mlir::translateDataLayout(*_layout, _module->getContext());
  auto entries = spec.getEntries().vec();

  // Set the index type to be the same width as a pointer in the target machine.
  entries.emplace_back(
    mlir::DataLayoutEntryAttr::get(
      mlir::IndexType::get(ctx),
      mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 64), _layout->getPointerSizeInBits())));

  spec = mlir::DataLayoutSpecAttr::get(ctx, entries);

  _module->setAttr(mlir::DLTIDialect::kDataLayoutAttrName, spec);
}

void mlirGoSetTargetTriple(MlirModule module, MlirStringRef triple)
{
  auto _module = unwrap(module);
  auto _triple = unwrap(triple);
  _module->setAttr("llvm.target_triple", ::mlir::StringAttr::get(_module->getContext(), _triple));
}

MlirLogicalResult mlirCanonicalizeModule(MlirModule module)
{
  auto _module = unwrap(module);
  auto pm = mlir::PassManager::on<mlir::ModuleOp>(_module->getContext());
  pm.addPass(mlir::createCanonicalizerPass());
  return wrap(pm.run(_module));
}

MlirLogicalResult
mlirGoOptimizeModule(MlirModule module, MlirStringRef name, MlirStringRef outputDir, bool debug)
{
  auto _module = unwrap(module);
  llvm::Twine _name = unwrap(name);
  auto _outputDir = unwrap(outputDir);
  auto pm = mlir::PassManager::on<mlir::ModuleOp>(_module->getContext());
  pm.enableVerifier(true);

  if (debug)
  {
    pm.getContext()->disableMultithreading();
    pm.enableIRPrinting(IRPrinterConfig::New(_outputDir));
    pm.enableStatistics();
    pm.enableTiming();
  }

  pm.addPass(mlir::go::createHeapEscapePass());

  // The passes nested below run in parallel, one function or global each, and
  // read what they need of the rest of the module from the ModuleSymbols this
  // computes. Nothing may run between it and them: any module pass would
  // invalidate it. (The pass manager runs the two nests as one.)
  pm.addPass(mlir::go::createIndexSymbolsPass());
  {
    auto& nestedPM = pm.nest<mlir::go::FuncOp>();
    nestedPM.addPass(mlir::go::createValueNormalizationFuncPass());
    nestedPM.addPass(mlir::go::createFuncPass());
    nestedPM.addPass(mlir::go::createAttachDebugInfoToFuncPass());
    nestedPM.addNestedPass<mlir::go::AllocaOp>(mlir::go::createAttachDebugInfoToAllocaPass());
    nestedPM.addNestedPass<mlir::go::ConstantDeclOp>(
      mlir::go::createAttachDebugInfoToLocalConstantPass());
  }

  {
    auto& nestedPM = pm.nest<mlir::go::GlobalOp>();
    nestedPM.addPass(mlir::go::createValueNormalizationGlobalPass());
    nestedPM.addPass(mlir::go::createAttachDebugInfoToGlobalPass());
  }

  // ─────────────────────────────────────────────
  // Phase 1: Top-level module passes
  // ─────────────────────────────────────────────
  pm.addPass(mlir::go::createPreprocessingPass());
  pm.addPass(mlir::go::createCallPass());
  pm.addPass(mlir::go::createAttachDebugInfoToConstantPass());

  // ─────────────────────────────────────────────
  // Phase 2: debug Passes
  // ─────────────────────────────────────────────
/*
  auto& debugPM = pm.nestAny();
  {
    auto& nestedPM = debugPM.nest<mlir::go::AllocaOp>();
    nestedPM.addPass(mlir::go::createAttachDebugInfoToAllocaPass());
  }
  */

  /*
  // TODO
  {
    auto& nestedPM = pm.nest<mlir::go::GlobalConstantOp>();
    nestedPM.addPass(mlir::go::createAttachDebugInfoToConstantPass());
  }
  */

  /*
  {
    auto& nestedPM = debugPM.nest<mlir::go::FuncOp>();
    nestedPM.addPass(mlir::go::createAttachDebugInfoToFuncPass());
  }
*/

  /*
  {
    auto& nestedPM = debugPM.nest<mlir::go::GlobalOp>();
    nestedPM.addPass(mlir::go::createAttachDebugInfoToGlobalPass());
  }
*/

  // ─────────────────────────────────────────────
  // Phase 3: Top-level module passes continued...
  // ─────────────────────────────────────────────

  pm.addPass(mlir::go::createGlobalConstantsPass());
  pm.addPass(mlir::go::createGlobalInitializerPass());

  // ─────────────────────────────────────────────
  // Phase 4: Per-function Go semantic passes
  // ─────────────────────────────────────────────
  /*
  {
    auto& nestedPM = pm.nest<mlir::go::FuncOp>();
    nestedPM.addPass(mlir::go::createHeapEscapePass());
    nestedPM.addPass(mlir::go::createFunctionPass());
  }
*/
  // ─────────────────────────────────────────────
  // Phase 5: Lower Go-specific ops (all ops, not just functions)
  // ─────────────────────────────────────────────
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::go::createLowerToCorePass());

  // ─────────────────────────────────────────────
  // Phase 6: LLVM lowering on the full module
  // ─────────────────────────────────────────────
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::go::createLowerToLLVMPass());

  // ─────────────────────────────────────────────
  // Phase 7: LLVM export + cleanup
  // ─────────────────────────────────────────────
  pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(mlir::LLVM::createLLVMLegalizeForExportPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createCanonicalizerPass());


  pm.printAsTextualPipeline(llvm::errs());

  return wrap(pm.run(_module));
}

MlirAttribute mlirGetLLVMLinkageAttr(MlirContext context, MlirStringRef linkage)
{
  auto _context = unwrap(context);
  auto _linkage = unwrap(linkage);
  if (auto value = mlir::LLVM::linkage::symbolizeLinkage(_linkage); value)
  {
    return wrap(mlir::LLVM::LinkageAttr::get(_context, *value));
  }
  llvm_unreachable("unknown LLVM linkage");
}

void mlirInitModuleTranslation(MlirContext context)
{
  auto _context = unwrap(context);

  // Register the translation to LLVM IR with the MLIR context.
  mlir::registerBuiltinDialectTranslation(*_context);
  mlir::registerLLVMDialectTranslation(*_context);
}

MlirAttribute mlirGoCreateTypeMetadataEntryAttr(MlirType type, MlirAttribute dict)
{
  const auto _type = mlir::TypeAttr::get(unwrap(type));
  const auto _dict = mlir::cast<mlir::DictionaryAttr>(unwrap(dict));
  return wrap(mlir::go::TypeMetadataEntryAttr::get(_type.getContext(), _type, _dict));
}

MlirAttribute
mlirGoCreateTypeMetadataDictionaryAttr(MlirContext context, int nEntries, MlirAttribute* entries)
{
  const auto _context = unwrap(context);
  mlir::SmallVector<mlir::Attribute> values;
  (void)unwrapList(nEntries, entries, values);

  mlir::DenseSet<mlir::go::TypeMetadataEntryAttr> _entries;
  for (auto& value : values)
  {
    _entries.insert(mlir::cast<mlir::go::TypeMetadataEntryAttr>(value));
  }

  const auto _arrayAttr = mlir::go::TypeMetadataEntryArrayAttr::get(
    _context, mlir::SmallVector<mlir::go::TypeMetadataEntryAttr>(_entries.begin(), _entries.end()));
  return wrap(mlir::go::TypeMetadataDictionaryAttr::get(_context, _arrayAttr));
}

MlirBlock mlirRegionGetLastBlock(MlirRegion region)
{
  auto _region = unwrap(region);
  if (!_region->empty())
    return wrap(&_region->getBlocks().back());
  return wrap(static_cast<mlir::Block*>(nullptr));
}

MlirLogicalResult mlirVerifyModule(MlirModule module)
{
  auto _module = unwrap(module);
  return wrap(mlir::verify(_module, true));
}

MlirAttribute
mlirGoCreateComplexNumberAttr(MlirContext context, MlirType type, double real, double imag)
{
  auto _context = unwrap(context);
  auto _type = unwrap(type);
  auto floatType = mlir::cast<mlir::ComplexType>(_type).getElementType();
  return wrap(
    mlir::go::ComplexNumberAttr::get(
      _context, mlir::FloatAttr::get(floatType, real), mlir::FloatAttr::get(floatType, imag)));
}

bool mlirOperationHasNoMemoryEffect(MlirOperation op)
{
  auto _op = unwrap(op);
  auto face = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(_op);
  if (!face || !face.hasNoEffect())
  {
    return false;
  }
  return true;
}

MlirOperation mlirValueGetDefiningOperation(MlirValue value)
{
  auto _value = unwrap(value);
  return wrap(_value.getDefiningOp());
}

MlirBlock mlirBlockCreate2(int nArgs, MlirType* args, int nLocations, MlirLocation* locations)
{
  assert(nArgs == nLocations);
  return mlirBlockCreate(nArgs, args, locations);
}

MlirAttribute mlirDistinctAttrGet(MlirAttribute attr)
{
  auto _attr = unwrap(attr);
  return wrap(mlir::DistinctAttr::create(_attr));
}

void mlirGoBlockDumpTail(MlirBlock block, int count)
{
  auto _block = unwrap(block);
  auto it = _block->rbegin();
  while (count > 0)
  {
    it->dump();
    --count;
    ++it;
    if (it == _block->rend())
    {
      break;
    }
  }
}

void mlirGoMoveBlockAfter(const MlirBlock block, const MlirBlock after)
{
  const auto _block = unwrap(block);
  const auto _after = unwrap(after);
  _block->moveBefore(_after->getParent(), std::next(_after->getIterator()));
}

MlirAttribute mlirGoCreateAsmConstraintAttr(
  MlirContext context,
  MlirStringRef registerClass,
  MlirGoAsmConstraintDirection direction,
  MlirStringRef alias,
  int operandIndex,
  bool reserve)
{
  mlir::go::AsmConstraintDirectionAttr _dir;
  mlir::StringAttr _alias;
  mlir::IntegerAttr _operandIndex;
  mlir::UnitAttr _reserve;

  const auto _context = unwrap(context);
  const auto _registerClass = mlir::StringAttr::get(_context, unwrap(registerClass));
  switch (direction)
  {
    case MlirGoAsmConstraintDirection::MlirGoAsmConstraintDirectionIn:
      _dir = mlir::go::AsmConstraintDirectionAttr::get(
        _context, mlir::UnitAttr::get(_context), mlir::UnitAttr());
      break;
    case MlirGoAsmConstraintDirection::MlirGoAsmConstraintDirectionOut:
      _dir = mlir::go::AsmConstraintDirectionAttr::get(
        _context, mlir::UnitAttr(), mlir::UnitAttr::get(_context));
      break;
    case MlirGoAsmConstraintDirection::MlirGoAsmConstraintDirectionInOut:
      _dir = mlir::go::AsmConstraintDirectionAttr::get(
        _context, mlir::UnitAttr::get(_context), mlir::UnitAttr::get(_context));
      break;
  }

  if (alias.length > 0)
  {
    _alias = mlir::StringAttr::get(_context, unwrap(alias));
  }

  if (operandIndex >= 0)
  {
    _operandIndex = mlir::IntegerAttr::get(mlir::IntegerType::get(_context, 32), operandIndex);
  }

  if (reserve)
  {
    _reserve = mlir::UnitAttr::get(_context);
  }

  const auto attr = mlir::go::AsmConstraintAttr::get(
    _context, _registerClass, _dir, _alias, _operandIndex, _reserve);
  return wrap(attr);
}

MlirAttribute
mlirGoScopeAttrGet(MlirContext context, MlirAttribute parent, MlirLocation start, MlirLocation end)
{
  const auto _context = unwrap(context);

  mlir::go::ScopeAttr _parent;
  if (!mlirAttributeIsNull(parent))
  {
    _parent = mlir::cast<mlir::go::ScopeAttr>(unwrap(parent));
  }

  const auto _start = unwrap(start);
  const auto _end = unwrap(end);
  return wrap(mlir::go::ScopeAttr::get(_context, _parent, _start, _end));
}

namespace
{

struct ResolvedSourceLoc
{
  std::string file;
  int64_t line = 0;
  int64_t column = 0;
};

ResolvedSourceLoc resolveSourceLoc(mlir::Location loc)
{
  ResolvedSourceLoc out;
  if (auto flc = mlir::dyn_cast<mlir::FileLineColLoc>(loc))
  {
    out.file = flc.getFilename().str();
    out.line = static_cast<int64_t>(flc.getLine());
    out.column = static_cast<int64_t>(flc.getColumn());
    return out;
  }
  if (auto fused = mlir::dyn_cast<mlir::FusedLoc>(loc))
  {
    for (mlir::Location sub : fused.getLocations())
    {
      auto r = resolveSourceLoc(sub);
      if (!r.file.empty())
        return r;
    }
  }
  if (auto callSite = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
  {
    auto r = resolveSourceLoc(callSite.getCallee());
    if (!r.file.empty())
      return r;
    return resolveSourceLoc(callSite.getCaller());
  }
  if (auto named = mlir::dyn_cast<mlir::NameLoc>(loc))
  {
    return resolveSourceLoc(named.getChildLoc());
  }
  return out;
}

const char* severityName(mlir::DiagnosticSeverity sev)
{
  switch (sev)
  {
    case mlir::DiagnosticSeverity::Error:
      return "error";
    case mlir::DiagnosticSeverity::Warning:
      return "warning";
    case mlir::DiagnosticSeverity::Note:
      return "note";
    case mlir::DiagnosticSeverity::Remark:
      return "remark";
  }
  return "error";
}

struct CapturedDiagNote
{
  ResolvedSourceLoc loc;
  std::string message;
};

struct CapturedDiag
{
  ResolvedSourceLoc loc;
  std::string severity;
  std::string message;
  std::vector<CapturedDiagNote> notes;
};

struct DiagnosticCaptureState
{
  mlir::DiagnosticEngine::HandlerID handlerId = 0;
  std::vector<CapturedDiag> diagnostics;
};

MlirStringRef copyStdStringToMlirStringRef(const std::string& s)
{
  char* buf = static_cast<char*>(malloc(s.size() + 1));
  memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return mlirStringRefCreate(buf, s.size());
}

} // namespace

void* mlirGoDiagnosticCaptureBegin(MlirContext context)
{
  auto* ctx = unwrap(context);
  auto* state = new DiagnosticCaptureState();
  state->handlerId = ctx->getDiagEngine().registerHandler(
    [state](mlir::Diagnostic& diag) -> mlir::LogicalResult
    {
      CapturedDiag entry;
      entry.loc = resolveSourceLoc(diag.getLocation());
      entry.severity = severityName(diag.getSeverity());
      entry.message = diag.str();
      for (const mlir::Diagnostic& note : diag.getNotes())
      {
        CapturedDiagNote n;
        n.loc = resolveSourceLoc(note.getLocation());
        n.message = note.str();
        entry.notes.push_back(std::move(n));
      }
      state->diagnostics.push_back(std::move(entry));
      return mlir::success();
    });
  return static_cast<void*>(state);
}

MlirStringRef mlirGoDiagnosticCaptureEnd(MlirContext context, void* handle)
{
  if (!handle)
    return copyStdStringToMlirStringRef("[]");
  auto* ctx = unwrap(context);
  auto* state = static_cast<DiagnosticCaptureState*>(handle);
  ctx->getDiagEngine().eraseHandler(state->handlerId);

  std::string jsonStr;
  llvm::raw_string_ostream os(jsonStr);
  llvm::json::OStream j(os);
  j.array(
    [&]()
    {
      for (const auto& d : state->diagnostics)
      {
        j.object(
          [&]()
          {
            if (!d.loc.file.empty())
              j.attribute("file", d.loc.file);
            if (d.loc.line > 0)
              j.attribute("line", d.loc.line);
            if (d.loc.column > 0)
              j.attribute("column", d.loc.column);
            j.attribute("severity", d.severity);
            j.attribute("message", d.message);
            if (!d.notes.empty())
            {
              j.attributeArray(
                "notes",
                [&]()
                {
                  for (const auto& n : d.notes)
                  {
                    j.object(
                      [&]()
                      {
                        if (!n.loc.file.empty())
                          j.attribute("file", n.loc.file);
                        if (n.loc.line > 0)
                          j.attribute("line", n.loc.line);
                        if (n.loc.column > 0)
                          j.attribute("column", n.loc.column);
                        j.attribute("message", n.message);
                      });
                  }
                });
            }
          });
      }
    });
  os.flush();
  delete state;
  return copyStdStringToMlirStringRef(jsonStr);
}

MlirStringRef mlirGoExtractOwnershipMetadata(MlirModule module)
{
  auto mod = unwrap(module);
  std::string jsonStr;
  llvm::raw_string_ostream os(jsonStr);
  llvm::json::OStream j(os);
  j.array(
    [&]()
    {
      for (mlir::Operation& op : mod.getBody()->getOperations())
      {
        auto fn = mlir::dyn_cast<mlir::go::FuncOp>(&op);
        if (!fn || fn.isExternal())
          continue;
        auto loc = resolveSourceLoc(fn->getLoc());
        j.object(
          [&]()
          {
            j.attribute("symbol", fn.getSymName());
            if (!loc.file.empty())
              j.attribute("file", loc.file);
            if (loc.line > 0)
              j.attribute("line", loc.line);
            if (loc.column > 0)
              j.attribute("column", loc.column);
            if (fn->hasAttr("go.safe"))
              j.attribute("safe", true);
            if (fn->hasAttr("go.trusted"))
              j.attribute("trusted", true);
            if (auto dropAttr = fn->getAttrOfType<mlir::StringAttr>("go.drop_type"))
              j.attribute("dropType", dropAttr.getValue());
            if (auto recvAttr = fn->getAttrOfType<mlir::StringAttr>("go.receiver_mode"))
            {
              j.attributeObject(
                "receiver",
                [&]()
                {
                  j.attribute("mode", recvAttr.getValue());
                  j.attribute("explicit", !fn->hasAttr("go.receiver_inferred"));
                });
            }
            if (auto mapAttr = fn->getAttrOfType<mlir::ArrayAttr>("go.lifetime_map"))
            {
              j.attributeObject(
                "lifetime",
                [&]()
                {
                  j.attribute("explicit", !fn->hasAttr("go.lifetime_inferred"));
                  j.attribute("disjoint", fn->hasAttr("go.lifetime_disjoint"));
                  j.attributeArray(
                    "pairs",
                    [&]()
                    {
                      for (mlir::Attribute entry : mapAttr)
                      {
                        auto pairAttr = mlir::dyn_cast<mlir::ArrayAttr>(entry);
                        if (!pairAttr || pairAttr.size() != 2)
                          continue;
                        auto rAttr = mlir::dyn_cast<mlir::IntegerAttr>(pairAttr[0]);
                        auto pAttr = mlir::dyn_cast<mlir::IntegerAttr>(pairAttr[1]);
                        if (!rAttr || !pAttr)
                          continue;
                        j.object(
                          [&]()
                          {
                            j.attribute("result", rAttr.getInt());
                            j.attribute("param", pAttr.getInt());
                          });
                      }
                    });
                });
            }
          });
      }
    });
  os.flush();
  return copyStdStringToMlirStringRef(jsonStr);
}

bool mlirGoWriteModuleBytecode(MlirModule module, MlirStringRef path)
{
  auto modOp = unwrap(module);
  if (!modOp)
    return false;
  std::error_code ec;
  llvm::raw_fd_ostream os(unwrap(path), ec, llvm::sys::fs::OF_None);
  if (ec)
    return false;
  mlir::BytecodeWriterConfig config("SiGo");
  if (mlir::failed(mlir::writeBytecodeToFile(modOp, os, config)))
    return false;
  os.flush();
  return !os.has_error();
}

void mlirGoSpliceAndShiftModule(MlirModule dstModule, MlirModule srcModule, int32_t priorityBase)
{
  auto dst = unwrap(dstModule);
  auto src = unwrap(srcModule);
  if (!dst || !src)
    return;

  mlir::MLIRContext* ctx = dst.getContext();
  mlir::Builder builder(ctx);

  // Propagate runtime type metadata and the complete DLTI spec (which includes
  // go.runtime_type_entry bindings added by BindRuntimeTypeToType, replacing
  // the preliminary target-only dlti.dl_spec set before SSA generation).
  if (auto rtTypes = src->getAttr("go.runtimeTypes"))
  {
    if (!dst->hasAttr("go.runtimeTypes"))
    {
      dst->setAttr("go.runtimeTypes", rtTypes);
      if (auto dlti = src->getAttr("dlti.dl_spec"))
        dst->setAttr("dlti.dl_spec", dlti);
    }
  }
  else if (auto dlti = src->getAttr("dlti.dl_spec"))
  {
    if (!dst->hasAttr("dlti.dl_spec"))
      dst->setAttr("dlti.dl_spec", dlti);
  }

  mlir::Block* dstBody = dst.getBody();
  mlir::Block* srcBody = src.getBody();
  for (mlir::Operation& op : llvm::make_early_inc_range(*srcBody))
  {
    if (priorityBase != 0)
    {
      if (auto fn = llvm::dyn_cast<mlir::go::FuncOp>(op))
      {
        if (fn->hasAttr("package_initializer"))
        {
          int32_t prio = 0;
          if (auto pAttr = fn->getAttrOfType<mlir::IntegerAttr>("priority"))
            prio = static_cast<int32_t>(pAttr.getInt());
          fn->setAttr("priority", builder.getI32IntegerAttr(prio + priorityBase));
        }
      }
      else if (auto g = llvm::dyn_cast<mlir::go::GlobalOp>(op))
      {
        if (auto pAttr = g->getAttrOfType<mlir::IntegerAttr>("go.ctor.priority"))
        {
          const int32_t prio = static_cast<int32_t>(pAttr.getInt());
          if (prio > 0)
            g->setAttr("go.ctor.priority", builder.getI32IntegerAttr(prio + priorityBase));
        }
      }
    }
    op.moveBefore(dstBody, dstBody->end());
  }
}

bool mlirGoLoadAndSpliceModuleBytecode(
  MlirModule dstModule,
  MlirStringRef path,
  int32_t priorityBase)
{
  auto dst = unwrap(dstModule);
  if (!dst)
    return false;

  // Skip per-package symbol verification while parsing because imported
  // cross-package symbols are resolved after all packages are merged.
  mlir::ParserConfig config(dst.getContext(), /*verifyAfterParse=*/false);
  auto parsed = mlir::parseSourceFile<mlir::ModuleOp>(unwrap(path), config);
  if (!parsed)
    return false;

  mlirGoSpliceAndShiftModule(dstModule, wrap(parsed.get()), priorityBase);
  return true;
}

namespace
{
bool isWeakOrLinkonce(mlir::Operation* op)
{
  auto linkageAttr = op->getAttrOfType<mlir::LLVM::LinkageAttr>("llvm.linkage");
  if (!linkageAttr)
    return false;
  switch (linkageAttr.getLinkage())
  {
    case mlir::LLVM::linkage::Linkage::Weak:
    case mlir::LLVM::linkage::Linkage::WeakODR:
    case mlir::LLVM::linkage::Linkage::ExternWeak:
    case mlir::LLVM::linkage::Linkage::Linkonce:
    case mlir::LLVM::linkage::Linkage::LinkonceODR:
      return true;
    default:
      return false;
  }
}
} // namespace

void mlirGoFinalizeMergedModule(MlirModule module)
{
  auto mod = unwrap(module);
  if (!mod)
    return;

  llvm::StringMap<mlir::go::FuncOp> chosenFuncs;
  llvm::StringMap<mlir::go::GlobalOp> chosenGlobals;
  llvm::StringMap<mlir::go::GlobalConstantOp> chosenConsts;
  llvm::SmallVector<mlir::Operation*> toErase;

  for (mlir::Operation& op : *mod.getBody())
  {
    if (auto fn = llvm::dyn_cast<mlir::go::FuncOp>(op))
    {
      llvm::StringRef sym = fn.getSymName();
      auto it = chosenFuncs.find(sym);
      if (it == chosenFuncs.end())
      {
        chosenFuncs[sym] = fn;
        continue;
      }

      mlir::go::FuncOp prev = it->second;
      const bool prevDecl = prev.getBody().empty();
      const bool curDecl = fn.getBody().empty();
      if (prevDecl && !curDecl)
      {
        // Definition replaces forward declaration.
        toErase.push_back(prev);
        it->second = fn;
      }
      else if (!prevDecl && curDecl)
      {
        // Keep existing definition, drop redundant forward declaration.
        toErase.push_back(fn);
      }
      else if (prevDecl && curDecl)
      {
        toErase.push_back(fn);
      }
      else
      {
        // Both are definitions: strong beats weak/linkonce; otherwise keep first.
        const bool prevWeak = isWeakOrLinkonce(prev);
        const bool curWeak = isWeakOrLinkonce(fn);
        if (prevWeak && !curWeak)
        {
          toErase.push_back(prev);
          it->second = fn;
        }
        else
        {
          toErase.push_back(fn);
        }
      }
    }
    else if (auto g = llvm::dyn_cast<mlir::go::GlobalOp>(op))
    {
      llvm::StringRef sym = g.getSymName();
      auto it = chosenGlobals.find(sym);
      if (it == chosenGlobals.end())
      {
        chosenGlobals[sym] = g;
        continue;
      }
      mlir::go::GlobalOp prev = it->second;
      const bool prevInit = prev.getInitializerBlock() != nullptr;
      const bool curInit = g.getInitializerBlock() != nullptr;
      if (!prevInit && curInit)
      {
        toErase.push_back(prev);
        it->second = g;
      }
      else
      {
        toErase.push_back(g);
      }
    }
    else if (auto gc = llvm::dyn_cast<mlir::go::GlobalConstantOp>(op))
    {
      llvm::StringRef sym = gc.getSymName();
      if (!chosenConsts.try_emplace(sym, gc).second)
        toErase.push_back(gc);
    }
  }

  for (mlir::Operation* op : toErase)
    op->erase();
}

static MlirStringRef allocErrorStringRef(const std::string& msg)
{
  if (msg.empty())
    return { nullptr, 0 };
  char* buf = static_cast<char*>(std::malloc(msg.size() + 1));
  std::memcpy(buf, msg.data(), msg.size());
  buf[msg.size()] = '\0';
  return { buf, msg.size() };
}

bool mlirGoLinkBitcodeFile(
  LLVMModuleRef dstModule,
  MlirStringRef bcPath,
  bool internalizeInline,
  MlirStringRef* outError)
{
  if (outError)
    *outError = { nullptr, 0 };

  llvm::Module* dst = llvm::unwrap(dstModule);
  if (!dst)
  {
    if (outError)
      *outError = allocErrorStringRef("destination LLVM module is null");
    return false;
  }

  const llvm::StringRef path = unwrap(bcPath);
  auto bufOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufOrErr)
  {
    if (outError)
      *outError = allocErrorStringRef("reading bitcode " + path.str() + ": " + bufOrErr.getError().message());
    return false;
  }

  auto modOrErr = llvm::parseBitcodeFile(bufOrErr.get()->getMemBufferRef(), dst->getContext());
  if (!modOrErr)
  {
    std::string errMsg;
    llvm::raw_string_ostream os(errMsg);
    os << modOrErr.takeError();
    if (outError)
      *outError = allocErrorStringRef("parsing bitcode " + path.str() + ": " + errMsg);
    return false;
  }

  std::unique_ptr<llvm::Module> src = std::move(*modOrErr);
  // Align data layout and target triple to the destination module so
  // llvm::Linker does not reject minor equivalent triple/layout strings.
  if (src->getDataLayoutStr().empty() || src->getDataLayoutStr() != dst->getDataLayoutStr())
    src->setDataLayout(dst->getDataLayout());
  if (src->getTargetTriple() != dst->getTargetTriple())
    src->setTargetTriple(dst->getTargetTriple());

  std::vector<std::string> toInternalize;
  if (internalizeInline)
  {
    for (llvm::Function& fn : *src)
    {
      if (fn.isDeclaration())
        continue;
      if (fn.hasAvailableExternallyLinkage() || fn.hasLinkOnceLinkage() ||
          fn.hasWeakLinkage() || fn.hasFnAttribute(llvm::Attribute::InlineHint) ||
          fn.hasFnAttribute(llvm::Attribute::AlwaysInline) ||
          fn.getName().starts_with("__sigo_cinline_"))
      {
        // Keep external linkage during linkModules so dst's external
        // declarations resolve to src's definitions; internalize afterwards.
        toInternalize.push_back(fn.getName().str());
      }
    }
  }

  if (llvm::Linker::linkModules(*dst, std::move(src)))
  {
    if (outError)
      *outError = allocErrorStringRef("llvm::Linker::linkModules failed for " + path.str());
    return false;
  }

  for (const std::string& name : toInternalize)
  {
    if (llvm::Function* fn = dst->getFunction(name); fn && !fn->isDeclaration())
    {
      fn->setLinkage(llvm::GlobalValue::InternalLinkage);
    }
  }
  return true;
}

bool mlirGoWriteBitcodeFile(
  LLVMModuleRef module,
  MlirStringRef bcPath,
  MlirStringRef* outError)
{
  if (outError)
    *outError = { nullptr, 0 };

  llvm::Module* mod = llvm::unwrap(module);
  if (!mod)
  {
    if (outError)
      *outError = allocErrorStringRef("LLVM module is null");
    return false;
  }

  const llvm::StringRef path = unwrap(bcPath);
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec)
  {
    if (outError)
      *outError = allocErrorStringRef("opening bitcode output " + path.str() + ": " + ec.message());
    return false;
  }
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  llvm::PassBuilder pb;
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::ModulePassManager mpm;
  mpm.addPass(llvm::ThinLTOBitcodeWriterPass(os, /*ThinLinkOS=*/nullptr));
  mpm.run(*mod, mam);
  os.flush();
  if (os.has_error())
  {
    if (outError)
      *outError = allocErrorStringRef("writing bitcode output " + path.str() + ": " + os.error().message());
    return false;
  }
  return true;
}
