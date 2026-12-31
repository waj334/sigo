#include "Go/Transforms/Passes.h"

#include <llvm/ADT/StringRef.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Diagnostics.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_STRICTSAFETYPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

Location cleanLoc(Location loc)
{
  if (auto fileLoc = loc->findInstanceOf<FileLineColLoc>())
    return fileLoc;
  return loc;
}

bool isInternalSkipSymbol(StringRef sym)
{
  if (sym.starts_with("runtime.") || sym.starts_with("runtime/") ||
      sym.starts_with("internal/") || sym.starts_with("mem.") ||
      sym.starts_with("arena.") || sym.starts_with("sync.") ||
      sym.starts_with("syscall.") || sym.starts_with("unsafe.") ||
      sym.starts_with("testing.") || sym.starts_with("fmt.") ||
      sym.starts_with("errors.") || sym.starts_with("os.") ||
      sym.starts_with("io.") || sym.starts_with("reflect.") ||
      sym.starts_with("math.") || sym.starts_with("strconv.") ||
      sym.starts_with("strings.") || sym.starts_with("bytes.") ||
      sym.starts_with("unicode.") || sym.starts_with("sort."))
  {
    return true;
  }
  if (sym.contains(".$varinit.") || sym.ends_with("$shim") || sym.contains("$thunk"))
    return true;
  return false;
}

} // namespace

// StrictSafetyPass runs after HeapEscapePass when module go.safety is "strict"
// (or on functions explicitly annotated with //sigo:safe in strict mode). It
// rejects any implicit GC heap allocation (`go.alloca ... heap`) inside
// non-//sigo:trusted checked functions.
struct StrictSafetyPass : impl::StrictSafetyPassBase<StrictSafetyPass>
{
  using StrictSafetyPassBase::StrictSafetyPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();

    StringRef safetyMode = "off";
    if (auto modeAttr = module->getAttrOfType<StringAttr>(kSafetyAttr))
      safetyMode = modeAttr.getValue();

    if (safetyMode != "strict")
      return;

    bool anyError = false;
    for (Operation& op : module.getBody()->getOperations())
    {
      auto fn = mlir::dyn_cast<FuncOp>(&op);
      if (!fn || fn.isExternal() || fn.getBody().empty())
        continue;
      if (isInternalSkipSymbol(fn.getSymName()))
        continue;
      if (fn->hasAttr("go.trusted"))
        continue;
      // Skip functions coming from host Go stdlib / SiGo stdlib / chip BSP
      // runtime layers unless explicitly marked //sigo:safe (so strict mode on
      // an application doesn't fail on unported upstream stdlib or fault-dump
      // platform code).
      if (!fn->hasAttr("go.safe"))
      {
        const StringRef sym = fn.getSymName();
        if (sym.starts_with("pkg.si-go.dev/chip/") ||
            sym.starts_with("pkg.si-go.dev/board/") ||
            sym.starts_with("pkg.si-go.dev/drivers/"))
          continue;
        if (auto fileLoc = fn.getLoc()->findInstanceOf<FileLineColLoc>())
        {
          const StringRef fname = fileLoc.getFilename().getValue();
          if (fname.contains("/src/io/") || fname.contains("/src/runtime/") ||
              fname.contains("/src/internal/") || fname.contains("/src/sync/") ||
              fname.contains("/src/fmt/") || fname.contains("/src/os/") ||
              fname.contains("/src/mem/") || fname.contains("/src/arena/") ||
              fname.contains("/src/reflect/") || fname.contains("/src/errors/") ||
              fname.contains("/src/strconv/") || fname.contains("/src/strings/") ||
              fname.contains("/src/bytes/") || fname.contains("/src/syscall/") ||
              fname.contains("/src/time/") || fname.contains("/src/math/") ||
              fname.contains("/src/testing/") || fname.contains("__sigo_testrunner"))
          {
            continue;
          }
        }
      }

      fn.walk(
        [&](AllocaOp alloca)
        {
          if (!alloca.getHeapAttr())
            return;
          anyError = true;
          std::string msg = "implicit GC heap allocation";
          if (auto name = alloca.getVarName(); name && !name->empty())
            msg += " of `" + name->str() + "`";
          msg += " is forbidden in strict safe mode";
          mlir::emitError(cleanLoc(alloca.getLoc()), msg)
            .attachNote(cleanLoc(fn.getLoc()))
            << "use stack borrows (mem.Borrow/BorrowMut), mem.Box/Slice, or arena.Arena instead";
        });
    }

    if (anyError)
      signalPassFailure();
  }
};

} // namespace mlir::go
