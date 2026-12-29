#include "Go-c/mlir/Passes.h"

#include <cstdlib>
#include <cstring>

#include <llvm-c/Core.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <mlir/CAPI/IR.h>
#include <mlir/CAPI/Pass.h>
#include <mlir/CAPI/Support.h>

#include "Go/Transforms/Passes.h"

using namespace mlir::go;
#include "Go/Transforms/Passes.capi.cpp.inc"

extern "C" void mlirGoEnableTargetSectionGC(void *targetMachine) {
  auto *tm = reinterpret_cast<llvm::TargetMachine *>(targetMachine);
  if (tm) {
    tm->Options.FunctionSections = true;
    tm->Options.DataSections = true;
    // Mark the symbols whose addresses are significant, so the linker's
    // --icf=safe may fold identical sections that no one compares by address.
    tm->Options.EmitAddrsig = true;
  }
}

namespace {

constexpr int kPartRuntime = 0;
constexpr int kPartChip = 1;
constexpr int kPartStdlib = 2;
constexpr int kPartApp = 3;
constexpr int kNumPartitions = 4;

int classifyPrimaryName(llvm::StringRef name) {
  if (name.starts_with("llvm."))
    return kPartApp;
  if (name == "main" || name == "main.main" || name == "__go_pkg_init" ||
      name.starts_with("main.") || name.starts_with("type_") ||
      name.starts_with("itab_") || name == "runtime._numCores" ||
      name == "runtime._goroutineStackSize" ||
      name == "runtime._coroStackSize" || name == "runtime._fpuEnabled") {
    return kPartApp;
  }
  if (name.starts_with("runtime.") || name.starts_with("runtime/") ||
      name.starts_with("__sigo_") || name.starts_with("sigo_")) {
    return kPartRuntime;
  }
  if (name.starts_with("pkg.si-go.dev/chip/") ||
      name.starts_with("pkg.si-go.dev/board/") ||
      name.starts_with("pkg.si-go.dev/drivers/")) {
    return kPartChip;
  }
  return kPartStdlib;
}

bool isUnscopedHelperGlobal(const llvm::GlobalValue &gv) {
  llvm::StringRef name = gv.getName();
  if (name.starts_with("llvm.") || name == "main" || name == "__go_pkg_init" ||
      name.starts_with("type_") || name.starts_with("itab_") ||
      name.starts_with("__sigo_") || name.starts_with("sigo_")) {
    return false;
  }
  return gv.hasLocalLinkage() && !name.contains('.');
}

// Collects all GlobalValue symbols referenced by a Constant expression tree.
void collectReferencedGlobals(const llvm::Constant *C,
                              llvm::DenseSet<const llvm::Constant *> &visited,
                              llvm::SmallVectorImpl<llvm::GlobalValue *> &out) {
  if (!C || !visited.insert(C).second)
    return;
  if (auto *gv = llvm::dyn_cast<llvm::GlobalValue>(const_cast<llvm::Constant *>(C))) {
    out.push_back(gv);
    return;
  }
  for (unsigned i = 0, e = C->getNumOperands(); i < e; ++i) {
    if (auto *subC = llvm::dyn_cast<llvm::Constant>(C->getOperand(i)))
      collectReferencedGlobals(subC, visited, out);
  }
}

void collectAllGlobalRefs(llvm::GlobalValue &gv,
                          llvm::SmallVectorImpl<llvm::GlobalValue *> &out) {
  llvm::DenseSet<const llvm::Constant *> visited;
  if (auto *F = llvm::dyn_cast<llvm::Function>(&gv)) {
    for (llvm::BasicBlock &BB : *F) {
      for (llvm::Instruction &I : BB) {
        for (llvm::Value *op : I.operands()) {
          if (auto *C = llvm::dyn_cast<llvm::Constant>(op))
            collectReferencedGlobals(C, visited, out);
        }
      }
    }
    if (F->hasPersonalityFn())
      collectReferencedGlobals(F->getPersonalityFn(), visited, out);
  } else if (auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(&gv)) {
    if (GV->hasInitializer())
      collectReferencedGlobals(GV->getInitializer(), visited, out);
  } else if (auto *GA = llvm::dyn_cast<llvm::GlobalAlias>(&gv)) {
    if (auto *aliasee = GA->getAliasee())
      collectReferencedGlobals(aliasee, visited, out);
  }
}

} // namespace

extern "C" int mlirGoSplitLLVMModuleToPartitions(
    void *llvmModuleRef, const char *cfgKey, MlirGoLLVMPartition *outParts,
    int maxParts) {
  if (!llvmModuleRef || !outParts || maxParts < kNumPartitions)
    return -1;

  llvm::Module *M =
      llvm::unwrap(reinterpret_cast<LLVMModuleRef>(llvmModuleRef));
  if (!M)
    return -1;

  // Ensure every defined GlobalValue has a unique non-empty name so cross-
  // partition external declarations can resolve cleanly at link time.
  unsigned anonIdx = 0;
  for (llvm::Function &F : *M) {
    if (!F.isDeclaration() && F.getName().empty())
      F.setName("sigo_anon_fn_" + llvm::Twine(anonIdx++));
  }
  for (llvm::GlobalVariable &GV : M->globals()) {
    if (!GV.isDeclaration() && GV.getName().empty())
      GV.setName("sigo_anon_gv_" + llvm::Twine(anonIdx++));
  }
  for (llvm::GlobalAlias &GA : M->aliases()) {
    if (GA.getName().empty())
      GA.setName("sigo_anon_ga_" + llvm::Twine(anonIdx++));
  }

  // First pass: assign primary partitions by symbol name.
  llvm::DenseMap<const llvm::GlobalValue *, int> partOf;
  llvm::SmallVector<llvm::GlobalValue *> deferredHelpers;

  for (llvm::Function &F : *M) {
    if (F.isDeclaration())
      continue;
    if (isUnscopedHelperGlobal(F))
      deferredHelpers.push_back(&F);
    else
      partOf[&F] = classifyPrimaryName(F.getName());
  }
  for (llvm::GlobalVariable &GV : M->globals()) {
    if (GV.isDeclaration())
      continue;
    if (isUnscopedHelperGlobal(GV))
      deferredHelpers.push_back(&GV);
    else
      partOf[&GV] = classifyPrimaryName(GV.getName());
  }
  for (llvm::GlobalAlias &GA : M->aliases()) {
    if (auto *baseObj = GA.getAliaseeObject()) {
      auto it = partOf.find(baseObj);
      partOf[&GA] = (it != partOf.end()) ? it->second
                                         : classifyPrimaryName(GA.getName());
    } else {
      partOf[&GA] = classifyPrimaryName(GA.getName());
    }
  }

  // Assign unscoped local helpers (string literals, call wrappers, closures) to
  // the partition of their user(s) so main's strings/closures never dirty stdlib.
  llvm::DenseMap<const llvm::GlobalValue *, int> helperOwner;
  auto recordRefsFrom = [&](llvm::GlobalValue &user, int userPart) {
    llvm::SmallVector<llvm::GlobalValue *> refs;
    collectAllGlobalRefs(user, refs);
    for (llvm::GlobalValue *ref : refs) {
      if (partOf.contains(ref))
        continue;
      auto [it, inserted] = helperOwner.try_emplace(ref, userPart);
      if (!inserted && userPart < it->second)
        it->second = userPart;
    }
  };
  for (llvm::Function &F : *M) {
    if (auto it = partOf.find(&F); it != partOf.end())
      recordRefsFrom(F, it->second);
  }
  for (llvm::GlobalVariable &GV : M->globals()) {
    if (auto it = partOf.find(&GV); it != partOf.end())
      recordRefsFrom(GV, it->second);
  }
  for (llvm::GlobalValue *h : deferredHelpers) {
    auto it = helperOwner.find(h);
    partOf[h] = (it != helperOwner.end()) ? it->second : kPartStdlib;
  }

  // Promote any local-linkage GlobalValue referenced from a different partition
  // (or by llvm.* special globals in app) to external + hidden visibility so
  // ld.lld resolves cross-partition references cleanly.
  auto promoteCrossRefs = [&](llvm::GlobalValue &user) {
    auto uIt = partOf.find(&user);
    if (uIt == partOf.end())
      return;
    const int userPart = uIt->second;
    llvm::SmallVector<llvm::GlobalValue *> refs;
    collectAllGlobalRefs(user, refs);
    for (llvm::GlobalValue *ref : refs) {
      auto rIt = partOf.find(ref);
      if (rIt == partOf.end() || rIt->second == userPart)
        continue;
      if (ref->hasLocalLinkage() && !ref->getName().starts_with("llvm.")) {
        ref->setLinkage(llvm::GlobalValue::ExternalLinkage);
        ref->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
    }
  };
  for (llvm::Function &F : *M) {
    if (!F.isDeclaration())
      promoteCrossRefs(F);
  }
  for (llvm::GlobalVariable &GV : M->globals()) {
    if (!GV.isDeclaration())
      promoteCrossRefs(GV);
  }
  for (llvm::GlobalAlias &GA : M->aliases()) {
    promoteCrossRefs(GA);
  }

  // Promote PrivateLinkage globals carrying DWARF debug info to InternalLinkage
  // so their ELF .symtab entry retains the linkage name instead of an
  // assembler-temporary `.L` label.
  for (llvm::GlobalVariable &GV : M->globals()) {
    if (!GV.isDeclaration() && GV.hasPrivateLinkage() &&
        GV.hasMetadata(llvm::LLVMContext::MD_dbg) &&
        !GV.getName().starts_with("llvm.")) {
      GV.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
  }

  // Track which partitions have at least one defined symbol.
  bool partNonEmpty[kNumPartitions] = {false, false, false, false};
  for (const auto &kv : partOf) {
    if (kv.second >= 0 && kv.second < kNumPartitions)
      partNonEmpty[kv.second] = true;
  }

  // Build name -> partition map for fast lookup on cloned modules.
  llvm::StringMap<int> namePart;
  for (const auto &kv : partOf) {
    namePart[kv.first->getName()] = kv.second;
  }

  int count = 0;
  llvm::StringRef cfgRef(cfgKey ? cfgKey : "");

  for (int p = 0; p < kNumPartitions; ++p) {
    if (!partNonEmpty[p])
      continue;

    std::unique_ptr<llvm::Module> partMod = llvm::CloneModule(*M);

    // Strip non-partition definitions into external declarations.
    for (llvm::Function &F : *partMod) {
      if (F.isDeclaration())
        continue;
      auto it = namePart.find(F.getName());
      const int owner = (it != namePart.end()) ? it->second : kPartStdlib;
      if (owner != p) {
        F.deleteBody();
        F.setSubprogram(nullptr);
        F.setComdat(nullptr);
        F.setPersonalityFn(nullptr);
        F.setLinkage(llvm::GlobalValue::ExternalLinkage);
      }
    }

    llvm::SmallVector<llvm::GlobalVariable *> gvsToErase;
    for (llvm::GlobalVariable &GV : partMod->globals()) {
      if (GV.isDeclaration())
        continue;
      auto it = namePart.find(GV.getName());
      const int owner = (it != namePart.end()) ? it->second : kPartStdlib;
      if (owner != p) {
        GV.eraseMetadata(llvm::LLVMContext::MD_dbg);
        if (GV.getName().starts_with("llvm.")) {
          gvsToErase.push_back(&GV);
        } else {
          GV.setInitializer(nullptr);
          GV.setComdat(nullptr);
          GV.setSection("");
          GV.setLinkage(llvm::GlobalValue::ExternalLinkage);
        }
      }
    }
    for (llvm::GlobalVariable *GV : gvsToErase)
      GV->eraseFromParent();

    llvm::SmallVector<llvm::GlobalAlias *> aliasesToErase;
    for (llvm::GlobalAlias &GA : partMod->aliases()) {
      auto it = namePart.find(GA.getName());
      const int owner = (it != namePart.end()) ? it->second : kPartStdlib;
      if (owner != p) {
        if (!GA.use_empty()) {
          if (auto *ft = llvm::dyn_cast<llvm::FunctionType>(GA.getValueType())) {
            auto *decl = llvm::Function::Create(
                ft, llvm::GlobalValue::ExternalLinkage, GA.getAddressSpace(),
                "", partMod.get());
            decl->takeName(&GA);
            GA.replaceAllUsesWith(decl);
          } else {
            auto *decl = new llvm::GlobalVariable(
                *partMod, GA.getValueType(), false,
                llvm::GlobalValue::ExternalLinkage, nullptr, "", nullptr,
                GA.getThreadLocalMode(), GA.getAddressSpace());
            decl->takeName(&GA);
            GA.replaceAllUsesWith(decl);
          }
        }
        aliasesToErase.push_back(&GA);
      }
    }
    for (llvm::GlobalAlias *GA : aliasesToErase)
      GA->eraseFromParent();

    // Prune unused external declarations so edits in other partitions do not
    // alter this partition's bitcode hash.
    bool changed = true;
    while (changed) {
      changed = false;
      for (llvm::Function &F : llvm::make_early_inc_range(*partMod)) {
        if (F.isDeclaration() && F.use_empty()) {
          F.eraseFromParent();
          changed = true;
        }
      }
      for (llvm::GlobalVariable &GV :
           llvm::make_early_inc_range(partMod->globals())) {
        if (GV.isDeclaration() && GV.use_empty()) {
          GV.eraseFromParent();
          changed = true;
        }
      }
    }

    // Serialize partition module to LLVM bitcode and hash it with cfgKey.
    llvm::SmallString<0> bcBuf;
    llvm::raw_svector_ostream bcOS(bcBuf);
    llvm::WriteBitcodeToFile(*partMod, bcOS);

    llvm::SHA256 hasher;
    hasher.update("llvm-part-v1");
    hasher.update(llvm::StringRef("\0", 1));
    hasher.update(cfgRef);
    hasher.update(llvm::StringRef("\0", 1));
    hasher.update(bcBuf);
    auto digest = hasher.final();
    std::string hex = llvm::toHex(digest, /*LowerCase=*/true);

    MlirGoLLVMPartition &dst = outParts[count++];
    dst.partIndex = p;
    std::memcpy(dst.hashHex, hex.c_str(), 64);
    dst.hashHex[64] = '\0';
    dst.bcLen = bcBuf.size();
    dst.bcData = std::malloc(bcBuf.size());
    if (dst.bcData && bcBuf.size() > 0)
      std::memcpy(dst.bcData, bcBuf.data(), bcBuf.size());
  }

  return count;
}

extern "C" void mlirGoFreeLLVMPartitions(MlirGoLLVMPartition *parts,
                                         int count) {
  if (!parts)
    return;
  for (int i = 0; i < count; ++i) {
    if (parts[i].bcData) {
      std::free(parts[i].bcData);
      parts[i].bcData = nullptr;
      parts[i].bcLen = 0;
    }
  }
}

extern "C" void *mlirGoParseLLVMBitcodeInContext(void *llvmCtxRef,
                                                 const void *data, size_t len) {
  if (!llvmCtxRef || !data || len == 0)
    return nullptr;
  llvm::LLVMContext *ctx =
      llvm::unwrap(reinterpret_cast<LLVMContextRef>(llvmCtxRef));
  llvm::MemoryBufferRef buf(
      llvm::StringRef(reinterpret_cast<const char *>(data), len), "part.bc");
  auto expectedMod = llvm::parseBitcodeFile(buf, *ctx);
  if (!expectedMod) {
    llvm::consumeError(expectedMod.takeError());
    return nullptr;
  }
  llvm::Module *mod = expectedMod->release();
  // Prune non-owned DIGlobalVariableExpression entries from each DICompileUnit
  // inside this partition's private LLVMContext (without removing any
  // DICompileUnit from llvm.dbg.cu, since inlined !dbg locations may still
  // reference them).
  if (llvm::NamedMDNode *dbgCUs = mod->getNamedMetadata("llvm.dbg.cu")) {
    llvm::DenseSet<const llvm::DIGlobalVariableExpression *> liveGVEs;
    for (const llvm::GlobalVariable &GV : mod->globals()) {
      if (GV.isDeclaration())
        continue;
      llvm::SmallVector<llvm::DIGlobalVariableExpression *, 2> gves;
      GV.getDebugInfo(gves);
      for (llvm::DIGlobalVariableExpression *gve : gves)
        liveGVEs.insert(gve);
    }
    for (unsigned i = 0, e = dbgCUs->getNumOperands(); i < e; ++i) {
      auto *cu =
          llvm::dyn_cast_or_null<llvm::DICompileUnit>(dbgCUs->getOperand(i));
      if (!cu)
        continue;
      llvm::SmallVector<llvm::Metadata *, 8> filteredGVs;
      bool changedGVs = false;
      for (llvm::DIGlobalVariableExpression *gve : cu->getGlobalVariables()) {
        if (liveGVEs.contains(gve))
          filteredGVs.push_back(gve);
        else
          changedGVs = true;
      }
      if (changedGVs) {
        cu->replaceGlobalVariables(
            llvm::MDTuple::get(mod->getContext(), filteredGVs));
      }
    }
  }
  return llvm::wrap(mod);
}

extern "C" void *mlirGoCloneTargetMachine(void *targetMachine) {
  auto *tm = reinterpret_cast<llvm::TargetMachine *>(targetMachine);
  if (!tm)
    return nullptr;
  llvm::TargetMachine *cloned = tm->getTarget().createTargetMachine(
      tm->getTargetTriple(), tm->getTargetCPU(), tm->getTargetFeatureString(),
      tm->Options, tm->getRelocationModel(), tm->getCodeModel(),
      tm->getOptLevel());
  return reinterpret_cast<void *>(cloned);
}

extern "C" void mlirGoDisposeTargetMachine(void *targetMachine) {
  auto *tm = reinterpret_cast<llvm::TargetMachine *>(targetMachine);
  delete tm;
}
