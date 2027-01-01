#pragma once

#include "Go/IR/GoTypes.h"
#include "Go/Util.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>
#include <mlir/Conversion/LLVMCommon/TypeConverter.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Interfaces/DataLayoutInterfaces.h>
#include <mlir/Transforms/DialectConversion.h>

namespace mlir::go {
    class RuntimeTypeLookUp {
    public:
        mlir::Type lookupRuntimeType(llvm::StringRef type) const {
            auto it = this->m_typeMap.find(type);
            assert(it != this->m_typeMap.end());
            return it->second;
        }

        explicit RuntimeTypeLookUp(mlir::ModuleOp module);

    private:
        llvm::StringMap<mlir::Type> m_typeMap;
    };

    class CoreTypeConverter : public mlir::TypeConverter, public RuntimeTypeLookUp {
    public:
        explicit CoreTypeConverter(mlir::ModuleOp module);

        ~CoreTypeConverter() override = default;

        mlir::Type convertArray(ArrayType T) const;

        template<typename TYPE>
        void addRuntimeTypeConversion() {
            static_assert(std::is_base_of<mlir::Type, TYPE>::value, "T must be derived from mlir::Type");
            const mlir::Type converted = this->convertType(this->lookupRuntimeType(TYPE::getMnemonic()));
            this->addConversion([converted](TYPE) {
                return converted;
            });
        }

        template<typename TYPE>
        void ignoreType() {
            static_assert(std::is_base_of<mlir::Type, TYPE>::value, "T must be derived from mlir::Type");
            this->addConversion([=](TYPE T) {
                return T;
            });
        }

    private:
        llvm::DenseMap<llvm::hash_code, mlir::Type> m_namedStructMap;
    };

    struct CachedFuncMetadata {
        mlir::LLVM::LLVMFunctionType llvmFuncType;
        size_t numResults = 0;
        mlir::go::FunctionType originalType;
        mlir::go::FunctionType goFuncType;
        mlir::StringAttr promotedFrom;
        mlir::StringAttr methodId;
    };

    class LLVMTypeConverter : public mlir::LLVMTypeConverter, public RuntimeTypeLookUp {
    public:
        using GenericInstanceList = llvm::SmallVector<std::pair<std::string, CachedFuncMetadata>>;

        explicit LLVMTypeConverter(mlir::ModuleOp module, const mlir::LowerToLLVMOptions& options);

        mlir::Type convertPointer(PointerType T) const;

        mlir::ModuleOp getModule() const { return m_module; }
        const mlir::DataLayout& getMLIRDataLayout() const { return m_mlirDataLayout; }

        const CachedFuncMetadata* lookupFuncMetadata(llvm::StringRef name) const {
            auto it = m_funcMetadata.find(name);
            return it != m_funcMetadata.end() ? &it->second : nullptr;
        }

        void registerFuncMetadata(llvm::StringRef name, const CachedFuncMetadata& meta) const {
            m_funcMetadata[name] = meta;
            m_moduleSymbols.insert(name);
        }

        const GenericInstanceList* lookupGenericInstances(llvm::StringRef baseName) const {
            auto it = m_genericInstances.find(baseName);
            return it != m_genericInstances.end() ? &it->second : nullptr;
        }

        mlir::LLVM::GlobalOp lookupLLVMGlobal(llvm::StringRef name) const {
            auto it = m_llvmGlobals.find(name);
            return it != m_llvmGlobals.end() ? it->second : mlir::LLVM::GlobalOp();
        }

        void registerLLVMGlobal(llvm::StringRef name, mlir::LLVM::GlobalOp globalOp) const {
            m_llvmGlobals[name] = globalOp;
            m_moduleSymbols.insert(name);
        }

        bool hasSymbol(llvm::StringRef name) const {
            return m_moduleSymbols.contains(name);
        }

        void registerSymbol(llvm::StringRef name) const {
            m_moduleSymbols.insert(name);
        }

        /// Assigns a dense, collision-free, deterministic 16-bit method ID for
        /// (name, inputs, outputs) across the module.
        uint16_t getOrAssignMethodID(
            llvm::StringRef name,
            mlir::TypeRange inputs,
            mlir::TypeRange outputs) const {
            const std::string key = formatMethodKey(name, inputs, outputs);
            auto [it, inserted] = m_methodIDs.try_emplace(key, 0);
            if (inserted) {
                assert(m_nextMethodID < 0xFFFF && "exceeded 65535 distinct method signatures in module");
                it->second = ++m_nextMethodID;
            }
            return it->second;
        }

        /// Looks up an already-assigned 16-bit method ID without mutating the table.
        std::optional<uint16_t> lookupMethodID(
            llvm::StringRef name,
            mlir::TypeRange inputs,
            mlir::TypeRange outputs) const {
            const std::string key = formatMethodKey(name, inputs, outputs);
            auto it = m_methodIDs.find(key);
            if (it != m_methodIDs.end()) {
                return it->second;
            }
            return std::nullopt;
        }

        void recordCalledInterfaceMethod(uint16_t id) const {
            m_calledMethodIDs.insert(id);
        }

        const llvm::DenseSet<uint16_t>& getCalledInterfaceMethods() const {
            return m_calledMethodIDs;
        }

        void registerStaticItab(mlir::LLVM::GlobalOp globalOp) const {
            m_staticItabs.push_back(globalOp);
        }

        llvm::ArrayRef<mlir::LLVM::GlobalOp> getStaticItabs() const {
            return m_staticItabs;
        }

        template<typename TYPE>
        void addRuntimeTypeConversion() {
            static_assert(std::is_base_of<mlir::Type, TYPE>::value, "T must be derived from mlir::Type");
            const mlir::Type converted = this->convertType(this->lookupRuntimeType(TYPE::getMnemonic()));
            this->addConversion([converted](TYPE) {
                return converted;
            });
        }

    private:
        mlir::ModuleOp m_module;
        mlir::DataLayout m_mlirDataLayout;
        llvm::DenseMap<mlir::Type, mlir::Type> m_typeMap;
        mutable llvm::StringMap<CachedFuncMetadata> m_funcMetadata;
        mutable llvm::StringMap<GenericInstanceList> m_genericInstances;
        mutable llvm::StringMap<mlir::LLVM::GlobalOp> m_llvmGlobals;
        mutable llvm::StringSet<> m_moduleSymbols;
        mutable llvm::StringMap<uint16_t> m_methodIDs;
        mutable uint16_t m_nextMethodID = 0;
        mutable llvm::DenseSet<uint16_t> m_calledMethodIDs;
        mutable llvm::SmallVector<mlir::LLVM::GlobalOp> m_staticItabs;
    };
}
