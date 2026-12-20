#ifndef GO_IntegerType_TD
#define GO_IntegerType_TD

include "Go/IR/GoDialect.td"
include "Go/IR/GoEnums.td"

def UntypedType : GoDialect_Type<"Untyped", "untyped"> {
    let parameters = (ins
        Go_UntypedBasicKindAttr:$basicKind
    );

    let builders = [
        TypeBuilder<(ins "::mlir::go::UntypedBasicKind":$basicKind), [{
            return Base::get($_ctxt, ::mlir::go::UntypedBasicKindAttr::get($_ctxt, basicKind));
        }]>
    ];

    let extraClassDeclaration = [{
        static ::mlir::Type defaultType(MLIRContext* context, const mlir::go::UntypedBasicKind basicType);

        ::mlir::Type getDefaultType() const {
            return defaultType(this->getContext(), this->getBasicKind().getValue());
        }
    }];

    let extraClassDefinition = [{
        ::mlir::Type UntypedType::defaultType(MLIRContext* context, const mlir::go::UntypedBasicKind basicKind) {
            mlir::Type result;
            switch (basicKind)
            {
            case mlir::go::UntypedBasicKind::Complex:
                result = mlir::ComplexType::get(mlir::Float64Type::get(context));
                break;
            case mlir::go::UntypedBasicKind::Boolean:
                result = mlir::go::BooleanType::get(context);
                break;
            case mlir::go::UntypedBasicKind::Float:
                result = mlir::Float64Type::get(context);
                break;
            case mlir::go::UntypedBasicKind::Integer:
                result = mlir::go::IntegerType::get(context, mlir::go::IntegerType::Signed);
                break;
            case mlir::go::UntypedBasicKind::Rune:
                result = mlir::go::IntegerType::get(context, mlir::go::IntegerType::Signed, 32);
                break;
            case mlir::go::UntypedBasicKind::String:
                result = mlir::go::StringType::get(context);
                break;
            case mlir::go::UntypedBasicKind::Nil:
                // Untyped nil has no default type.
                break;
            }
            return result;
        }
    }];

    let hasCustomAssemblyFormat = 1;
}

def BooleanType : GoDialect_Type<"Boolean", "bool", [
            DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
                            ["getTypeSize", "getTypeSizeInBits", "getABIAlignment", "getPreferredAlignment"]>
        ]> {
    let extraClassDefinition = [{
        ::llvm::TypeSize $cppClass::getTypeSizeInBits(const DataLayout &dataLayout,
                                                                      DataLayoutEntryListRef params) const {
            return ::llvm::TypeSize::getFixed(8);
        }

        ::llvm::TypeSize $cppClass::getTypeSize(const DataLayout &dataLayout,
                                            DataLayoutEntryListRef params) const {
            return ::llvm::TypeSize::getFixed(1);
        }

        uint64_t $cppClass::getABIAlignment(const DataLayout &dataLayout,
                                                DataLayoutEntryListRef params) const {
            return 1;
        }

        uint64_t $cppClass::getPreferredAlignment(const DataLayout &dataLayout,
                                             DataLayoutEntryListRef params) const {
            return 1;
        }
    }];
}

def GoIntegerType : GoDialect_Type<"Integer", "integer", [
            DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
                            ["getTypeSize", "getTypeSizeInBits", "getABIAlignment", "getPreferredAlignment"]>
        ]> {
    let parameters = (ins
            "mlir::go::IntegerType::SignednessSemantics":$signedness,
            DefaultValuedParameter<"std::optional<unsigned>", "std::nullopt">:$width);
    let builders = [
        TypeBuilder<(ins "mlir::go::IntegerType::SignednessSemantics":$signedness,
                         CArg<"std::optional<unsigned>", "std::nullopt">:$width)>
    ];
    let extraClassDeclaration = [{
        /// Signedness semantics.
        enum SignednessSemantics : uint32_t {
          Signed,   /// Signed integer
          Unsigned, /// Unsigned integer
          Uintptr   /// Uintptr
        };

        /// Return true if this is a signed integer type.
        bool isSigned() const { return getSignedness() == Signed; }
        /// Return true if this is an unsigned integer type.
        bool isUnsigned() const { return getSignedness() == Unsigned || getSignedness() == Uintptr; }
        /// Return true if this is an pointer value.
        bool isUintptr() const { return getSignedness() == Uintptr; }

        /// Returns the integer type that prints as keyword (si, si32, ui8,
        /// uiptr, ...), or a null type when keyword names none.
        static IntegerType fromKeyword(::mlir::MLIRContext* context, ::llvm::StringRef keyword);
    }];

    let extraClassDefinition = [{
        ::llvm::TypeSize $cppClass::getTypeSizeInBits(const DataLayout &dataLayout,
                                                                      DataLayoutEntryListRef params) const {
            const auto width = this->getWidth();
            if (width.has_value()) {
                return ::llvm::TypeSize::getFixed(*width);
            }
            return ::llvm::TypeSize::getFixed(32);
        }

        ::llvm::TypeSize $cppClass::getTypeSize(const DataLayout &dataLayout,
                                            DataLayoutEntryListRef params) const {
            return ::llvm::TypeSize::getFixed(this->getTypeSizeInBits(dataLayout, params).getFixedValue() / 8);
        }

        uint64_t $cppClass::getABIAlignment(const DataLayout &dataLayout,
                                                DataLayoutEntryListRef params) const {
            const auto width = this->getWidth();
            if (width.has_value()) {
                auto T = mlir::IntegerType::get(this->getContext(), *width);
                return dataLayout.getTypeABIAlignment(T);
            } else {
                return ::llvm::TypeSize::getFixed(4);
            }
        }

        uint64_t $cppClass::getPreferredAlignment(const DataLayout &dataLayout,
                                             DataLayoutEntryListRef params) const {
            return this->getABIAlignment(dataLayout, params);
        }
    }];
    let skipDefaultBuilders = 1;
    let hasCustomAssemblyFormat = 1;
    let genVerifyDecl = 1;
}

#endif // GO_IntegerType_TD