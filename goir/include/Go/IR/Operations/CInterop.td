#ifndef GO_OPERATIONS_CINTEROP_TD
#define GO_OPERATIONS_CINTEROP_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoEnums.td"
include "Go/IR/GoTypes.td"

include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// go.c.call
//===----------------------------------------------------------------------===//

def CCallOp : Go_Op<"c.call"> {
    let summary = "Direct call to an external or bitcode-merged C function";
    let description = [{
        Invokes a C function by its exact C link symbol name with ABI, escape,
        readonly, variadic, and optional errno metadata. Lowered directly to
        `llvm.call` in LowerToLLVM without runtime wrapper overhead.
    }];

    let arguments = (ins
        StrAttr:$callee,
        Variadic<Go_Type>:$call_operands,
        OptionalAttr<UnitAttr>:$isVariadic,
        DefaultValuedAttr<I32Attr, "-1">:$fixedParamCount,
        DefaultValuedAttr<I64Attr, "0">:$noescapeMask,
        DefaultValuedAttr<I64Attr, "0">:$readonlyMask,
        OptionalAttr<UnitAttr>:$errnoOut);
    let results = (outs Variadic<Go_Type>:$results);
    let assemblyFormat = [{
        $callee `(` $call_operands `)` attr-dict `:` functional-type($call_operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.bitfield.load
//===----------------------------------------------------------------------===//

def CBitfieldLoadOp : Go_Op<"c.bitfield.load"> {
    let summary = "Load a C struct/union bitfield at exact byte and bit offsets";
    let arguments = (ins
        Go_Pointer:$ptr,
        I64Attr:$byteOffset,
        I32Attr:$bitOffset,
        I32Attr:$bitWidth,
        OptionalAttr<UnitAttr>:$isSigned,
        OptionalAttr<UnitAttr>:$isVolatile);
    let results = (outs Go_Integer:$result);
    let assemblyFormat = [{
        $ptr `[` $byteOffset `:` $bitOffset `,` $bitWidth `]`
        (`signed` $isSigned^)? (`volatile` $isVolatile^)?
        attr-dict-with-keyword `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.bitfield.store
//===----------------------------------------------------------------------===//

def CBitfieldStoreOp : Go_Op<"c.bitfield.store"> {
    let summary = "Store a value into a C struct/union bitfield using read-modify-write";
    let arguments = (ins
        Go_Integer:$value,
        Go_Pointer:$ptr,
        I64Attr:$byteOffset,
        I32Attr:$bitOffset,
        I32Attr:$bitWidth,
        OptionalAttr<UnitAttr>:$isVolatile);
    let assemblyFormat = [{
        $value `into` $ptr `[` $byteOffset `:` $bitOffset `,` $bitWidth `]`
        (`volatile` $isVolatile^)?
        attr-dict-with-keyword `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.byte_gep
//===----------------------------------------------------------------------===//

def CByteGEPOp : Go_Op<"c.byte_gep", [Pure]> {
    let summary = "Compute pointer to a C struct/union field by exact target byte offset";
    let arguments = (ins
        Go_Pointer:$ptr,
        I64Attr:$byteOffset);
    let results = (outs Go_Pointer:$result);
    let assemblyFormat = [{
        $ptr `[` $byteOffset `]` attr-dict `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.global
//===----------------------------------------------------------------------===//

def CGlobalOp : Go_Op<"c.global", [Pure]> {
    let summary = "Obtain the address of an external C global variable";
    let arguments = (ins
        StrAttr:$symbol,
        TypeAttr:$elementType,
        OptionalAttr<UnitAttr>:$isVolatile,
        OptionalAttr<UnitAttr>:$isConst);
    let results = (outs Go_Pointer:$result);
    let assemblyFormat = [{
        $symbol `:` $elementType (`volatile` $isVolatile^)? (`const` $isConst^)?
        attr-dict-with-keyword `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.trampoline
//===----------------------------------------------------------------------===//

def CTrampolineOp : Go_Op<"c.trampoline", [Pure]> {
    let summary = "Obtain a C-ABI callable function pointer for a non-capturing Go function";
    let arguments = (ins
        FlatSymbolRefAttr:$callee,
        TypeAttr:$signature);
    let results = (outs Go_Pointer:$result);
    let assemblyFormat = [{
        $callee `:` $signature attr-dict `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.cstring
//===----------------------------------------------------------------------===//

def CCStringOp : Go_Op<"c.cstring", [Pure]> {
    let summary = "Materialize a zero-allocation NUL-terminated C string pointer in .rodata";
    let arguments = (ins StrAttr:$value);
    let results = (outs Go_Pointer:$result);
    let assemblyFormat = [{
        $value attr-dict `:` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// go.c.va_start / go.c.va_end / go.c.va_copy / go.c.va_arg
//===----------------------------------------------------------------------===//

def CVaStartOp : Go_Op<"c.va_start"> {
    let summary = "Initialize a C va_list stack slot in a variadic function";
    let arguments = (ins Go_Pointer:$ap);
    let assemblyFormat = "$ap attr-dict `:` type($ap)";
}

def CVaEndOp : Go_Op<"c.va_end"> {
    let summary = "Finalize a C va_list stack slot before returning";
    let arguments = (ins Go_Pointer:$ap);
    let assemblyFormat = "$ap attr-dict `:` type($ap)";
}

def CVaCopyOp : Go_Op<"c.va_copy"> {
    let summary = "Copy a C va_list stack slot";
    let arguments = (ins Go_Pointer:$dst, Go_Pointer:$src);
    let assemblyFormat = "$dst `,` $src attr-dict `:` type($dst) `,` type($src)";
}

def CVaArgOp : Go_Op<"c.va_arg"> {
    let summary = "Extract the next variadic argument of the result type from a C va_list";
    let arguments = (ins Go_Pointer:$ap);
    let results = (outs Go_Type:$result);
    let assemblyFormat = "$ap attr-dict `:` type($ap) `->` type($result)";
}

#endif // GO_OPERATIONS_CINTEROP_TD
