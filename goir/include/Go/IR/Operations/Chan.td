#ifndef GO_OPERATIONS_CHAN_TD
#define GO_OPERATIONS_CHAN_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoTypes.td"

include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// ChanOfStateOp
//===----------------------------------------------------------------------===//

def ChanOfStateOp : Go_Op<"chan.ofState", [Pure]> {
    let summary = "Channel header referencing a pre-allocated zero-initialized _chanState buffer";
    let description = [{
        The `go.chan.ofState` operation builds a `runtime._channel` header
        `{capacity, chanType, state}` pointing at a pre-allocated, 8-byte-aligned,
        zero-initialized backing buffer (`_chanState` + inline element buffer),
        without calling `runtime.channelMake`. Used by GlobalInitializerPass to
        promote package-level `make(chan T, N)` to static `.bss` storage.
    }];
    let arguments = (ins
        Go_Pointer:$state,
        I64Attr:$capacity
    );
    let results = (outs
        Go_Chan:$result
    );
    let assemblyFormat = [{
        `(` $state `:` type($state) `)` attr-dict `:` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// ChanRecvOp
//===----------------------------------------------------------------------===//

def ChanRecvOp : Go_Op<"chan.recv"> {
    let description = [{
        Channel receive operation.
    }];

    let arguments = (ins
        Go_Chan: $channel
    );

    let results = (outs
        Go_Type: $result,
        Optional<Go_Bool>:$ok
    );

    let assemblyFormat = [{
        $channel attr-dict-with-keyword `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// ChanSendOp
//===----------------------------------------------------------------------===//

def ChanSendOp : Go_Op<"chan.send", [
    DeclareOpInterfaceMethods<UntypedTypeResolverInterface, ["resolveOperandTypes"]>
]> {
    let description = [{
        Channel send operation.
    }];

    let arguments = (ins
        Go_Chan: $channel,
        Go_Type: $value
    );

    let assemblyFormat = [{
        $channel `,` $value attr-dict-with-keyword `:` `(` type($channel) `,` type($value) `)`
    }];
}

//===----------------------------------------------------------------------===//
// ChanRangeOp
//===----------------------------------------------------------------------===//

def ChanRangeOp : Go_Op<"chan.range", [
        DeclareOpInterfaceMethods<RangeOpInterface, [
            "getBodyBlock", "getExitBlock", "getValue", "verifyBodyBlockArgs"]>,
        Pure, Terminator]> {
    let description = [{
        Channel range operation.
    }];
    let arguments = (ins
        Go_Chan:$channel
    );
    let successors = (successor AnySuccessor:$bodyDest, AnySuccessor:$exitDest);
    let assemblyFormat = [{
        $channel `,` $bodyDest `,` $exitDest attr-dict `:` functional-type(operands, results)
    }];
    let extraClassDefinition = [{
        ::mlir::Block* ChanRangeOp::getBodyBlock() { return this->getBodyDest(); }
        ::mlir::Block* ChanRangeOp::getExitBlock() { return this->getExitDest(); }
    }];
}

//===----------------------------------------------------------------------===//
// ChanSelectOp
//===----------------------------------------------------------------------===//

def ChanSelectOp : Go_Op<"chan.select", [AttrSizedOperandSegments, Terminator]> {
    let arguments = (ins
        UnitAttr:$hasDefault,
        DenseBoolArrayAttr:$send,
        Variadic<Go_Chan>:$channel,
        Variadic<Go_Pointer>:$elem,
        Go_Pointer:$recvOk
    );
    let successors = (successor
        AnySuccessor:$defaultDest,
        AnySuccessor:$exitDest,
        VariadicSuccessor<AnySuccessor>:$caseDests
    );
    let assemblyFormat = [{
        `(` $channel `)` `(` $elem `)` $recvOk `[` $caseDests `]` $defaultDest `,` $exitDest attr-dict `:` functional-type(operands, results)
    }];
    let hasVerifier = 1;
}

#endif // GO_OPERATIONS_CHAN_TD