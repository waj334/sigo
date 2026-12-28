package goir

/*
#include <Go-c/mlir/Dialects.h>
*/
import "C"
import (
	"encoding/json"
	"unsafe"

	"pkg.si-go.dev/go-mlir/mlir"
)

// DiagnosticNote is an auxiliary note attached to an MLIR diagnostic (for
// example, where a conflicting borrow started or was last used).
type DiagnosticNote struct {
	File    string `json:"file,omitempty"`
	Line    int    `json:"line,omitempty"`
	Column  int    `json:"column,omitempty"`
	Message string `json:"message"`
}

// Diagnostic represents a structured diagnostic captured from MLIR passes.
type Diagnostic struct {
	File     string           `json:"file,omitempty"`
	Line     int              `json:"line,omitempty"`
	Column   int              `json:"column,omitempty"`
	Severity string           `json:"severity"`
	Message  string           `json:"message"`
	Notes    []DiagnosticNote `json:"notes,omitempty"`
}

// DiagnosticCapture holds an active MLIR diagnostic handler attached to a context.
type DiagnosticCapture struct {
	ctx    mlir.Context
	handle unsafe.Pointer
}

// BeginDiagnosticCapture attaches a structured diagnostic collector to ctx.
// Call End() to detach it and retrieve all captured diagnostics.
func BeginDiagnosticCapture(ctx mlir.Context) *DiagnosticCapture {
	return &DiagnosticCapture{
		ctx:    ctx,
		handle: C.mlirGoDiagnosticCaptureBegin(unwrapContext(ctx)),
	}
}

// End detaches the diagnostic handler from its context and returns every
// diagnostic captured while it was active.
func (c *DiagnosticCapture) End() []Diagnostic {
	if c == nil || c.handle == nil {
		return nil
	}
	raw := C.mlirGoDiagnosticCaptureEnd(unwrapContext(c.ctx), c.handle)
	c.handle = nil
	defer C.mlirStringRefDestroy(&raw)
	if raw.length == 0 || raw.data == nil {
		return nil
	}
	data := C.GoBytes(unsafe.Pointer(raw.data), C.int(raw.length))
	var diags []Diagnostic
	_ = json.Unmarshal(data, &diags)
	return diags
}

// LifetimePair maps one returned borrow index to one input parameter index.
type LifetimePair struct {
	Result int `json:"result"`
	Param  int `json:"param"`
}

// ReceiverOwnershipInfo describes a pointer-receiver method's mutability mode.
type ReceiverOwnershipInfo struct {
	Mode     string `json:"mode"`
	Explicit bool   `json:"explicit"`
}

// LifetimeOwnershipInfo describes a function's explicit or inferred return
// borrow lifetime mapping.
type LifetimeOwnershipInfo struct {
	Explicit bool           `json:"explicit"`
	Disjoint bool           `json:"disjoint"`
	Pairs    []LifetimePair `json:"pairs,omitempty"`
}

// FuncOwnershipMetadata is the raw per-go.func ownership metadata extracted
// from a GoIR module after BorrowCheckPass inference.
type FuncOwnershipMetadata struct {
	Symbol   string                 `json:"symbol"`
	File     string                 `json:"file,omitempty"`
	Line     int                    `json:"line,omitempty"`
	Column   int                    `json:"column,omitempty"`
	Safe     bool                   `json:"safe,omitempty"`
	Trusted  bool                   `json:"trusted,omitempty"`
	DropType string                 `json:"dropType,omitempty"`
	Receiver *ReceiverOwnershipInfo `json:"receiver,omitempty"`
	Lifetime *LifetimeOwnershipInfo `json:"lifetime,omitempty"`
}

// ExtractOwnershipMetadata extracts per-function ownership, receiver, and
// lifetime metadata (both explicit and inferred) from module.
func ExtractOwnershipMetadata(module mlir.Module) ([]FuncOwnershipMetadata, error) {
	raw := C.mlirGoExtractOwnershipMetadata(unwrapModule(module))
	defer C.mlirStringRefDestroy(&raw)
	if raw.length == 0 || raw.data == nil {
		return nil, nil
	}
	data := C.GoBytes(unsafe.Pointer(raw.data), C.int(raw.length))
	var out []FuncOwnershipMetadata
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, err
	}
	return out, nil
}
