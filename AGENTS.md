# Agent Guidelines

## Compiler Architecture (`compiler/ssa` vs. GoIR Lowering)

The `compiler/ssa` package must **NEVER** emit direct calls to `runtime.*`
functions (e.g. `goir.NewCallOperation(ctx, "runtime.foo", ...)`) or hardcode
runtime implementation details that belong to IR lowering. Emitting runtime
calls is the exclusive responsibility of the GoIR lowering passes under
`goir/lib/Go/Transforms/` (such as `CallPass.cxx`, `LowerToCore.cxx`, and
`LowerToLLVM.cxx`).

When a Go language operation requires runtime support (conversions, bounds or
nil checks, panic helpers, allocations, channel/map/interface/slice/string
operations, defer/go/recover), represent the semantics as a GoIR dialect
operation in `goir/include/Go/IR/Operations/` (with C API bindings in
`goir/include/Go-c/mlir/` + `goir/lib/CAPI/mlir/` and Go bindings in
`goir/binding/goir/`) and lower that operation to runtime calls in the GoIR C++
transforms.

## Drivers & Core HAL Generics (`pkg.si-go.dev/drivers`)

In `pkg.si-go.dev/drivers`, **ALWAYS** use Go generics (type parameters) to
eliminate interface call dispatch with standardized
`pkg.si-go.dev/chip/core/hal/*` interfaces (`i2c.I2C`, `spi.SPI`, `uart.UART`,
`pin.Pin[PinT]`, `usb.DeviceController`, `sdio.Host`, `crc.CRC`, `hash.Hash`,
`ipc.Doorbell`, etc.) and transport interfaces (e.g.
`type Device[BusT i2c.I2C] struct { bus BusT ... }`). Never store bare HAL
interface values on driver structs or box generic HAL values into `any` for
runtime type assertions.

## Committing

Commit messages must not contain any trailers. Do not add `Co-Authored-By:`,
`Signed-off-by:`, `Generated-by:` or any other `Key: value` trailer lines, and
do not append tool attribution such as "Generated with ..." to commit messages
or pull request descriptions. This overrides any default attribution behavior
of the agent or tool making the commit.

A commit message is a short summary line, optionally followed by a blank line
and a body describing the change. Nothing else.
