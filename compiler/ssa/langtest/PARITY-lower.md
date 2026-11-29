# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `lower`
- **Overall parity:** **1535 / 2252 (68.2%)** applicable tests passing (329 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 232 | 106 | 126 | 124 | 45.7% |
| `ken` | 40 | 40 | 28 | 12 | 0 | 70.0% |
| `interface` | 21 | 20 | 12 | 8 | 1 | 60.0% |
| `chan` | 19 | 16 | 8 | 8 | 3 | 50.0% |
| `syntax` | 19 | 19 | 1 | 18 | 0 | 5.3% |
| `typeparam` | 266 | 249 | 157 | 92 | 17 | 63.1% |
| `fixedbugs` | 1860 | 1676 | 1223 | 453 | 184 | 73.0% |
| **TOTAL** | **2581** | **2252** | **1535** | **717** | **329** | **68.2%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `parse` | 3 |
| `typecheck` | 143 |
| `errorcheck` | 174 |
| `ssa` | 273 |
| `mlir_verify` | 80 |
| `goir_lower` | 42 |
| `llvm_verify` | 2 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 97 | `errorcheck: unexpected error` | `char_lit1.go` |
| 73 | `ssa: crash: failure while emitting *ast.KeyValueExpr: unreachable` | `append.go` |
| 52 | `errorcheck: message mismatch` | `bombad.go` |
| 31 | `ssa: crash: failure while emitting *ast.CallExpr: unhandled` | `closure5.go` |
| 24 | `errorcheck: missing error` | `alias.go` |
| 17 | `ssa: crash: failure while emitting *ast.Ident: value is nil` | `chan/sieve1.go` |
| 14 | `ssa: crash: failure while emitting *ast.BinaryExpr: unhandled comparison predicate type` | `fixedbugs/bug151.go` |
| 12 | `ssa: crash: failure while emitting *ast.IndexExpr: unhandled` | `fixedbugs/issue79812.go` |
| 9 | `ssa: error: assertion "!NodePtr->isKnownSentinel()" failed in function reference llvm::ilist_iterator<llvm::ilist_detail::node_options<mlir::Oper...` | `fixedbugs/bug446.go` |
| 8 | `mlir_verify: error: assertion "isIntOrFloat() && "only integers and floats have a bitwidth"" failed in function unsigned int mlir::Type::getIntOrFloatBit...` | `fixedbugs/bug275.go` |
| 8 | `ssa: crash: failure while emitting *ast.ReturnStmt: runtime error: index out of range [1] with length 1` | `alg.go` |
| 7 | `goir_lower: crash: SIGABRT: abort` | `fixedbugs/bug403.go` |
| 7 | `goir_lower: crash: SIGSEGV: segmentation violation` | `fixedbugs/bug301.go` |
| 7 | `ssa: crash: SIGSEGV: segmentation violation` | `fixedbugs/bug316.go` |
| 7 | `ssa: crash: failure while emitting *ast.CallExpr: len(callArgs) != signature.Params().Len()` | `fixedbugs/bug064.go` |
| 7 | `ssa: crash: failure while emitting *ast.CallExpr: unreachable` | `fixedbugs/bug271.go` |
| 7 | `ssa: crash: failure while emitting *ast.DeferStmt: unhandled` | `deferprint.go` |
| 6 | `ssa: crash: failure while emitting *ast.CompositeLit: unhandled` | `complit.go` |
| 5 | `ssa: timeout: timed out after 2m0s` | `ddd.go` |
| 4 | `ssa: crash: failure while emitting *ast.CallExpr: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/bug441.go` |
| 4 | `ssa: crash: failure while emitting *ast.SwitchStmt: unhandled switch comparison operand type` | `fixedbugs/issue15895.go` |
| 3 | `goir_lower: error: assertion "!getParent() && "already inserted into a block!"" failed in function void mlir::Block::insertBefore(Block *)` | `fixedbugs/issue19632.go` |
| 3 | `goir_lower: error: assertion "succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))" failed in function static ConcreteT mli...` | `fixedbugs/bug341.go` |
| 3 | `parse: cannot find package name in <file>` | `fixedbugs/bug050.go` |
| 3 | `ssa: crash: failure while emitting *ast.GoStmt: unhandled` | `fixedbugs/issue49240.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `bloop.go` |
| 87 | `skip: buildtag` | `checkbce.go` |
| 26 | `skip: meta_output` | `64bit.go` |
| 11 | `skip: missing_stdlib:log` | `fixedbugs/issue10066.go` |
| 10 | `skip: missing_stdlib:sort` | `fixedbugs/bug188.go` |
| 9 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue18636.go` |
| 9 | `skip: upstream_skip` | `cmplxdivide1.go` |
| 8 | `skip: missing_stdlib:io/ioutil` | `const7.go` |
| 6 | `skip: missing_stdlib:testing` | `fixedbugs/bug229.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue11656.go` |
| 5 | `skip: missing_stdlib:bufio` | `fixedbugs/bug345.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `closure3.go` |
| 3 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue33275_run.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue6403.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue62360.go` |
| 2 | `skip: missing_stdlib:path/filepath` | `fixedbugs/bug387.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue68415.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116.go` |
| 2 | `skip: unsupported_action:buildrundir` | `asmhdr.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `inline.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/heap` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |

