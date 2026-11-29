# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `lower`
- **Overall parity:** **1918 / 2252 (85.2%)** applicable tests passing (329 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 232 | 167 | 65 | 124 | 72.0% |
| `ken` | 40 | 40 | 38 | 2 | 0 | 95.0% |
| `interface` | 21 | 20 | 15 | 5 | 1 | 75.0% |
| `chan` | 19 | 16 | 12 | 4 | 3 | 75.0% |
| `syntax` | 19 | 19 | 1 | 18 | 0 | 5.3% |
| `typeparam` | 266 | 249 | 231 | 18 | 17 | 92.8% |
| `fixedbugs` | 1860 | 1676 | 1454 | 222 | 184 | 86.8% |
| **TOTAL** | **2581** | **2252** | **1918** | **334** | **329** | **85.2%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `parse` | 3 |
| `typecheck` | 104 |
| `errorcheck` | 173 |
| `goir_lower` | 52 |
| `llvm_verify` | 2 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 96 | `errorcheck: unexpected error` | `fixedbugs/issue41575.go` |
| 52 | `errorcheck: message mismatch` | `fixedbugs/issue43428.go` |
| 24 | `errorcheck: missing error` | `fixedbugs/issue42058a.go` |
| 15 | `goir_lower: crash: SIGSEGV: segmentation violation` | `fixedbugs/issue4316.go` |
| 8 | `goir_lower: crash: SIGABRT: abort` | `fixedbugs/issue64565.go` |
| 3 | `goir_lower: error: assertion "!getParent() && "already inserted into a block!"" failed in function void mlir::Block::insertBefore(Block *)` | `fixedbugs/issue60991.go` |
| 3 | `parse: cannot find package name in <file>` | `fixedbugs/issue4776.go` |
| 3 | `typecheck: b.go:7: could not import ./a (package ./a is not in SiGo stdlib)` | `fixedbugs/issue22941.go` |
| 2 | `goir_lower: GoIR lowering failed: loc("<file>":29:9): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.named<underlying = ...` | `typeparam/issue49027.go` |
| 2 | `goir_lower: error: assertion "!globalOp.getInitializerBlock() \|\| globalOp.getInitializerBlock()->empty()" failed in function ::mlir::LLVM::GlobalOp mlir...` | `fixedbugs/bug424.go` |
| 1 | `errorcheck: dependency: b.go:3: could not import ./a2 (package ./a2 is not in SiGo stdlib)` | `fixedbugs/issue16133.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":12:9): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.named<underlying = ...` | `typeparam/typeswitch2.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":13:12): error: ops with side effects not allowed in global initializers` | `fixedbugs/issue23298.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":15:2): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.named<underlying = ...` | `fixedbugs/issue23912.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":15:5): error: 'func.call' op operand type mismatch: expected operand type '!go.struct<main.E{}>', but pro...` | `fixedbugs/issue54348.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":16:2): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.struct<{(X !go.si),...` | `fixedbugs/bug468.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":17:15): error: ops with side effects not allowed in global initializers` | `fixedbugs/issue19201.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":18:10): error: 'llvm.add' op requires the same type for all operands and results` | `fixedbugs/issue48536.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":21:19): error: ops with side effects not allowed in global initializers` | `solitaire.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":225:80): error: 'func.call' op operand type mismatch: expected operand type '!go.struct<runtime._func{(f ...` | `typeparam/issue50485.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":25:2): error: type mismatch for bb argument #0 of successor #0` | `fixedbugs/issue22683.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":26:14): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.named<underlying =...` | `typeparam/pairimp.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":30:2): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.struct<{(x !go.si)}...` | `fixedbugs/bug277.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":32:14): error: failed to legalize operation 'go.bitcast': %N = "go.bitcast"(%N) : (!go.named<underlying =...` | `typeparam/pair.go` |
| 1 | `goir_lower: GoIR lowering failed: loc("<file>":33:36): error: ops with side effects not allowed in global initializers` | `noinit.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `fixedbugs/issue4099.go` |
| 87 | `skip: buildtag` | `fixedbugs/issue40954.go` |
| 26 | `skip: meta_output` | `fixedbugs/issue4909b.go` |
| 11 | `skip: missing_stdlib:log` | `fixedbugs/issue43942.go` |
| 10 | `skip: missing_stdlib:sort` | `typeparam/chans.go` |
| 9 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue7083.go` |
| 9 | `skip: upstream_skip` | `fixedbugs/issue4348.go` |
| 8 | `skip: missing_stdlib:io/ioutil` | `linkmain_run.go` |
| 6 | `skip: missing_stdlib:testing` | `fixedbugs/issue4618.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue44732.go` |
| 5 | `skip: missing_stdlib:bufio` | `fixedbugs/issue5089.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `intrinsic.go` |
| 3 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue52127.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue6403.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue62360.go` |
| 2 | `skip: missing_stdlib:path/filepath` | `fixedbugs/issue56990.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue68415.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116.go` |
| 2 | `skip: unsupported_action:buildrundir` | `retjmp.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `inline.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/heap` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |

