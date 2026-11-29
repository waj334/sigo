# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `lower`
- **Overall parity:** **1972 / 2252 (87.6%)** applicable tests passing (329 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 232 | 179 | 53 | 124 | 77.2% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 16 | 4 | 1 | 80.0% |
| `chan` | 19 | 16 | 12 | 4 | 3 | 75.0% |
| `syntax` | 19 | 19 | 1 | 18 | 0 | 5.3% |
| `typeparam` | 266 | 249 | 240 | 9 | 17 | 96.4% |
| `fixedbugs` | 1860 | 1676 | 1484 | 192 | 184 | 88.5% |
| **TOTAL** | **2581** | **2252** | **1972** | **280** | **329** | **87.6%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `parse` | 3 |
| `typecheck` | 104 |
| `errorcheck` | 173 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 96 | `errorcheck: unexpected error` | `fixedbugs/issue41575.go` |
| 52 | `errorcheck: message mismatch` | `fixedbugs/issue43428.go` |
| 24 | `errorcheck: missing error` | `fixedbugs/issue42058a.go` |
| 3 | `parse: cannot find package name in <file>` | `fixedbugs/issue4776.go` |
| 3 | `typecheck: b.go:7: could not import ./a (package ./a is not in SiGo stdlib)` | `fixedbugs/bug478.go` |
| 1 | `errorcheck: dependency: b.go:3: could not import ./a2 (package ./a2 is not in SiGo stdlib)` | `fixedbugs/issue16133.go` |
| 1 | `typecheck: a.go:10: undefined: sync.RWMutex` | `typeparam/issue48454.go` |
| 1 | `typecheck: a.go:16: undefined: sync.Map` | `typeparam/issue48185b.go` |
| 1 | `typecheck: a.go:177: undefined: runtime.SetFinalizer` | `typeparam/orderedmapsimp.go` |
| 1 | `typecheck: a.go:19: undefined: runtime.Stack` | `fixedbugs/issue29919.go` |
| 1 | `typecheck: args.go:14: undefined: os.Args` | `args.go` |
| 1 | `typecheck: blank.go:115: undefined: os.Getenv` | `blank.go` |
| 1 | `typecheck: bug114.go:15: cannot use B32 (untyped int constant 4294967295) as int value in argument to built-in println (overflows)` | `fixedbugs/bug114.go` |
| 1 | `typecheck: bug260.go:28: undefined: os.Args` | `fixedbugs/bug260.go` |
| 1 | `typecheck: bug347.go:33: undefined: runtime.Caller` | `fixedbugs/bug347.go` |
| 1 | `typecheck: bug348.go:28: undefined: runtime.Caller` | `fixedbugs/bug348.go` |
| 1 | `typecheck: bug370.go:15: undefined: runtime.GOMAXPROCS` | `fixedbugs/bug370.go` |
| 1 | `typecheck: bug512.go:17: undefined: sync.WaitGroup` | `fixedbugs/bug512.go` |
| 1 | `typecheck: closure.go:84: undefined: runtime.GOMAXPROCS` | `closure.go` |
| 1 | `typecheck: cmp.go:51: undefined: os.Getenv` | `cmp.go` |
| 1 | `typecheck: cmplxdivide.go:31: undefined: tests` | `cmplxdivide.go` |
| 1 | `typecheck: const.go:96: undefined: os.Getenv` | `const.go` |
| 1 | `typecheck: ddd3.go:9: could not import ./ddd2 (package ./ddd2 is not in SiGo stdlib)` | `ddd2.go` |
| 1 | `typecheck: deferfin.go:23: undefined: runtime.Compiler` | `deferfin.go` |
| 1 | `typecheck: devirtualization_nil_panics.go:79: undefined: runtime.Callers` | `devirtualization_nil_panics.go` |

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

