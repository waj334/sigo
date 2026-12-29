# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2178 / 2246 (97.0%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 207 | 19 | 130 | 91.6% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1860 | 1665 | 1625 | 40 | 195 | 97.6% |
| **TOTAL** | **2581** | **2246** | **2178** | **68** | **335** | **97.0%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 2 |
| `errorcheck` | 16 |
| `qemu_build` | 4 |
| `qemu_run` | 46 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 11 | `qemu_run: timeout after 3m0s` | `fixedbugs/issue45045.go` |
| 7 | `errorcheck: missing error` | `syntax/topexpr.go` |
| 7 | `qemu_run: exit status 1:` | `fixedbugs/issue24547.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue22581.go` |
| 5 | `qemu_run: output mismatch` | `typeparam/issue50193.go` |
| 4 | `errorcheck: unexpected error` | `syntax/initvar.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue42401.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue54343.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `tinyfin.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue32477.go` |
| 2 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-2699965323034985775/firmware.o:(function zlangtest.tests_ctor: .text....` | `cmplxdivide.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-2978424773567798677/linker.ld:104: unable to move location counter (<...` | `nilptr.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-5257347965510454458/firmware.o:(function main.main: .text.main.main+<...` | `bigmap.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-7781885701298737263/firmware.o:(function anon_func_769F203F: .text.an...` | `fixedbugs/issue8132.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: panic: Ranger Send should have failed, but timed out` | `typeparam/chansimp.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: sync: condition wait outside a goroutine` | `init1.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |
| 1 | `qemu_run: exit status 1: panic: yield stop` | `fixedbugs/issue71675.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `escape_runtime_atomic.go` |
| 87 | `skip: buildtag` | `fixedbugs/issue47185.go` |
| 33 | `skip: unsupported:runtime_introspection` | `fixedbugs/issue21879.go` |
| 26 | `skip: meta_output` | `fixedbugs/issue10407.go` |
| 13 | `skip: upstream_skip` | `cmplxdivide1.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue33724.go` |
| 9 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue21576.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue68526.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `closure3.go` |
| 3 | `skip: int_size` | `printbig.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `fixedbugs/bug387.go` |
| 3 | `skip: missing_stdlib:syscall` | `sigchld.go` |
| 2 | `skip: missing_stdlib:flag` | `fixedbugs/issue20298.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue62360.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue7690.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116.go` |
| 2 | `skip: unsupported_action:buildrundir` | `retjmp.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `inline.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/ring` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |
| 1 | `skip: missing_stdlib:database/sql` | `typeparam/issue47896.go` |
| 1 | `skip: missing_stdlib:encoding/xml` | `typeparam/issue48318.go` |

