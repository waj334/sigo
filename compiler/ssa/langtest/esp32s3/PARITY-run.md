# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.5` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2170 / 2250 (96.4%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 205 | 21 | 130 | 90.7% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1864 | 1669 | 1619 | 50 | 195 | 97.0% |
| **TOTAL** | **2585** | **2250** | **2170** | **80** | **335** | **96.4%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 3 |
| `errorcheck` | 16 |
| `qemu_build` | 6 |
| `qemu_run` | 55 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 15 | `qemu_run: exit status 1:` | `fixedbugs/issue78081.go` |
| 14 | `qemu_run: timeout after 3m0s` | `fixedbugs/issue79186.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/bug274.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue23664.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 4 | `qemu_run: output mismatch` | `typeparam/issue50193.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue47087.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue46725.go` |
| 2 | `qemu_build: Linking firmware image...ld.lld: error: DRAM overflowed into the boot stacks` | `fixedbugs/issue4353.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue32477.go` |
| 2 | `qemu_run: exit status 1: panic: not all finalizers are called` | `deferfin.go` |
| 2 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue73476.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-4221757957698728334/firmware.o:(function zlangtest.tests_ctor: .text....` | `cmplxdivide.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-6446374911840694016/firmware.o:(function main.main: .text.main.main+<...` | `bigmap.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-8691060693747257296/firmware.o:(function anon_func_6F5D4F23: .text.an...` | `fixedbugs/issue8132.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: section '.rodata' will not fit in region 'DROM': overflowed by 71313184 bytes` | `fixedbugs/issue34395.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: [10485760/10485760]<addr>` | `fixedbugs/issue15281.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: sync: condition wait outside a goroutine` | `init1.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `escape_unique.go` |
| 87 | `skip: buildtag` | `linkx_run.go` |
| 33 | `skip: unsupported:runtime_introspection` | `recover.go` |
| 26 | `skip: meta_output` | `fixedbugs/issue9604b.go` |
| 13 | `skip: upstream_skip` | `fixedbugs/issue31053.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue33724.go` |
| 9 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue26411.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue46653.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `fixedbugs/issue37837.go` |
| 3 | `skip: int_size` | `fixedbugs/bug114.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `winbatch.go` |
| 3 | `skip: missing_stdlib:syscall` | `sigchld.go` |
| 2 | `skip: missing_stdlib:flag` | `fixedbugs/issue20298.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue79274.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue68415.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116u.go` |
| 2 | `skip: unsupported_action:buildrundir` | `asmhdr.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `live.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/ring` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |
| 1 | `skip: missing_stdlib:database/sql` | `typeparam/issue47896.go` |
| 1 | `skip: missing_stdlib:encoding/xml` | `typeparam/issue48318.go` |

