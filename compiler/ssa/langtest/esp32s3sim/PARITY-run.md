# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.5` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2183 / 2250 (97.0%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 207 | 19 | 130 | 91.6% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1864 | 1669 | 1630 | 39 | 195 | 97.7% |
| **TOTAL** | **2585** | **2250** | **2183** | **67** | **335** | **97.0%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 3 |
| `errorcheck` | 16 |
| `qemu_build` | 4 |
| `qemu_run` | 44 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 10 | `qemu_run: exit status 1:` | `chan/goroutines.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/bug274.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue13273.go` |
| 5 | `qemu_run: output mismatch` | `fixedbugs/issue15281.go` |
| 5 | `qemu_run: timeout after 9m0s` | `fixedbugs/issue24491b.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue42401.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue46725.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `deferfin.go` |
| 3 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-2809219386512857404/firmware-part-2.o:(function anon_func_67A56B08: ....` | `fixedbugs/issue8132.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-595159007808690563/firmware-part-2.o:(function zlangtest.tests_ctor: ...` | `cmplxdivide.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-7330217411108990147/firmware-part-3.o:(function main.main: .text.main...` | `bigmap.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: heap region overflowed by explicit sections` | `nilptr.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: panic: Ranger Send should have failed, but timed out` | `typeparam/chansimp.go` |
| 1 | `qemu_run: exit status 1: panic: _Ranger Send should have failed, but timed out` | `typeparam/chans.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |
| 1 | `qemu_run: exit status 1: panic: yield stop` | `fixedbugs/issue71675.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `bloop.go` |
| 87 | `skip: buildtag` | `checkbce.go` |
| 33 | `skip: unsupported:runtime_introspection` | `devirtualization_nil_panics.go` |
| 26 | `skip: meta_output` | `64bit.go` |
| 13 | `skip: upstream_skip` | `cmplxdivide1.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue18636.go` |
| 9 | `skip: missing_stdlib:os/exec` | `const7.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue11656.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `closure3.go` |
| 3 | `skip: int_size` | `fixedbugs/bug114.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `fixedbugs/bug387.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue6403.go` |
| 2 | `skip: missing_stdlib:flag` | `chan/doubleselect.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue62360.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue68415.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116.go` |
| 2 | `skip: unsupported_action:buildrundir` | `asmhdr.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `inline.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/ring` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |
| 1 | `skip: missing_stdlib:database/sql` | `typeparam/issue47896.go` |
| 1 | `skip: missing_stdlib:encoding/xml` | `typeparam/issue48318.go` |

