# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.5` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2179 / 2250 (96.8%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 207 | 19 | 130 | 91.6% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1864 | 1669 | 1626 | 43 | 195 | 97.4% |
| **TOTAL** | **2585** | **2250** | **2179** | **71** | **335** | **96.8%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 3 |
| `errorcheck` | 16 |
| `qemu_build` | 4 |
| `qemu_run` | 48 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 10 | `qemu_run: timeout after 3m0s` | `chan/goroutines.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/issue13319.go` |
| 7 | `qemu_run: exit status 1:` | `fixedbugs/bug424.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue50372.go` |
| 5 | `qemu_run: output mismatch` | `typeparam/issue48645a.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue47087.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue54343.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `fixedbugs/issue5493.go` |
| 2 | `qemu_run: exit status 1: panic: 0` | `fixedbugs/issue55122.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 2 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-2142323468858193893/firmware.o:(function anon_func_428695A4: .text.an...` | `fixedbugs/issue8132.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-2884628835039050634/firmware.o:(function main.main: .text.main.main+<...` | `bigmap.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-4459152789727200022/linker.ld:104: unable to move location counter (<...` | `nilptr.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: <file>ache/go-build/sigo-build-5209333386554748370/firmware.o:(function zlangtest.tests_ctor: .text....` | `cmplxdivide.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: panic: Ranger Send should have failed, but timed out` | `typeparam/chansimp.go` |
| 1 | `qemu_run: exit status 1: panic: _Ranger Send should have failed, but timed out` | `typeparam/chans.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: sync: condition wait outside a goroutine` | `init1.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `fixedbugs/issue27557.go` |
| 87 | `skip: buildtag` | `fixedbugs/issue15002.go` |
| 33 | `skip: unsupported:runtime_introspection` | `fixedbugs/issue22662.go` |
| 26 | `skip: meta_output` | `rangegen.go` |
| 13 | `skip: upstream_skip` | `index.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue33724.go` |
| 9 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue33275_run.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue46653.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `fixedbugs/bug248.go` |
| 3 | `skip: int_size` | `fixedbugs/issue23305.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `fixedbugs/bug387.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue6403.go` |
| 2 | `skip: missing_stdlib:flag` | `fixedbugs/issue20298.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue79274.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue68415.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748b.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116u.go` |
| 2 | `skip: unsupported_action:buildrundir` | `asmhdr.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `inline.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/ring` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |
| 1 | `skip: missing_stdlib:database/sql` | `typeparam/issue47896.go` |
| 1 | `skip: missing_stdlib:encoding/xml` | `typeparam/issue48318.go` |

