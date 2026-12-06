# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2174 / 2246 (96.8%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 206 | 20 | 130 | 91.2% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1860 | 1665 | 1622 | 43 | 195 | 97.4% |
| **TOTAL** | **2581** | **2246** | **2174** | **72** | **335** | **96.8%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 2 |
| `errorcheck` | 16 |
| `qemu_build` | 2 |
| `qemu_run` | 52 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 20 | `qemu_run: timeout after 45s` | `fixedbugs/issue39541.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/issue33386.go` |
| 5 | `errorcheck: message mismatch` | `switch2.go` |
| 5 | `qemu_run: output mismatch` | `typeparam/issue50193.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/issue20789.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue42401.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue46725.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `tinyfin.go` |
| 2 | `qemu_build: signal: killed` | `nilptr2.go` |
| 2 | `qemu_run: exit status 1: panic: 0` | `fixedbugs/issue55122.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 2 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 1 | `qemu_run: exit status 1:` | `fixedbugs/issue5963.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: bad pointer read <addr>!` | `fixedbugs/issue13160.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: send on closed channel` | `stack.go` |
| 1 | `qemu_run: exit status 1: panic: sync: condition wait outside a goroutine` | `init1.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |
| 1 | `qemu_run: exit status 1: panic: yield stop` | `fixedbugs/issue71675.go` |
| 1 | `typecheck: issue4618.go:31: undefined: testing.AllocsPerRun` | `fixedbugs/issue4618.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `fixedbugs/issue39292.go` |
| 87 | `skip: buildtag` | `fixedbugs/issue14636.go` |
| 33 | `skip: unsupported:runtime_introspection` | `typeparam/issue58513.go` |
| 26 | `skip: meta_output` | `fixedbugs/issue5162.go` |
| 13 | `skip: upstream_skip` | `fixedbugs/issue9862.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue22781.go` |
| 9 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue21576.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue44732.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `intrinsic.go` |
| 3 | `skip: int_size` | `fixedbugs/issue23305.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `winbatch.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue8606b.go` |
| 2 | `skip: missing_stdlib:flag` | `chan/doubleselect.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue79274.go` |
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

