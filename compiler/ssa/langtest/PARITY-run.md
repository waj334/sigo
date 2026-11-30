# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2160 / 2238 (96.5%)** applicable tests passing (343 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 204 | 22 | 130 | 90.3% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 13 | 3 | 3 | 81.2% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 258 | 253 | 5 | 8 | 98.1% |
| `fixedbugs` | 1860 | 1659 | 1614 | 45 | 201 | 97.3% |
| **TOTAL** | **2581** | **2238** | **2160** | **78** | **343** | **96.5%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `errorcheck` | 16 |
| `qemu_build` | 3 |
| `qemu_run` | 59 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 19 | `qemu_run: exit status 1:` | `stackobj2.go` |
| 12 | `qemu_run: timeout after 45s` | `chan/goroutines.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/issue33386.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue22581.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 4 | `qemu_run: output mismatch` | `typeparam/issue48645a.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue47087.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue57823.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `fixedbugs/issue5493.go` |
| 3 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 2 | `qemu_build: signal: killed` | `nilptr.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld-22: error: section '.text' will not fit in region 'SSRAM1': overflowed by 100884004 bytes` | `fixedbugs/issue34395.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: [10485760/10485760]<addr>` | `fixedbugs/issue15281.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: bad pointer read <addr>!` | `fixedbugs/issue13160.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: sync: condition wait outside a goroutine` | `init1.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |
| 1 | `qemu_run: exit status 1: panic: yield stop` | `fixedbugs/issue71675.go` |

## Skipped Tests Breakdown

| Count | Reason | Example |
|---:|---|---|
| 110 | `skip: gc_flag` | `fixedbugs/issue52193.go` |
| 87 | `skip: buildtag` | `fixedbugs/issue71225.go` |
| 33 | `skip: unsupported:runtime_introspection` | `inline_literal.go` |
| 26 | `skip: meta_output` | `fixedbugs/bug447.go` |
| 13 | `skip: upstream_skip` | `linkx.go` |
| 10 | `skip: missing_stdlib:runtime/debug` | `fixedbugs/issue22083.go` |
| 9 | `skip: missing_stdlib:os/exec` | `fixedbugs/issue33555.go` |
| 6 | `skip: missing_stdlib:testing` | `fixedbugs/issue4667.go` |
| 6 | `skip: unsupported_action:runindir` | `fixedbugs/issue68526.go` |
| 5 | `skip: unsupported_action:errorcheckandrundir` | `intrinsic.go` |
| 3 | `skip: int_size` | `printbig.go` |
| 3 | `skip: missing_stdlib:path/filepath` | `fixedbugs/bug387.go` |
| 3 | `skip: missing_stdlib:syscall` | `fixedbugs/issue6403.go` |
| 2 | `skip: missing_stdlib:flag` | `fixedbugs/issue20298.go` |
| 2 | `skip: missing_stdlib:math/big` | `fixedbugs/issue62360.go` |
| 2 | `skip: missing_stdlib:regexp` | `fixedbugs/issue7690.go` |
| 2 | `skip: missing_stdlib:runtime/trace` | `fixedbugs/issue73748a.go` |
| 2 | `skip: missing_stdlib:text/tabwriter` | `fixedbugs/issue30116.go` |
| 2 | `skip: unsupported_action:buildrundir` | `retjmp.go` |
| 2 | `skip: unsupported_action:errorcheckwithauto` | `live.go` |
| 1 | `skip: missing_stdlib:/foo` | `import6.go` |
| 1 | `skip: missing_stdlib:container/ring` | `chan/sieve2.go` |
| 1 | `skip: missing_stdlib:crypto/md5` | `fixedbugs/bug257.go` |
| 1 | `skip: missing_stdlib:crypto/subtle` | `fixedbugs/issue59334.go` |
| 1 | `skip: missing_stdlib:database/sql` | `typeparam/issue47896.go` |

