# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.5` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2177 / 2250 (96.8%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 206 | 20 | 130 | 91.2% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1864 | 1669 | 1625 | 44 | 195 | 97.4% |
| **TOTAL** | **2585** | **2250** | **2177** | **73** | **335** | **96.8%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 3 |
| `errorcheck` | 16 |
| `qemu_build` | 2 |
| `qemu_run` | 52 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 19 | `qemu_run: exit status 1:` | `chan/goroutines.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/bug274.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue13273.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 4 | `qemu_run: output mismatch` | `fixedbugs/issue19040.go` |
| 4 | `qemu_run: timeout after 2m15s` | `fixedbugs/issue24491b.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue42401.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue46725.go` |
| 3 | `qemu_run: exit status 1: panic: not all finalizers are called` | `deferfin.go` |
| 3 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: section '.bss' will not fit in region 'SSRAM23': overflowed by 264245360 bytes` | `nilptr.go` |
| 1 | `qemu_build: Linking firmware image...ld.lld: error: section '.text' will not fit in region 'SSRAM1': overflowed by 100718804 bytes` | `fixedbugs/issue34395.go` |
| 1 | `qemu_run: exit status 1: PATH is empty` | `env.go` |
| 1 | `qemu_run: exit status 1: [10485760/10485760]<addr>` | `fixedbugs/issue15281.go` |
| 1 | `qemu_run: exit status 1: panic: Ranger Send should have failed, but timed out` | `typeparam/chansimp.go` |
| 1 | `qemu_run: exit status 1: panic: _Ranger Send should have failed, but timed out` | `typeparam/chans.go` |
| 1 | `qemu_run: exit status 1: panic: argc` | `args.go` |
| 1 | `qemu_run: exit status 1: panic: bad liveness` | `stackobj3.go` |
| 1 | `qemu_run: exit status 1: panic: fail` | `mallocfin.go` |
| 1 | `qemu_run: exit status 1: panic: heap object never collected` | `stackobj.go` |
| 1 | `qemu_run: exit status 1: panic: mayMoreStack not called` | `maymorestack.go` |
| 1 | `qemu_run: exit status 1: panic: testfunc7` | `range4.go` |
| 1 | `qemu_run: exit status 1: panic: yield stop` | `fixedbugs/issue71675.go` |
| 1 | `typecheck: issue4618.go:31: undefined: testing.AllocsPerRun` | `fixedbugs/issue4618.go` |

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

