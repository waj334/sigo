# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.4` (`$GOROOT/test`)
- **Target stage:** `run`
- **Overall parity:** **2167 / 2246 (96.5%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 205 | 21 | 130 | 90.7% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 15 | 1 | 3 | 93.8% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 255 | 5 | 6 | 98.1% |
| `fixedbugs` | 1860 | 1665 | 1616 | 49 | 195 | 97.1% |
| **TOTAL** | **2581** | **2246** | **2167** | **79** | **335** | **96.5%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 2 |
| `errorcheck` | 16 |
| `qemu_build` | 6 |
| `qemu_run` | 55 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 15 | `qemu_run: exit status 1:` | `fixedbugs/bug424.go` |
| 14 | `qemu_run: timeout after 3m0s` | `chan/goroutines.go` |
| 7 | `errorcheck: missing error` | `fixedbugs/bug274.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue13273.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 4 | `qemu_run: output mismatch` | `fixedbugs/issue19040.go` |
| 3 | `qemu_run: exit status 1: panic: FAIL` | `fixedbugs/issue42401.go` |
| 3 | `qemu_run: exit status 1: panic: never GC'd` | `fixedbugs/issue46725.go` |
| 2 | `qemu_build: Linking firmware image...ld.lld: error: DRAM overflowed into the boot stacks` | `fixedbugs/issue4353.go` |
| 2 | `qemu_run: exit status 1: panic: heap object finalized at the wrong time` | `fixedbugs/issue27518b.go` |
| 2 | `qemu_run: exit status 1: panic: not all finalizers are called` | `deferfin.go` |
| 2 | `qemu_run: exit status 1: panic: runtime error: invalid memory address or nil pointer dereference` | `fixedbugs/issue72844.go` |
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

