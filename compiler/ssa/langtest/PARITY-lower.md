# SiGo Go Language Parity Report

- **Go test suite version:** `go1.27.5` (`$GOROOT/test`)
- **Target stage:** `lower`
- **Overall parity:** **2231 / 2250 (99.2%)** applicable tests passing (335 skipped)

## Parity by Suite

| Suite | Total | Applicable | Pass | XFail | Skip | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `core` | 356 | 226 | 225 | 1 | 130 | 99.6% |
| `ken` | 40 | 40 | 40 | 0 | 0 | 100.0% |
| `interface` | 21 | 20 | 20 | 0 | 1 | 100.0% |
| `chan` | 19 | 16 | 16 | 0 | 3 | 100.0% |
| `syntax` | 19 | 19 | 16 | 3 | 0 | 84.2% |
| `typeparam` | 266 | 260 | 260 | 0 | 6 | 100.0% |
| `fixedbugs` | 1864 | 1669 | 1654 | 15 | 195 | 99.1% |
| **TOTAL** | **2585** | **2250** | **2231** | **19** | **335** | **99.2%** |

## Failures by Pipeline Step

| Step | Count |
|---|---:|
| `typecheck` | 3 |
| `errorcheck` | 16 |

## Top Failure Signatures

| Count | Signature | Example |
|---:|---|---|
| 7 | `errorcheck: missing error` | `fixedbugs/bug274.go` |
| 5 | `errorcheck: message mismatch` | `fixedbugs/issue13273.go` |
| 4 | `errorcheck: unexpected error` | `fixedbugs/bug228.go` |
| 1 | `typecheck: issue4618.go:31: undefined: testing.AllocsPerRun` | `fixedbugs/issue4618.go` |
| 1 | `typecheck: issue4667.go:27: undefined: testing.AllocsPerRun` | `fixedbugs/issue4667.go` |
| 1 | `typecheck: issue81990.go:21: undefined: reflect.TypeFor` | `fixedbugs/issue81990.go` |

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

