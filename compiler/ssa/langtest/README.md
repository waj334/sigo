# Go language parity suite

`TestGoLanguageSuite` (in `compiler/ssa/lang_test.go`) runs Go's own language
tests from `$(go env GOROOT)/test` through SiGo and tracks how many of them
SiGo handles. The tests are read from the installed Go toolchain; nothing is
vendored. Every test compiles against the real SiGo standard library (staged
GOROOT, no stubs).

## Stages

Each test is taken as far as the requested stage and records the step where it
stopped:

| Stage       | Steps                                                            |
|-------------|------------------------------------------------------------------|
| `typecheck` | `parse`, `typecheck`, `sigo_check`, `errorcheck`                 |
| `ssa`       | … `ssa` (GoIR generation), `mlir_verify`                         |
| `lower`     | … `goir_lower` (the `sigoc` GoIR pipeline), `llvm_verify`        |
| `run`       | … `qemu_build` (`sigoc build`), `qemu_run` (exit status, output) |

`errorcheck` tests stop after matching their `// ERROR` comments. In the `run`
stage, `run`/`rundir` tests are built for the QEMU `mps2-an500` platform
(`pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500`), executed under
`qemu-system-arm` with semihosting, and their output is compared with
`<test>.out`.

Tests run in worker subprocesses, so a crash or hang in MLIR/LLVM fails only
the test that caused it.

## Make targets

```
make test-lang                  # STAGE=lower by default
make test-lang-typecheck
make test-lang-ssa
make test-lang-lower
make test-lang-run              # needs qemu-system-arm and ../chip
make test-lang-update           # rewrite baseline-lower.tsv + PARITY-lower.md
make test-lang-run-update       # rewrite baseline-run.tsv + PARITY-run.md
```

Options: `SUITE=ken,chan`, `FILTER=closure`, `JOBS=8`, `GO_TEST_DIR=...`,
`FAIL_LOG=...` (defaults to `compiler/ssa/langtest/failures-<stage>.log`, written
in real time as failures occur), `LANG_ARGS="-lang-v"` (print every failure's
diagnostic), `LANG_ARGS="-lang-strict-xpass"`.

## Baselines

`baseline-<stage>.tsv` holds one sorted row per test:
`path  action  status  step  signature`. A run fails if a test the baseline
expects to pass at the requested stage now fails (a regression). A test that
the baseline expected to fail and that now passes is reported as `XPASS`; it
fails the run only with `-lang-strict-xpass`. The `typecheck` and `ssa` stages
are checked against `baseline-lower.tsv` using the recorded failure step.

After fixing the compiler, refresh the baseline with `make test-lang-update`
and commit the `.tsv` and `PARITY-*.md` changes. When updating from a partial
run (`SUITE`/`FILTER`), rows for tests that were not run are kept.

Each baseline records the Go version whose `$GOROOT/test` produced it (the
`# go:` header line). A run against a different Go version fails, since the
two test suites differ. To move to a new Go version, re-record every baseline
with a full update run under that version, and change `GO_VERSION` in
`.github/workflows/ci.yml` and `release.yml` to match.

`PARITY-<stage>.md` is generated: parity per suite, failures per pipeline step,
the most common failure signatures, and skip reasons (including standard
library packages SiGo does not provide yet).
