//go:build !arm && !riscv

package runtime

// GOARCH is the running program's architecture target.
const GOARCH = "unknown"
