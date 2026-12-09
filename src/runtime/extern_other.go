//go:build !arm && !riscv && !xtensa

package runtime

// GOARCH is the running program's architecture target.
const GOARCH = "unknown"
