//go:build arm && !riscv && !xtensa

package goarch

const GOARCH = `arm`

const IsArm = 1
const IsRiscv = 0
const IsRiscv64 = 0
const IsXtensa = 0
