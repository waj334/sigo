//go:build !riscv && !xtensa

package goarch

const (
	_ArchFamily          = ARM
	_DefaultPhysPageSize = 65536
	_PCQuantum           = 4
	_MinFrameSize        = 4
	_StackAlign          = PtrSize
)
