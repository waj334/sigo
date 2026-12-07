package lwip

import "runtime"

//sigo:extern sysNanotime runtime.nanotime
func sysNanotime() uint64

//go:export sysArchProtect sys_arch_protect
func sysArchProtect() int32 {
	return int32(runtime.DisableInterrupts())
}

//go:export sysArchUnprotect sys_arch_unprotect
func sysArchUnprotect(pval int32) {
	runtime.EnableInterrupts(uint32(pval))
}

//go:export sysNow sys_now
func sysNow() uint32 {
	return uint32(sysNanotime() / 1_000_000)
}
