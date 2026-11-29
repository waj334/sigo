package net

import "runtime"

//sigo:extern sysNanotime runtime.nanotime
func sysNanotime() uint64

// sys_arch_protect / sys_arch_unprotect — lwIP critical section port (NO_SYS=1).
// sys_prot_t is `int` in C (arch/cc.h); mapped to int32 here.

//go:export sysArchProtect sys_arch_protect
func sysArchProtect() int32 {
	return int32(runtime.DisableInterrupts())
}

//go:export sysArchUnprotect sys_arch_unprotect
func sysArchUnprotect(pval int32) {
	runtime.EnableInterrupts(uint32(pval))
}

// sys_now returns monotonic milliseconds elapsed; used by lwIP timeout
// management and must not jump when the system wall clock is synchronized.

//go:export sysNow sys_now
func sysNow() uint32 {
	return uint32(sysNanotime() / 1_000_000)
}
