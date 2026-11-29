package runtime

import "unsafe"

//sigo:extern abort runtime.abort
func abort()

//sigo:extern exec runtime.exec
func exec(args, fn unsafe.Pointer)

// platformExit ends the program with the given status. Platforms that can
// report a status to a host (e.g. over semihosting) export a strong
// runtime.platformExit; this default halts like abort.
//
//sigo:export platformExit runtime.platformExit
//sigo:linkage platformExit weak
func platformExit(code int) {
	abort()
}

// exit backs os.Exit and the C library's _exit.
//
//sigo:export exit _exit
func exit(code int) {
	platformExit(code)
}
