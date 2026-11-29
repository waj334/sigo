package os

//sigo:extern runtimeExit _exit
func runtimeExit(code int)

// Exit causes the current program to exit with the given status code.
// Conventionally, code zero indicates success, non-zero an error. The program
// terminates immediately; deferred functions are not run.
//
// On bare-metal targets the status is reported to the host only when the
// platform supports it (for example over semihosting); otherwise the program
// halts.
func Exit(code int) {
	runtimeExit(code)
}
