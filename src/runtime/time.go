package runtime

//sigo:export wake runtime.wake
//sigo:linkage wake weak
func wake(uint64) {
	// By default, this does nothing when the time package is not used by the program.
}

// checksleep is called from the platform's scheduler tick. The time package
// exports the real implementation; this default lets programs that do not
// use time (and so have no sleepers) link.
//
//sigo:export checksleep runtime.checksleep
//sigo:linkage checksleep weak
func checksleep(now uint64) {}
