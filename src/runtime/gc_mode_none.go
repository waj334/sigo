//go:build nogc

package runtime

const gcEnabled = false

//go:export startGC runtime.startGC
func startGC() {}
