//go:build !nogc

package runtime

const gcEnabled = true

//go:export startGC runtime.startGC
func startGC() {
	go gcmain()
}
