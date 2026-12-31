package cgo

// Incomplete is used to mark a C type as incomplete (opaque) in Go.
// Embedding Incomplete prevents value comparison and signals that the type's
// size is unknown to Go.
type Incomplete struct {
	_ [0]func()
}
