//go:build !unix

package builder

import "os"

func acquireFileLock(*os.File) error { return nil }

func releaseFileLock(*os.File) {}
