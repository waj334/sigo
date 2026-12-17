//go:build !windows

package goroot

import "errors"

// makeJunction is Windows-only; elsewhere a directory symlink never needs a
// fallback.
func makeJunction(src, dst string) error {
	return errors.New("directory junctions are only available on Windows")
}
