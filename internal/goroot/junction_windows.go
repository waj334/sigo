//go:build windows

package goroot

import (
	"fmt"
	"os/exec"
	"path/filepath"
)

// makeJunction creates the directory junction dst pointing at src. Unlike a
// directory symlink it needs no privilege, but it must name a local absolute
// path.
func makeJunction(src, dst string) error {
	absSrc, err := filepath.Abs(src)
	if err != nil {
		return err
	}
	out, err := exec.Command("cmd", "/c", "mklink", "/J", dst, absSrc).CombinedOutput()
	if err != nil {
		return fmt.Errorf("mklink /J %s %s: %w: %s", dst, absSrc, err, out)
	}
	return nil
}
