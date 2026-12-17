package goroot

import (
	"errors"
	"io"
	"os"
)

// Link modes, weakest last: how Stage populated a staged GOROOT. A staged
// symlink or hardlink follows edits to the source file; a copy doesn't, so a
// copied root goes stale on any edit (see Stamp).
const (
	ModeSymlink  = "symlink"
	ModeHardlink = "hardlink"
	ModeCopy     = "copy"
)

// symlink and junction are variables so tests can simulate a host without
// symlink privilege (Windows without Developer Mode).
var (
	symlink  = os.Symlink
	hardlink = os.Link
	junction = makeJunction
)

// linker stages files and directories, falling back from symlinks when the
// host refuses them, and records the weakest mode it had to use.
type linker struct {
	mode string
}

func (l *linker) downgrade(mode string) {
	rank := map[string]int{"": 0, ModeSymlink: 0, ModeHardlink: 1, ModeCopy: 2}
	if rank[mode] > rank[l.mode] {
		l.mode = mode
	}
}

// Mode returns the weakest link mode used so far.
func (l *linker) Mode() string {
	if l.mode == "" {
		return ModeSymlink
	}
	return l.mode
}

// file stages the regular file src at dst: a symlink, else a hardlink (same
// volume), else a copy. An existing dst is left alone.
func (l *linker) file(src, dst string) error {
	err := symlink(src, dst)
	if err == nil || errors.Is(err, os.ErrExist) {
		return err
	}
	if lErr := hardlink(src, dst); lErr == nil {
		l.downgrade(ModeHardlink)
		return nil
	} else if errors.Is(lErr, os.ErrExist) {
		return lErr
	}
	if cErr := copyFile(src, dst); cErr != nil {
		return errors.Join(err, cErr)
	}
	l.downgrade(ModeCopy)
	return nil
}

// dir stages the directory src at dst: a symlink, else a junction (Windows).
// An existing dst is left alone.
func (l *linker) dir(src, dst string) error {
	err := symlink(src, dst)
	if err == nil || errors.Is(err, os.ErrExist) {
		return err
	}
	if jErr := junction(src, dst); jErr != nil {
		return errors.Join(err, jErr)
	}
	return nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, info.Mode().Perm())
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	if err := out.Close(); err != nil {
		return err
	}
	// Keep the source's modification time so a copied root's fingerprint
	// can tell an edited source from an untouched one.
	return os.Chtimes(dst, info.ModTime(), info.ModTime())
}
