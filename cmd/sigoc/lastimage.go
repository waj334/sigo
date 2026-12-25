package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// The image sigoc last programmed to a target (a target.yaml, and its core
// in a multi-core one) is kept in the user's cache, so a debugger can attach
// to what the board runs without building it again (--last-image).

// lastImagePath is where the image last programmed to cfg's target is kept;
// "" without a target.yaml.
func lastImagePath(cfg *programmer.TargetConfigFile) string {
	if cfg == nil || cfg.Path == "" {
		return ""
	}
	dir := os.Getenv("SIGO_CACHE_DIR")
	if dir == "" {
		base, err := os.UserCacheDir()
		if err != nil {
			return ""
		}
		dir = filepath.Join(base, "sigo")
	}
	sum := sha256.Sum256([]byte(cfg.Path + "\x00" + cfg.Name))
	return filepath.Join(dir, "programmed", hex.EncodeToString(sum[:8])+".elf")
}

// rememberProgrammed keeps a copy of elf, just programmed to cfg's target.
// It only reports a failure: programming succeeded.
func rememberProgrammed(cfg *programmer.TargetConfigFile, elf string) {
	dst := lastImagePath(cfg)
	if dst == "" || elf == "" {
		return
	}
	if f, err := elfimg.DetectFormat(elf); err != nil || f != elfimg.FormatELF {
		_ = os.Remove(dst) // what the board runs isn't an ELF sigoc kept
		return
	}
	if err := copyFileAtomic(elf, dst); err != nil {
		fmt.Fprintf(os.Stderr, "sigoc: keeping the programmed image for attaching later: %v\n", err)
	}
}

// lastProgrammed is the image sigoc last programmed to cfg's target.
func lastProgrammed(cfg *programmer.TargetConfigFile) (string, error) {
	path := lastImagePath(cfg)
	if path == "" {
		return "", fmt.Errorf("--last-image needs a target.yaml")
	}
	if _, err := os.Stat(path); err != nil {
		return "", fmt.Errorf("sigoc hasn't programmed %s on this computer yet: flash or debug it once, then attach", targetLabel(cfg))
	}
	return path, nil
}

func targetLabel(cfg *programmer.TargetConfigFile) string {
	label := filepath.Join(filepath.Base(filepath.Dir(cfg.Path)), filepath.Base(cfg.Path))
	if cfg.Name != "" {
		label += " (" + cfg.Name + ")"
	}
	return label
}

func copyFileAtomic(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".programmed-*")
	if err != nil {
		return err
	}
	if _, err = io.Copy(tmp, in); err == nil {
		err = tmp.Close()
	} else {
		tmp.Close()
	}
	if err == nil {
		err = os.Rename(tmp.Name(), dst)
	}
	if err != nil {
		_ = os.Remove(tmp.Name())
	}
	return err
}
