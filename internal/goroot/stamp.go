package goroot

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// StampFile is the name of the stamp StageStamped writes into a staged GOROOT.
const StampFile = ".sigo-version"

// Stamp records what a staged GOROOT was built from, so a tool such as an IDE
// can tell whether it must stage the directory again.
type Stamp struct {
	// Sigoc is the version of the sigoc that staged the directory.
	Sigoc string `json:"sigoc"`
	// SigoRoot and GoRoot are the merged source trees.
	SigoRoot string `json:"sigoRoot"`
	GoRoot   string `json:"goRoot"`
	// GoVersion is the host Go version, the first line of GOROOT/VERSION.
	GoVersion string `json:"goVersion"`
	// Mode is the weakest link mode used: symlink, hardlink or copy.
	Mode string `json:"mode"`
	// Fingerprint hashes index.yaml and the staged file set: names, plus
	// sizes and modification times unless Mode is symlink.
	Fingerprint string `json:"fingerprint"`
}

// Status values reported by CheckStamp.
const (
	StatusOK      = "ok"
	StatusMissing = "missing"
	StatusStale   = "stale"
)

// StageStamped stages a GOROOT at stageDir as Stage does, after removing any
// previous contents, then writes a Stamp naming sigocVersion.
func StageStamped(stageDir, sigoRoot, goRoot, sigocVersion string) (Stamp, error) {
	if err := os.RemoveAll(stageDir); err != nil {
		return Stamp{}, err
	}
	if err := os.MkdirAll(stageDir, os.ModePerm); err != nil {
		return Stamp{}, err
	}
	mode, err := stage(stageDir, sigoRoot, goRoot)
	if err != nil {
		return Stamp{}, err
	}
	st, err := ComputeStamp(sigoRoot, goRoot, sigocVersion, mode)
	if err != nil {
		return Stamp{}, err
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return Stamp{}, err
	}
	if err := os.WriteFile(filepath.Join(stageDir, StampFile), append(b, '\n'), 0o644); err != nil {
		return Stamp{}, err
	}
	return st, nil
}

// ReadStamp reads the Stamp of a staged GOROOT.
func ReadStamp(stageDir string) (Stamp, error) {
	var st Stamp
	b, err := os.ReadFile(filepath.Join(stageDir, StampFile))
	if err != nil {
		return st, err
	}
	err = json.Unmarshal(b, &st)
	return st, err
}

// CheckStamp reports whether the GOROOT staged at stageDir matches what
// staging sigoRoot and goRoot with sigocVersion would produce now: ok,
// missing (no stamp) or stale. It returns the stamp found, if any.
func CheckStamp(stageDir, sigoRoot, goRoot, sigocVersion string) (string, Stamp, error) {
	have, err := ReadStamp(stageDir)
	if errors.Is(err, fs.ErrNotExist) {
		return StatusMissing, have, nil
	}
	if err != nil {
		// An unreadable stamp means staging again.
		return StatusStale, have, nil
	}
	want, err := ComputeStamp(sigoRoot, goRoot, sigocVersion, have.Mode)
	if err != nil {
		return "", have, err
	}
	if have != want {
		return StatusStale, have, nil
	}
	return StatusOK, have, nil
}

// ComputeStamp returns the Stamp a GOROOT staged from sigoRoot and goRoot in
// mode would carry.
func ComputeStamp(sigoRoot, goRoot, sigocVersion, mode string) (Stamp, error) {
	st := Stamp{
		Sigoc:     sigocVersion,
		SigoRoot:  filepath.Clean(sigoRoot),
		GoRoot:    filepath.Clean(goRoot),
		GoVersion: readGoVersion(goRoot),
		Mode:      mode,
	}
	if st.Mode == "" {
		st.Mode = ModeSymlink
	}

	h := sha256.New()
	withMeta := st.Mode != ModeSymlink
	entry := func(tree, rel string, info fs.FileInfo) {
		fmt.Fprintf(h, "%s\x00%s", tree, filepath.ToSlash(rel))
		if withMeta {
			fmt.Fprintf(h, "\x00%d\x00%d", info.Size(), info.ModTime().UnixNano())
		}
		h.Write([]byte{'\n'})
	}

	// The SiGo standard library: every file is staged.
	sigoSrc := filepath.Join(sigoRoot, "src")
	err := filepath.WalkDir(sigoSrc, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(sigoSrc, path)
		entry("sigo", rel, info)
		return nil
	})
	if err != nil {
		return st, err
	}

	// The host packages index.yaml includes: the files directly in each
	// included directory, as Stage links them.
	idx, err := LoadIndex(sigoRoot)
	if err != nil {
		return st, err
	}
	indexYAML, err := os.ReadFile(filepath.Join(sigoSrc, "index.yaml"))
	if err != nil {
		return st, err
	}
	h.Write(indexYAML)
	include := slices.Clone(idx.Include)
	slices.Sort(include)
	goSrc := filepath.Join(goRoot, "src")
	for _, dir := range include {
		entries, err := os.ReadDir(filepath.Join(goSrc, filepath.FromSlash(dir)))
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return st, err
		}
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			info, err := e.Info()
			if err != nil {
				return st, err
			}
			entry("go", dir+"/"+e.Name(), info)
		}
	}
	st.Fingerprint = hex.EncodeToString(h.Sum(nil))
	return st, nil
}

func readGoVersion(goRoot string) string {
	f, err := os.Open(filepath.Join(goRoot, "VERSION"))
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	if sc.Scan() {
		return strings.TrimSpace(sc.Text())
	}
	return ""
}
