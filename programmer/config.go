package programmer

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"
)

// TargetConfigFile represents the optional project/board target.yaml file.
// It intentionally aligns with SiGo's target.ld / target_<cpu>.ld convention.
type TargetConfigFile struct {
	Package       string   `yaml:"package,omitempty"`
	CPU           string   `yaml:"cpu,omitempty"`
	Float         string   `yaml:"float,omitempty"`
	Optimization  string   `yaml:"opt,omitempty"`
	Debug         *bool    `yaml:"debug,omitempty"`
	StackSize     int      `yaml:"stackSize,omitempty"`
	CoroStackSize int      `yaml:"coroStackSize,omitempty"`
	TextOffset    *uint64  `yaml:"textOffset,omitempty"`
	Tags          []string `yaml:"tags,omitempty"`
	Output        string   `yaml:"output,omitempty"`

	Flash FlashYAMLConfig `yaml:"flash,omitempty"`

	// BaseDir is populated on load so relative paths inside TargetConfigFile resolve
	// relative to the directory containing the YAML file (falling back to FallbackDir
	// such as the Go module root when the YAML lives in a subdirectory like configs/).
	BaseDir     string `yaml:"-"`
	FallbackDir string `yaml:"-"`
}

type FlashYAMLConfig struct {
	Image      string             `yaml:"image,omitempty"`
	Programmer string             `yaml:"programmer,omitempty"`
	Probe      string             `yaml:"probe,omitempty"`
	Device     string             `yaml:"device,omitempty"`
	Interface  string             `yaml:"interface,omitempty"`
	Speed      int                `yaml:"speed,omitempty"`
	Address    *uint64            `yaml:"address,omitempty"`
	Erase      string             `yaml:"erase,omitempty"`
	Verify     *bool              `yaml:"verify,omitempty"`
	Reset      *bool              `yaml:"reset,omitempty"`
	SkipRegion []string           `yaml:"skipRegion,omitempty"`
	Loaders    []LoaderYAMLConfig `yaml:"loaders,omitempty"`

	JLink   JLinkYAMLConfig   `yaml:"jlink,omitempty"`
	ProbeRs ProbeRsYAMLConfig `yaml:"probeRs,omitempty"`
	OpenOCD OpenOCDYAMLConfig `yaml:"openocd,omitempty"`
	DFU     DFUYAMLConfig     `yaml:"dfu,omitempty"`
	UF2     UF2YAMLConfig     `yaml:"uf2,omitempty"`
	QEMU    QEMUYAMLConfig    `yaml:"qemu,omitempty"`
}

type LoaderYAMLConfig struct {
	Name          string  `yaml:"name,omitempty"`
	Path          string  `yaml:"path"`
	Base          *uint64 `yaml:"base,omitempty"`
	Size          *uint64 `yaml:"size,omitempty"`
	AlwaysPresent *bool   `yaml:"alwaysPresent,omitempty"`
}

type JLinkYAMLConfig struct {
	Device string `yaml:"device,omitempty"`
	Core   string `yaml:"core,omitempty"`
	Vendor string `yaml:"vendor,omitempty"`
	Script string `yaml:"script,omitempty"`
}

type ProbeRsYAMLConfig struct {
	Chip            string `yaml:"chip,omitempty"`
	ChipDescription string `yaml:"chipDescription,omitempty"`
}

type OpenOCDYAMLConfig struct {
	Interface string   `yaml:"interface,omitempty"`
	Target    string   `yaml:"target,omitempty"`
	ExtraArgs []string `yaml:"extraArgs,omitempty"`
}

type DFUYAMLConfig struct {
	VidPid      string         `yaml:"vidPid,omitempty"`
	AltSettings map[uint64]int `yaml:"altSettings,omitempty"`
}

type UF2YAMLConfig struct {
	FamilyID uint32 `yaml:"familyID,omitempty"`
}

type QEMUYAMLConfig struct {
	Machine   string   `yaml:"machine,omitempty"`
	CPU       string   `yaml:"cpu,omitempty"`
	ExtraArgs []string `yaml:"extraArgs,omitempty"`
}

// ResolvePath resolves relOrAbs relative to BaseDir first; if that path does not
// exist and FallbackDir (e.g. module root) is set and contains relOrAbs, it
// resolves relative to FallbackDir instead so configs in subdirectories (like
// configs/provision.yaml) can still reference module-relative paths cleanly.
func (c *TargetConfigFile) ResolvePath(relOrAbs string) string {
	if relOrAbs == "" || filepath.IsAbs(relOrAbs) || c == nil {
		return relOrAbs
	}
	fromSlash := filepath.FromSlash(relOrAbs)
	if c.BaseDir != "" {
		primary := filepath.Join(c.BaseDir, fromSlash)
		if _, err := os.Stat(primary); err == nil || c.FallbackDir == "" || c.FallbackDir == c.BaseDir {
			return primary
		}
		fallback := filepath.Join(c.FallbackDir, fromSlash)
		if _, err := os.Stat(fallback); err == nil {
			return fallback
		}
		return primary
	}
	if c.FallbackDir != "" {
		return filepath.Join(c.FallbackDir, fromSlash)
	}
	return relOrAbs
}

// ResolveOutputPath resolves an output file path relative to FallbackDir (module root)
// when available (unless relOrAbs explicitly uses parent "../" traversal from BaseDir),
// or BaseDir otherwise.
func (c *TargetConfigFile) ResolveOutputPath(relOrAbs string) string {
	if relOrAbs == "" || filepath.IsAbs(relOrAbs) || c == nil {
		return relOrAbs
	}
	fromSlash := filepath.FromSlash(relOrAbs)
	toSlash := filepath.ToSlash(relOrAbs)
	if c.FallbackDir != "" && toSlash != ".." && !strings.HasPrefix(toSlash, "../") {
		return filepath.Join(c.FallbackDir, fromSlash)
	}
	if c.BaseDir != "" {
		return filepath.Join(c.BaseDir, fromSlash)
	}
	return relOrAbs
}

// ResolvePackagePath resolves a Go package path specified via 'package:' in YAML.
// When the YAML lives in a non-Go subdirectory (e.g. configs/provision.yaml) and
// specifies 'package: .', it resolves to FallbackDir (the Go module root).
func (c *TargetConfigFile) ResolvePackagePath(relOrAbs string) string {
	if relOrAbs == "" || filepath.IsAbs(relOrAbs) || c == nil {
		return relOrAbs
	}
	clean := filepath.Clean(filepath.FromSlash(relOrAbs))
	if clean == "." && c.FallbackDir != "" && c.BaseDir != "" && c.BaseDir != c.FallbackDir {
		matches, _ := filepath.Glob(filepath.Join(c.BaseDir, "*.go"))
		if len(matches) == 0 {
			return c.FallbackDir
		}
	}
	return c.ResolvePath(relOrAbs)
}

// DiscoverTargetConfig looks for target.yaml or target.yml as a regular file in
// searchDirs (in order, e.g. package directory then module root). Directories
// named "target" (such as sigo-arduino-giga-r1-example/target/) are ignored.
func DiscoverTargetConfig(searchDirs ...string) (string, error) {
	seen := map[string]struct{}{}
	for _, dir := range searchDirs {
		if dir == "" {
			continue
		}
		clean := filepath.Clean(dir)
		if _, ok := seen[clean]; ok {
			continue
		}
		seen[clean] = struct{}{}

		for _, candidate := range []string{"target.yaml", "target.yml"} {
			p := filepath.Join(clean, candidate)
			info, err := os.Stat(p)
			if err == nil && info.Mode().IsRegular() {
				return p, nil
			}
		}
	}
	return "", nil
}

// LoadTargetConfig parses and validates a SiGo target YAML configuration file.
func LoadTargetConfig(path string) (*TargetConfigFile, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%s is a directory, expected a regular target YAML file", path)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		abs, _ := filepath.Abs(path)
		return &TargetConfigFile{BaseDir: filepath.Dir(abs)}, nil
	}

	// Detect accidental probe-rs CMSIS-Pack target YAML passed to --config / --target.
	var probeCheck struct {
		Variants        any `yaml:"variants"`
		FlashAlgorithms any `yaml:"flash_algorithms"`
	}
	if yaml.Unmarshal(raw, &probeCheck) == nil && (probeCheck.Variants != nil || probeCheck.FlashAlgorithms != nil) {
		return nil, fmt.Errorf("%s appears to be a probe-rs chip description YAML; pass it via --chip-description or flash.probeRs.chipDescription in your target YAML", path)
	}

	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)

	var cfg TargetConfigFile
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("parsing %s: %w", path, err)
	}

	abs, absErr := filepath.Abs(path)
	if absErr != nil {
		abs = path
	}
	cfg.BaseDir = filepath.Dir(abs)

	if cfg.Float != "" && cfg.Float != "softfp" && cfg.Float != "hardfp" {
		return nil, fmt.Errorf("%s: float must be \"softfp\" or \"hardfp\"", path)
	}
	return &cfg, nil
}
