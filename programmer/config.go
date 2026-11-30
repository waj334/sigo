package programmer

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"gopkg.in/yaml.v3"
)

// TargetConfigFile represents the optional project/board target.yaml file.
// It intentionally aligns with SiGo's target.ld / target_<cpu>.ld convention.
type TargetConfigFile struct {
	CPU           string   `yaml:"cpu,omitempty"`
	Float         string   `yaml:"float,omitempty"`
	Optimization  string   `yaml:"opt,omitempty"`
	Debug         *bool    `yaml:"debug,omitempty"`
	StackSize     int      `yaml:"stackSize,omitempty"`
	CoroStackSize int      `yaml:"coroStackSize,omitempty"`
	Tags          []string `yaml:"tags,omitempty"`
	Output        string   `yaml:"output,omitempty"`

	Flash FlashYAMLConfig `yaml:"flash,omitempty"`

	// BaseDir is populated on load so relative paths inside Flash resolve
	// relative to the directory containing target.yaml.
	BaseDir string `yaml:"-"`
}

type FlashYAMLConfig struct {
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

// ResolvePath resolves relOrAbs relative to the directory containing target.yaml.
func (c *TargetConfigFile) ResolvePath(relOrAbs string) string {
	if relOrAbs == "" || filepath.IsAbs(relOrAbs) || c == nil || c.BaseDir == "" {
		return relOrAbs
	}
	return filepath.Join(c.BaseDir, filepath.FromSlash(relOrAbs))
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

// LoadTargetConfig parses and validates a SiGo target.yaml file.
func LoadTargetConfig(path string) (*TargetConfigFile, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%s is a directory, expected a regular target.yaml file", path)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		abs, _ := filepath.Abs(path)
		return &TargetConfigFile{BaseDir: filepath.Dir(abs)}, nil
	}

	// Detect accidental probe-rs CMSIS-Pack target YAML passed to --config.
	var probeCheck struct {
		Variants        any `yaml:"variants"`
		FlashAlgorithms any `yaml:"flash_algorithms"`
	}
	if yaml.Unmarshal(raw, &probeCheck) == nil && (probeCheck.Variants != nil || probeCheck.FlashAlgorithms != nil) {
		return nil, fmt.Errorf("%s appears to be a probe-rs chip description YAML; pass it via --chip-description or flash.probeRs.chipDescription in target.yaml", path)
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
		return nil, errors.New("target.yaml: float must be \"softfp\" or \"hardfp\"")
	}
	return &cfg, nil
}
