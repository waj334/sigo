package programmer

import (
	"bytes"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"
)

// TargetConfigFile represents the optional project/board target.yaml file.
// It intentionally aligns with SiGo's target.ld / target_<cpu>.ld convention.
type TargetConfigFile struct {
	Name          string   `yaml:"name,omitempty"`
	Package       string   `yaml:"package,omitempty"`
	CPU           string   `yaml:"cpu,omitempty"`
	Float         string   `yaml:"float,omitempty"`
	Optimization  string   `yaml:"opt,omitempty"`
	Debug         *bool    `yaml:"debug,omitempty"`
	StackSize     int      `yaml:"stackSize,omitempty"`
	CoroStackSize int      `yaml:"coroStackSize,omitempty"`
	TextOffset    *uint64  `yaml:"textOffset,omitempty"`
	Bootloader    *bool    `yaml:"bootloader,omitempty"`
	Tags          []string `yaml:"tags,omitempty"`
	Output        string   `yaml:"output,omitempty"`

	// Regions picks the memory regions the linker script places code and
	// data in, overriding the chip variant's defaults.
	Regions RegionsYAMLConfig `yaml:"regions,omitempty"`
	// LinkerDefines are passed as -DNAME=value to the linker-script
	// preprocessor and the assembler, over the variant's defaults and
	// //sigo:define pragmas.
	LinkerDefines map[string]string `yaml:"linkerDefines,omitempty"`

	Flash FlashYAMLConfig `yaml:"flash,omitempty"`

	// Cores defines an AMP / multi-image target project where each entry builds
	// and programs a distinct core firmware image (inheriting top-level defaults).
	Cores []CoreTargetYAMLConfig `yaml:"cores,omitempty"`

	// BaseDir is populated on load so relative paths inside TargetConfigFile resolve
	// relative to the directory containing the YAML file (falling back to FallbackDir
	// such as the Go module root when the YAML lives in a subdirectory like configs/).
	BaseDir     string `yaml:"-"`
	FallbackDir string `yaml:"-"`
}

// CoreTargetYAMLConfig describes a single core image within a multi-core target.yaml.
type CoreTargetYAMLConfig struct {
	Name          string            `yaml:"name"`
	Package       string            `yaml:"package,omitempty"`
	CPU           string            `yaml:"cpu,omitempty"`
	Float         string            `yaml:"float,omitempty"`
	Optimization  string            `yaml:"opt,omitempty"`
	Debug         *bool             `yaml:"debug,omitempty"`
	StackSize     int               `yaml:"stackSize,omitempty"`
	CoroStackSize int               `yaml:"coroStackSize,omitempty"`
	TextOffset    *uint64           `yaml:"textOffset,omitempty"`
	Bootloader    *bool             `yaml:"bootloader,omitempty"`
	Tags          []string          `yaml:"tags,omitempty"`
	Output        string            `yaml:"output,omitempty"`
	Regions       RegionsYAMLConfig `yaml:"regions,omitempty"`
	LinkerDefines map[string]string `yaml:"linkerDefines,omitempty"`
	Flash         FlashYAMLConfig   `yaml:"flash,omitempty"`
}

// RegionsYAMLConfig names the memory regions, from the chip variant's memory
// map, that the generated linker scripts use for each kind of content.
type RegionsYAMLConfig struct {
	Text  string `yaml:"text,omitempty"`  // TEXT_REGION: code and read-only data
	RAM   string `yaml:"ram,omitempty"`   // RAM_REGION: data and bss
	Heap  string `yaml:"heap,omitempty"`  // HEAP_REGION
	Stack string `yaml:"stack,omitempty"` // STACK_REGION
}

// Defines returns the linker-script defines r sets.
func (r RegionsYAMLConfig) Defines() map[string]string {
	out := map[string]string{}
	for name, value := range map[string]string{
		"TEXT_REGION":  r.Text,
		"RAM_REGION":   r.RAM,
		"HEAP_REGION":  r.Heap,
		"STACK_REGION": r.Stack,
	} {
		if value = strings.TrimSpace(value); value != "" {
			out[name] = value
		}
	}
	return out
}

// merge returns r with the regions over sets replaced.
func (r RegionsYAMLConfig) merge(over RegionsYAMLConfig) RegionsYAMLConfig {
	if over.Text != "" {
		r.Text = over.Text
	}
	if over.RAM != "" {
		r.RAM = over.RAM
	}
	if over.Heap != "" {
		r.Heap = over.Heap
	}
	if over.Stack != "" {
		r.Stack = over.Stack
	}
	return r
}

// LinkerOverrides returns the linker-script defines c sets through regions
// and linkerDefines. Setting one name both ways is an error.
func (c *TargetConfigFile) LinkerOverrides() (map[string]string, error) {
	out := map[string]string{}
	if c == nil {
		return out, nil
	}
	regions := c.Regions.Defines()
	for name, value := range c.LinkerDefines {
		name = strings.TrimSpace(name)
		if name == "" {
			return nil, errors.New("linkerDefines: empty name")
		}
		if _, ok := regions[name]; ok {
			return nil, fmt.Errorf("%s is set by both regions and linkerDefines; keep one", name)
		}
		out[name] = value
	}
	for name, value := range regions {
		out[name] = value
	}
	return out, nil
}

// CombinedOutput returns the resolved path of the combined image for a
// multi-core config: the top-level 'output:', into which a build of all cores
// merges the per-core images (see elfimg.CombineELF). It returns "" when there
// is none to write: single-core configs, configs with one core, or no
// top-level output.
func (c *TargetConfigFile) CombinedOutput() string {
	if c == nil || len(c.Cores) < 2 || c.Output == "" {
		return ""
	}
	return c.ResolveOutputPath(c.Output)
}

// IsMultiCore reports whether c declares multiple per-core firmware targets.
func (c *TargetConfigFile) IsMultiCore() bool {
	return c != nil && len(c.Cores) > 0
}

func mergeFlashYAML(base, over FlashYAMLConfig) FlashYAMLConfig {
	out := base
	if over.Image != "" {
		out.Image = over.Image
	}
	if over.Programmer != "" {
		out.Programmer = over.Programmer
	}
	if over.Probe != "" {
		out.Probe = over.Probe
	}
	if over.DeviceID != "" {
		out.DeviceID = over.DeviceID
	}
	if over.Device != "" {
		out.Device = over.Device
	}
	if over.Interface != "" {
		out.Interface = over.Interface
	}
	if over.Speed > 0 {
		out.Speed = over.Speed
	}
	if over.Address != nil {
		out.Address = over.Address
	}
	if over.Erase != "" {
		out.Erase = over.Erase
	}
	if over.Verify != nil {
		out.Verify = over.Verify
	}
	if over.Reset != nil {
		out.Reset = over.Reset
	}
	if over.WriteBootloader != nil {
		out.WriteBootloader = over.WriteBootloader
	}
	if len(over.SkipRegion) > 0 {
		out.SkipRegion = append(append([]string(nil), base.SkipRegion...), over.SkipRegion...)
	}
	if len(over.Loaders) > 0 {
		out.Loaders = append(append([]LoaderYAMLConfig(nil), base.Loaders...), over.Loaders...)
	}
	if over.JLink.Device != "" {
		out.JLink.Device = over.JLink.Device
	}
	if over.JLink.Core != "" {
		out.JLink.Core = over.JLink.Core
	}
	if over.JLink.Vendor != "" {
		out.JLink.Vendor = over.JLink.Vendor
	}
	if over.JLink.Script != "" {
		out.JLink.Script = over.JLink.Script
	}
	if over.ProbeRs.Chip != "" {
		out.ProbeRs.Chip = over.ProbeRs.Chip
	}
	if over.ProbeRs.ChipDescription != "" {
		out.ProbeRs.ChipDescription = over.ProbeRs.ChipDescription
	}
	if over.OpenOCD.Interface != "" {
		out.OpenOCD.Interface = over.OpenOCD.Interface
	}
	if over.OpenOCD.Target != "" {
		out.OpenOCD.Target = over.OpenOCD.Target
	}
	if len(over.OpenOCD.ExtraArgs) > 0 {
		out.OpenOCD.ExtraArgs = over.OpenOCD.ExtraArgs
	}
	if over.DFU.VidPid != "" {
		out.DFU.VidPid = over.DFU.VidPid
	}
	if len(over.DFU.AltSettings) > 0 {
		out.DFU.AltSettings = over.DFU.AltSettings
	}
	if over.UF2.FamilyID != 0 {
		out.UF2.FamilyID = over.UF2.FamilyID
	}
	if over.QEMU.Machine != "" {
		out.QEMU.Machine = over.QEMU.Machine
	}
	if over.QEMU.CPU != "" {
		out.QEMU.CPU = over.QEMU.CPU
	}
	if len(over.QEMU.ExtraArgs) > 0 {
		out.QEMU.ExtraArgs = over.QEMU.ExtraArgs
	}
	return out
}

// ExpandCores expands a multi-core TargetConfigFile into concrete per-core
// TargetConfigFile values (inheriting top-level defaults). If coreFilter is
// non-empty, only the matching core is returned. For single-core configs, it
// returns []*TargetConfigFile{c}.
func (c *TargetConfigFile) ExpandCores(coreFilter string) ([]*TargetConfigFile, error) {
	if c == nil {
		if coreFilter != "" {
			return nil, fmt.Errorf("--core=%q requires a multi-core target.yaml", coreFilter)
		}
		return nil, nil
	}
	if len(c.Cores) == 0 {
		if coreFilter != "" && !strings.EqualFold(c.Name, coreFilter) && !strings.EqualFold(c.CPU, coreFilter) {
			return nil, fmt.Errorf("core %q not found (target.yaml has no 'cores:' list)", coreFilter)
		}
		return []*TargetConfigFile{c}, nil
	}

	filter := strings.TrimSpace(coreFilter)
	var out []*TargetConfigFile
	var names []string
	for i, core := range c.Cores {
		name := strings.TrimSpace(core.Name)
		if name == "" {
			name = fmt.Sprintf("core%d", i)
		}
		names = append(names, name)
		if filter != "" && !strings.EqualFold(name, filter) && !strings.EqualFold(core.CPU, filter) {
			continue
		}

		merged := &TargetConfigFile{
			Name:          name,
			Package:       c.Package,
			CPU:           c.CPU,
			Float:         c.Float,
			Optimization:  c.Optimization,
			Debug:         c.Debug,
			StackSize:     c.StackSize,
			CoroStackSize: c.CoroStackSize,
			TextOffset:    c.TextOffset,
			Bootloader:    c.Bootloader,
			Tags:          append([]string(nil), c.Tags...),
			Output:        core.Output,
			Regions:       c.Regions.merge(core.Regions),
			LinkerDefines: maps.Clone(c.LinkerDefines),
			Flash:         mergeFlashYAML(c.Flash, core.Flash),
			BaseDir:       c.BaseDir,
			FallbackDir:   c.FallbackDir,
		}
		if core.Package != "" {
			merged.Package = core.Package
		}
		if core.CPU != "" {
			merged.CPU = core.CPU
		}
		if core.Float != "" {
			merged.Float = core.Float
		}
		if core.Optimization != "" {
			merged.Optimization = core.Optimization
		}
		if core.Debug != nil {
			merged.Debug = core.Debug
		}
		if core.StackSize > 0 {
			merged.StackSize = core.StackSize
		}
		if core.CoroStackSize > 0 {
			merged.CoroStackSize = core.CoroStackSize
		}
		if core.TextOffset != nil {
			merged.TextOffset = core.TextOffset
		}
		if core.Bootloader != nil {
			merged.Bootloader = core.Bootloader
		}
		if len(core.Tags) > 0 {
			merged.Tags = append(merged.Tags, core.Tags...)
		}
		if len(core.LinkerDefines) > 0 {
			if merged.LinkerDefines == nil {
				merged.LinkerDefines = map[string]string{}
			}
			maps.Copy(merged.LinkerDefines, core.LinkerDefines)
		}
		if merged.Output == "" {
			merged.Output = name + ".elf"
		}
		out = append(out, merged)
	}

	if filter != "" && len(out) == 0 {
		return nil, fmt.Errorf("core %q not found in target.yaml (available cores: %s)", filter, strings.Join(names, ", "))
	}
	return out, nil
}

type FlashYAMLConfig struct {
	Image           string             `yaml:"image,omitempty"`
	Programmer      string             `yaml:"programmer,omitempty"`
	Probe           string             `yaml:"probe,omitempty"`
	DeviceID        string             `yaml:"deviceId,omitempty"`
	Device          string             `yaml:"device,omitempty"`
	Interface       string             `yaml:"interface,omitempty"`
	Speed           int                `yaml:"speed,omitempty"`
	Address         *uint64            `yaml:"address,omitempty"`
	Erase           string             `yaml:"erase,omitempty"`
	Verify          *bool              `yaml:"verify,omitempty"`
	Reset           *bool              `yaml:"reset,omitempty"`
	WriteBootloader *bool              `yaml:"writeBootloader,omitempty"`
	SkipRegion      []string           `yaml:"skipRegion,omitempty"`
	Loaders         []LoaderYAMLConfig `yaml:"loaders,omitempty"`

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

// CoreFor returns the settings for building the package in pkgDir (an
// absolute directory) for cpu, with the core's tags, stack size, output and
// flash settings merged over the top-level ones as ExpandCores does.
//
// For a single-core config it returns c. For a multi-core config it picks, in
// order: the core whose package is pkgDir and whose CPU is cpu; the only core
// whose package is pkgDir; the only core whose CPU (or name) is cpu. If none
// match it returns c, whose top-level settings then apply.
func (c *TargetConfigFile) CoreFor(pkgDir, cpu string) *TargetConfigFile {
	if c == nil || len(c.Cores) == 0 {
		return c
	}
	cores, err := c.ExpandCores("")
	if err != nil {
		return c
	}
	cpu = strings.TrimSpace(cpu)
	pkgDir = filepath.Clean(pkgDir)

	var byPkg, byCPU []*TargetConfigFile
	for _, core := range cores {
		pkgMatch := pkgDir != "." && core.Package != "" &&
			filepath.Clean(core.ResolvePackagePath(core.Package)) == pkgDir
		cpuMatch := cpu != "" && (strings.EqualFold(core.CPU, cpu) || strings.EqualFold(core.Name, cpu))
		if pkgMatch && cpuMatch {
			return core
		}
		if pkgMatch {
			byPkg = append(byPkg, core)
		}
		if cpuMatch {
			byCPU = append(byCPU, core)
		}
	}
	if len(byPkg) == 1 {
		return byPkg[0]
	}
	if len(byCPU) == 1 {
		return byCPU[0]
	}
	// No single core matches. The top-level output names the combined image,
	// so don't let a build that is not one of the cores overwrite it.
	unmatched := *c
	unmatched.Output = ""
	return &unmatched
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
	for _, core := range cfg.Cores {
		if core.Float != "" && core.Float != "softfp" && core.Float != "hardfp" {
			return nil, fmt.Errorf("%s (core %q): float must be \"softfp\" or \"hardfp\"", path, core.Name)
		}
	}
	return &cfg, nil
}
