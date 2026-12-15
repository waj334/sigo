package elfimg

import (
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

const (
	// TargetMetadataSection is the non-alloc ELF section embedded in SiGo-built
	// firmware images. We intentionally avoid a ".note.*" prefix because
	// chip/arm/cortexm/program.ld discards *(.note .note.*) under /DISCARD/.
	TargetMetadataSection = ".sigo.target"

	TargetMetadataVersion = 1
)

// MemoryRegion describes a target address range from TableGen.
type MemoryRegion struct {
	Name        string `json:"name"`
	Origin      uint64 `json:"origin"`
	Size        uint64 `json:"size"`
	Executable  bool   `json:"executable,omitempty"`
	NonVolatile bool   `json:"nonVolatile,omitempty"`
}

func (m MemoryRegion) Contains(addr, size uint64) bool {
	if m.Size == 0 {
		return false
	}
	end := m.Origin + m.Size
	segEnd := addr + size
	return addr >= m.Origin && segEnd >= addr && segEnd <= end
}

// FlashSpec holds programmer/probe defaults derived from TableGen (Series/Variant).
type FlashSpec struct {
	DefaultProgrammer string `json:"defaultProgrammer,omitempty" yaml:"programmer,omitempty"`
	DebugInterface    string `json:"debugInterface,omitempty" yaml:"interface,omitempty"`
	DefaultSpeedKHz   int    `json:"defaultSpeedKHz,omitempty" yaml:"speed,omitempty"`
	JLinkDevice       string `json:"jlinkDevice,omitempty" yaml:"jlinkDevice,omitempty"`
	JLinkCore         string `json:"jlinkCore,omitempty" yaml:"jlinkCore,omitempty"`
	JLinkVendor       string `json:"jlinkVendor,omitempty" yaml:"jlinkVendor,omitempty"`
	ProbeRsChip       string `json:"probeRsChip,omitempty" yaml:"probeRsChip,omitempty"`
	OpenOCDInterface  string `json:"openocdInterface,omitempty" yaml:"openocdInterface,omitempty"`
	OpenOCDTarget     string `json:"openocdTarget,omitempty" yaml:"openocdTarget,omitempty"`
	DFUVidPid         string `json:"dfuVidPid,omitempty" yaml:"dfuVidPid,omitempty"`
	UF2FamilyID       uint32 `json:"uf2FamilyID,omitempty" yaml:"uf2FamilyID,omitempty"`
	QEMUMachine       string `json:"qemuMachine,omitempty" yaml:"qemuMachine,omitempty"`
	QEMUCPU           string `json:"qemuCPU,omitempty" yaml:"qemuCPU,omitempty"`
	ESPChip           string `json:"espChip,omitempty" yaml:"espChip,omitempty"`
	// ExternalLoader names a built-in flash algorithm (programmer/flm) for
	// external flash the target's image may occupy.
	ExternalLoader string `json:"externalLoader,omitempty" yaml:"externalLoader,omitempty"`
}

// Merge returns a copy of f with non-zero fields from override applied on top.
func (f FlashSpec) Merge(override FlashSpec) FlashSpec {
	out := f
	if override.DefaultProgrammer != "" {
		out.DefaultProgrammer = override.DefaultProgrammer
	}
	if override.DebugInterface != "" {
		out.DebugInterface = override.DebugInterface
	}
	if override.DefaultSpeedKHz > 0 {
		out.DefaultSpeedKHz = override.DefaultSpeedKHz
	}
	if override.JLinkDevice != "" {
		out.JLinkDevice = override.JLinkDevice
	}
	if override.JLinkCore != "" {
		out.JLinkCore = override.JLinkCore
	}
	if override.JLinkVendor != "" {
		out.JLinkVendor = override.JLinkVendor
	}
	if override.ProbeRsChip != "" {
		out.ProbeRsChip = override.ProbeRsChip
	}
	if override.OpenOCDInterface != "" {
		out.OpenOCDInterface = override.OpenOCDInterface
	}
	if override.OpenOCDTarget != "" {
		out.OpenOCDTarget = override.OpenOCDTarget
	}
	if override.DFUVidPid != "" {
		out.DFUVidPid = override.DFUVidPid
	}
	if override.UF2FamilyID != 0 {
		out.UF2FamilyID = override.UF2FamilyID
	}
	if override.QEMUMachine != "" {
		out.QEMUMachine = override.QEMUMachine
	}
	if override.QEMUCPU != "" {
		out.QEMUCPU = override.QEMUCPU
	}
	if override.ESPChip != "" {
		out.ESPChip = override.ESPChip
	}
	if override.ExternalLoader != "" {
		out.ExternalLoader = override.ExternalLoader
	}
	return out
}

// TargetMetadata is serialized into the .sigo.target ELF section during build.
type TargetMetadata struct {
	Version            int            `json:"version"`
	CompilerVersion    string         `json:"compilerVersion,omitempty"`
	CPU                string         `json:"cpu"`
	Series             string         `json:"series,omitempty"`
	Arch               string         `json:"arch,omitempty"`
	CPUType            string         `json:"cpuType,omitempty"`
	Triple             string         `json:"triple,omitempty"`
	Float              string         `json:"float,omitempty"`
	Optimization       string         `json:"optimization,omitempty"`
	DefaultTextRegion  string         `json:"defaultTextRegion,omitempty"`
	DefaultRAMRegion   string         `json:"defaultRAMRegion,omitempty"`
	DefaultHeapRegion  string         `json:"defaultHeapRegion,omitempty"`
	DefaultStackRegion string         `json:"defaultStackRegion,omitempty"`
	DefaultIPCRegion   string         `json:"defaultIPCRegion,omitempty"`
	NumCores           int            `json:"numCores,omitempty"`
	Memories           []MemoryRegion `json:"memories,omitempty"`
	Flash              FlashSpec      `json:"flash,omitempty"`
}

// Encode serializes m as compact JSON suitable for embedding in .sigo.target.
func (m *TargetMetadata) Encode() ([]byte, error) {
	if m == nil {
		return nil, errors.New("nil TargetMetadata")
	}
	cp := *m
	if cp.Version == 0 {
		cp.Version = TargetMetadataVersion
	}
	return json.Marshal(cp)
}

// DefaultLoadAddress returns the origin of DefaultTextRegion, falling back to
// the lowest-address NonVolatile region if DefaultTextRegion is unset.
func (m *TargetMetadata) DefaultLoadAddress() (uint64, bool) {
	if m == nil {
		return 0, false
	}
	if m.DefaultTextRegion != "" {
		for _, mem := range m.Memories {
			if strings.EqualFold(mem.Name, m.DefaultTextRegion) {
				return mem.Origin, true
			}
		}
	}
	var found bool
	var lowest uint64
	for _, mem := range m.Memories {
		if mem.NonVolatile {
			if !found || mem.Origin < lowest {
				lowest = mem.Origin
				found = true
			}
		}
	}
	return lowest, found
}

// ReadTargetMetadata reads and decodes the .sigo.target section from elfPath.
// If elfPath is a valid ELF without a .sigo.target section, (nil, nil) is returned.
func ReadTargetMetadata(elfPath string) (*TargetMetadata, error) {
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	sec := f.Section(TargetMetadataSection)
	if sec == nil {
		return nil, nil
	}
	data, err := sec.Data()
	if err != nil {
		return nil, fmt.Errorf("reading %s section: %w", TargetMetadataSection, err)
	}
	// Trim any trailing NUL padding added by objcopy implementations.
	data = []byte(strings.TrimRight(string(data), "\x00\r\n\t "))
	if len(data) == 0 {
		return nil, nil
	}

	var meta TargetMetadata
	if err := json.Unmarshal(data, &meta); err != nil {
		return nil, fmt.Errorf("decoding %s metadata: %w", TargetMetadataSection, err)
	}
	return &meta, nil
}
