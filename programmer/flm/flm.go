package flm

import (
	"bytes"
	"debug/elf"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	flashDeviceHeaderSize = 160
	sectorSentinel        = 0xFFFFFFFF
)

// Sector describes one CMSIS FlashSector entry (sector size starting at Offset
// relative to BaseAddr).
type Sector struct {
	Size   uint32
	Offset uint32
}

// Loader represents a parsed CMSIS .FLM flash algorithm ELF.
type Loader struct {
	Path          string
	Slug          string
	Name          string
	Version       uint16
	DeviceType    uint16
	BaseAddr      uint64
	Size          uint64
	PageSize      uint32
	EmptyValue    uint8
	ProgTimeoutMs uint32
	EraseTimeout  uint32
	AlwaysPresent bool
	Sectors       []Sector

	// Code & entry-point offsets relative to CodeLoadAddr (used for probe-rs YAML synthesis).
	CodeLoadAddr      uint64
	DataSectionOffset uint64
	InstructionsB64   string
	PCInit            uint64
	PCUnInit          uint64
	PCProgramPage     uint64
	PCEraseSector     uint64
	PCEraseAll        *uint64
	PCVerify          *uint64
	PCBlankCheck      *uint64
}

// ExternalRange returns the address range covered by this loader.
func (l Loader) RangeName() string {
	if l.Slug != "" {
		return l.Slug
	}
	return strings.TrimSuffix(filepath.Base(l.Path), filepath.Ext(l.Path))
}

// ParseSpec parses a CLI "--flash-loader path.flm[@base[:size]]" specification,
// loads the .FLM ELF, and applies any explicit base/size overrides.
func ParseSpec(spec string) (Loader, error) {
	pathPart := spec
	var overrideBase *uint64
	var overrideSize *uint64

	if atIdx := strings.LastIndexByte(spec, '@'); atIdx > 0 {
		addrPart := spec[atIdx+1:]
		pathPart = spec[:atIdx]
		baseStr, sizeStr, hasSize := strings.Cut(addrPart, ":")
		if baseStr != "" {
			b, err := strconv.ParseUint(baseStr, 0, 64)
			if err != nil {
				return Loader{}, fmt.Errorf("invalid loader base address %q in %q: %w", baseStr, spec, err)
			}
			overrideBase = &b
		}
		if hasSize && sizeStr != "" {
			sz, err := strconv.ParseUint(sizeStr, 0, 64)
			if err != nil {
				return Loader{}, fmt.Errorf("invalid loader size %q in %q: %w", sizeStr, spec, err)
			}
			overrideSize = &sz
		}
	}

	ldr, err := ParseFile(pathPart)
	if err != nil {
		return Loader{}, err
	}
	if overrideBase != nil {
		ldr.BaseAddr = *overrideBase
	}
	if overrideSize != nil {
		ldr.Size = *overrideSize
	}
	return ldr, nil
}

// ParseFile parses a CMSIS .FLM (or .elf/.stldr) flash loader file.
func ParseFile(path string) (Loader, error) {
	absPath, err := filepath.Abs(path)
	if err != nil {
		absPath = path
	}

	f, err := elf.Open(absPath)
	if err != nil {
		return Loader{}, fmt.Errorf("open CMSIS flash loader %s: %w", path, err)
	}
	defer f.Close()

	if f.ByteOrder != binary.LittleEndian {
		return Loader{}, fmt.Errorf("unsupported byte order in flash loader %s", path)
	}

	syms, _ := f.Symbols()

	// Locate FlashDevice descriptor bytes via the FlashDevice symbol or DevDscr section.
	var descBytes []byte
	for _, sym := range syms {
		if sym.Name == "FlashDevice" && int(sym.Section) >= 0 && int(sym.Section) < len(f.Sections) {
			sec := f.Sections[sym.Section]
			secData, dataErr := sec.Data()
			if dataErr == nil && sym.Value >= sec.Addr && sym.Value-sec.Addr < uint64(len(secData)) {
				descBytes = secData[sym.Value-sec.Addr:]
				break
			}
		}
	}
	if len(descBytes) == 0 {
		if sec := f.Section("DevDscr"); sec != nil {
			descBytes, err = sec.Data()
			if err != nil {
				return Loader{}, fmt.Errorf("reading DevDscr section in %s: %w", path, err)
			}
		}
	}
	if len(descBytes) < flashDeviceHeaderSize {
		return Loader{}, fmt.Errorf("CMSIS FlashDevice descriptor missing or truncated in %s", path)
	}

	baseStem := strings.TrimSuffix(filepath.Base(absPath), filepath.Ext(absPath))
	ldr := Loader{
		Path:          absPath,
		Slug:          sanitizeSlug(baseStem),
		Version:       binary.LittleEndian.Uint16(descBytes[0:2]),
		Name:          cString(descBytes[2:130]),
		DeviceType:    binary.LittleEndian.Uint16(descBytes[130:132]),
		BaseAddr:      uint64(binary.LittleEndian.Uint32(descBytes[132:136])),
		Size:          uint64(binary.LittleEndian.Uint32(descBytes[136:140])),
		PageSize:      binary.LittleEndian.Uint32(descBytes[140:144]),
		EmptyValue:    descBytes[148],
		ProgTimeoutMs: binary.LittleEndian.Uint32(descBytes[152:156]),
		EraseTimeout:  binary.LittleEndian.Uint32(descBytes[156:160]),
		AlwaysPresent: true,
	}
	if ldr.Name == "" {
		ldr.Name = baseStem
	}

	// Parse variable-length sector list until 0xFFFFFFFF sentinel.
	for off := flashDeviceHeaderSize; off+8 <= len(descBytes); off += 8 {
		secSize := binary.LittleEndian.Uint32(descBytes[off : off+4])
		secAddr := binary.LittleEndian.Uint32(descBytes[off+4 : off+8])
		if secSize == sectorSentinel && secAddr == sectorSentinel {
			break
		}
		if secSize == 0 {
			break
		}
		ldr.Sectors = append(ldr.Sectors, Sector{Size: secSize, Offset: secAddr})
	}

	// Extract algorithm machine code + entry point offsets when present.
	if err := extractAlgorithmCode(f, syms, &ldr); err != nil {
		return Loader{}, fmt.Errorf("CMSIS flash loader %s: %w", path, err)
	}

	return ldr, nil
}

// requiredEntries are the entry points every CMSIS flash loader defines.
var requiredEntries = []string{"Init", "UnInit", "EraseSector", "ProgramPage"}

// extractAlgorithmCode fills in the loader's code and entry points. A file
// with no algorithm code is not an error; one with code must define every
// required entry point, since a missing one would be called at offset 0.
func extractAlgorithmCode(f *elf.File, syms []elf.Symbol, ldr *Loader) error {
	// Look for PrgCode / PrgData sections or first PT_LOAD segment containing Init.
	var codeSec *elf.Section
	var dataSec *elf.Section
	for _, s := range f.Sections {
		switch s.Name {
		case "PrgCode":
			codeSec = s
		case "PrgData":
			dataSec = s
		}
	}
	if codeSec == nil {
		for _, sym := range syms {
			if sym.Name == "Init" && int(sym.Section) >= 0 && int(sym.Section) < len(f.Sections) {
				codeSec = f.Sections[sym.Section]
				break
			}
		}
	}
	if codeSec == nil {
		return nil
	}

	baseAddr := codeSec.Addr
	codeBytes, err := codeSec.Data()
	if err != nil || len(codeBytes) == 0 {
		return nil
	}
	blob := append([]byte(nil), codeBytes...)
	ldr.CodeLoadAddr = baseAddr
	ldr.DataSectionOffset = uint64(len(blob))

	if dataSec != nil && dataSec != codeSec && dataSec.Size > 0 {
		if dataBytes, dErr := dataSec.Data(); dErr == nil {
			if dataSec.Addr >= baseAddr && dataSec.Addr-baseAddr <= 64*1024 {
				endOff := int(dataSec.Addr-baseAddr) + len(dataBytes)
				if endOff > len(blob) {
					padded := make([]byte, endOff)
					copy(padded, blob)
					blob = padded
				}
				copy(blob[dataSec.Addr-baseAddr:], dataBytes)
				ldr.DataSectionOffset = dataSec.Addr - baseAddr
			} else {
				ldr.DataSectionOffset = dataSec.Addr
			}
		}
	}
	ldr.InstructionsB64 = base64.StdEncoding.EncodeToString(blob)

	found := map[string]bool{}
	for _, sym := range syms {
		if sym.Value < baseAddr || sym.Section == elf.SHN_UNDEF {
			continue
		}
		rel := sym.Value - baseAddr
		found[sym.Name] = true
		switch sym.Name {
		case "Init":
			ldr.PCInit = rel
		case "UnInit":
			ldr.PCUnInit = rel
		case "ProgramPage":
			ldr.PCProgramPage = rel
		case "EraseSector":
			ldr.PCEraseSector = rel
		case "EraseChip":
			v := rel
			ldr.PCEraseAll = &v
		case "Verify":
			v := rel
			ldr.PCVerify = &v
		case "BlankCheck":
			v := rel
			ldr.PCBlankCheck = &v
		}
	}

	var missing []string
	for _, name := range requiredEntries {
		if !found[name] {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("missing required entry points: %s", strings.Join(missing, ", "))
	}
	return nil
}

func cString(b []byte) string {
	if idx := bytes.IndexByte(b, 0); idx >= 0 {
		b = b[:idx]
	}
	return strings.TrimSpace(string(b))
}

func sanitizeSlug(s string) string {
	var out strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' {
			out.WriteRune(r)
		} else {
			out.WriteByte('_')
		}
	}
	res := strings.Trim(out.String(), "_")
	if res == "" {
		return "ext_flash"
	}
	return res
}
