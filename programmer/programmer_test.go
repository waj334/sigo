package programmer

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// buildSyntheticELF constructs a minimal valid 32-bit little-endian ARM ELF
// with the requested PT_LOAD segments and optional extra sections for testing.
func buildSyntheticELF(t *testing.T, path string, progs []elfimg.Segment, extraSecName string, extraSecData []byte) {
	t.Helper()

	const (
		ehdrSize = 52
		phdrSize = 32
		shdrSize = 40
	)

	numProgs := len(progs)
	shstrtab := []byte("\x00.shstrtab\x00")
	var secNameOff int
	numSecs := 2 // null + .shstrtab
	if extraSecName != "" {
		secNameOff = len(shstrtab)
		shstrtab = append(shstrtab, []byte(extraSecName+"\x00")...)
		numSecs = 3
	}
	var qspiSecOff int
	hasQSPI := false
	for _, p := range progs {
		if p.Addr == 0x90000000 {
			qspiSecOff = len(shstrtab)
			shstrtab = append(shstrtab, []byte(".qspi_flash\x00")...)
			numSecs++
			hasQSPI = true
			break
		}
	}

	dataOffset := ehdrSize + numProgs*phdrSize
	// Align dataOffset to 16 bytes.
	if rem := dataOffset % 16; rem != 0 {
		dataOffset += 16 - rem
	}

	progOffsets := make([]int, numProgs)
	cur := dataOffset
	for i, p := range progs {
		progOffsets[i] = cur
		cur += len(p.Data)
		if rem := cur % 16; rem != 0 {
			cur += 16 - rem
		}
	}

	var extraOffset int
	if extraSecName != "" {
		extraOffset = cur
		cur += len(extraSecData)
		if rem := cur % 4; rem != 0 {
			cur += 4 - rem
		}
	}

	shstrOffset := cur
	cur += len(shstrtab)
	if rem := cur % 4; rem != 0 {
		cur += 4 - rem
	}
	shdrOffset := cur
	totalSize := shdrOffset + numSecs*shdrSize

	buf := make([]byte, totalSize)
	// ELF header
	copy(buf[0:4], []byte{0x7f, 'E', 'L', 'F'})
	buf[4] = byte(elf.ELFCLASS32)
	buf[5] = byte(elf.ELFDATA2LSB)
	buf[6] = byte(elf.EV_CURRENT)
	binary.LittleEndian.PutUint16(buf[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(buf[18:20], uint16(elf.EM_ARM))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(elf.EV_CURRENT))
	if numProgs > 0 {
		binary.LittleEndian.PutUint32(buf[24:28], uint32(progs[0].Addr|1))
	}
	binary.LittleEndian.PutUint32(buf[28:32], ehdrSize)
	binary.LittleEndian.PutUint32(buf[32:36], uint32(shdrOffset))
	binary.LittleEndian.PutUint16(buf[40:42], ehdrSize)
	binary.LittleEndian.PutUint16(buf[42:44], phdrSize)
	binary.LittleEndian.PutUint16(buf[44:46], uint16(numProgs))
	binary.LittleEndian.PutUint16(buf[46:48], shdrSize)
	binary.LittleEndian.PutUint16(buf[48:50], uint16(numSecs))
	binary.LittleEndian.PutUint16(buf[50:52], 1) // .shstrtab index = 1

	// Program headers & data
	qspiProgIdx := -1
	for i, p := range progs {
		ph := buf[ehdrSize+i*phdrSize : ehdrSize+(i+1)*phdrSize]
		binary.LittleEndian.PutUint32(ph[0:4], uint32(elf.PT_LOAD))
		binary.LittleEndian.PutUint32(ph[4:8], uint32(progOffsets[i]))
		binary.LittleEndian.PutUint32(ph[8:12], uint32(p.Addr))
		binary.LittleEndian.PutUint32(ph[12:16], uint32(p.Addr))
		binary.LittleEndian.PutUint32(ph[16:20], uint32(len(p.Data)))
		binary.LittleEndian.PutUint32(ph[20:24], uint32(len(p.Data)))
		binary.LittleEndian.PutUint32(ph[24:28], uint32(elf.PF_R|elf.PF_X))
		binary.LittleEndian.PutUint32(ph[28:32], 4)
		copy(buf[progOffsets[i]:progOffsets[i]+len(p.Data)], p.Data)
		if p.Addr == 0x90000000 {
			qspiProgIdx = i
		}
	}

	if extraSecName != "" {
		copy(buf[extraOffset:extraOffset+len(extraSecData)], extraSecData)
	}
	copy(buf[shstrOffset:shstrOffset+len(shstrtab)], shstrtab)

	// Section 1: .shstrtab
	sh1 := buf[shdrOffset+shdrSize : shdrOffset+2*shdrSize]
	binary.LittleEndian.PutUint32(sh1[0:4], 1)
	binary.LittleEndian.PutUint32(sh1[4:8], uint32(elf.SHT_STRTAB))
	binary.LittleEndian.PutUint32(sh1[16:20], uint32(shstrOffset))
	binary.LittleEndian.PutUint32(sh1[20:24], uint32(len(shstrtab)))
	binary.LittleEndian.PutUint32(sh1[32:36], 1)

	secIdx := 2
	if extraSecName != "" {
		sh := buf[shdrOffset+secIdx*shdrSize : shdrOffset+(secIdx+1)*shdrSize]
		binary.LittleEndian.PutUint32(sh[0:4], uint32(secNameOff))
		binary.LittleEndian.PutUint32(sh[4:8], uint32(elf.SHT_PROGBITS))
		binary.LittleEndian.PutUint32(sh[16:20], uint32(extraOffset))
		binary.LittleEndian.PutUint32(sh[20:24], uint32(len(extraSecData)))
		binary.LittleEndian.PutUint32(sh[32:36], 1)
		secIdx++
	}
	if hasQSPI && qspiProgIdx >= 0 {
		sh := buf[shdrOffset+secIdx*shdrSize : shdrOffset+(secIdx+1)*shdrSize]
		binary.LittleEndian.PutUint32(sh[0:4], uint32(qspiSecOff))
		binary.LittleEndian.PutUint32(sh[4:8], uint32(elf.SHT_PROGBITS))
		binary.LittleEndian.PutUint32(sh[8:12], uint32(elf.SHF_ALLOC))
		binary.LittleEndian.PutUint32(sh[12:16], 0x90000000)
		binary.LittleEndian.PutUint32(sh[16:20], uint32(progOffsets[qspiProgIdx]))
		binary.LittleEndian.PutUint32(sh[20:24], uint32(len(progs[qspiProgIdx].Data)))
		binary.LittleEndian.PutUint32(sh[32:36], 4)
	}

	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func buildSyntheticFLM(t *testing.T, path string, name string, baseAddr, size, sectorSize uint32) {
	t.Helper()
	desc := make([]byte, 160+16)
	binary.LittleEndian.PutUint16(desc[0:2], 0x0101)
	copy(desc[2:130], []byte(name))
	binary.LittleEndian.PutUint16(desc[130:132], 5) // ExtSPI
	binary.LittleEndian.PutUint32(desc[132:136], baseAddr)
	binary.LittleEndian.PutUint32(desc[136:140], size)
	binary.LittleEndian.PutUint32(desc[140:144], 0x1000)
	desc[148] = 0xFF
	binary.LittleEndian.PutUint32(desc[152:156], 1000)
	binary.LittleEndian.PutUint32(desc[156:160], 6000)
	binary.LittleEndian.PutUint32(desc[160:164], sectorSize)
	binary.LittleEndian.PutUint32(desc[164:168], 0)
	binary.LittleEndian.PutUint32(desc[168:172], 0xFFFFFFFF)
	binary.LittleEndian.PutUint32(desc[172:176], 0xFFFFFFFF)

	buildSyntheticELF(t, path, nil, "DevDscr", desc)
}

func TestTargetMetadataRoundTrip(t *testing.T) {
	tmp := t.TempDir()
	meta := &elfimg.TargetMetadata{
		CPU:               "stm32h747xi",
		Series:            "STM32H7x7",
		Arch:              "thumb2",
		CPUType:           "cortex-m7",
		Triple:            "thumbv7em-unknown-none-eabihf",
		Float:             "hardfp",
		Optimization:      "2",
		DefaultTextRegion: "FLASH",
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH", Origin: 0x08000000, Size: 0x200000, Executable: true, NonVolatile: true},
			{Name: "SRAM_AXI", Origin: 0x24000000, Size: 0x80000, Executable: true, NonVolatile: false},
		},
		Flash: elfimg.FlashSpec{
			DebugInterface:  "swd",
			DefaultSpeedKHz: 4000,
			JLinkDevice:     "STM32H747XI_M7",
			JLinkCore:       "JLINK_CORE_CORTEX_M7",
			JLinkVendor:     "ST",
			ProbeRsChip:     "STM32H747XI",
			OpenOCDTarget:   "target/stm32h7x_dual_bank.cfg",
			DFUVidPid:       "0483:df11",
		},
	}
	encoded, err := meta.Encode()
	if err != nil {
		t.Fatal(err)
	}

	elfPath := filepath.Join(tmp, "test.elf")
	buildSyntheticELF(t, elfPath, []elfimg.Segment{{Addr: 0x08000000, Data: []byte{1, 2, 3, 4}}}, elfimg.TargetMetadataSection, encoded)

	got, err := elfimg.ReadTargetMetadata(elfPath)
	if err != nil {
		t.Fatalf("ReadTargetMetadata failed: %v", err)
	}
	if got == nil || got.CPU != "stm32h747xi" || got.Optimization != "2" || got.Flash.JLinkDevice != "STM32H747XI_M7" {
		t.Fatalf("unexpected decoded metadata: %+v", got)
	}
	addr, ok := got.DefaultLoadAddress()
	if !ok || addr != 0x08000000 {
		t.Fatalf("expected DefaultLoadAddress 0x08000000, got 0x%x (%v)", addr, ok)
	}
}

func TestParseFLMAndRealGigaLoader(t *testing.T) {
	tmp := t.TempDir()
	synthPath := filepath.Join(tmp, "at25sf128a_test.FLM")
	buildSyntheticFLM(t, synthPath, "AT25SF128A Synthetic", 0x90000000, 0x01000000, 0x1000)

	ldr, err := flm.ParseFile(synthPath)
	if err != nil {
		t.Fatalf("ParseFile failed: %v", err)
	}
	if ldr.BaseAddr != 0x90000000 || ldr.Size != 0x01000000 || ldr.PageSize != 0x1000 || len(ldr.Sectors) != 1 {
		t.Fatalf("unexpected parsed synthetic FLM: %+v", ldr)
	}

	// Also verify against the real GIGA R1 AT25SF128A .FLM if available next to sigo.
	realFLM := "/home/waj334/Projects/sigo-arduino-giga-r1-example/cmsis-loader/at25sf128a_giga_r1.FLM"
	if _, statErr := os.Stat(realFLM); statErr == nil {
		realLdr, rErr := flm.ParseFile(realFLM)
		if rErr != nil {
			t.Fatalf("ParseFile(realFLM) failed: %v", rErr)
		}
		if realLdr.BaseAddr != 0x90000000 || realLdr.Size != 0x01000000 || realLdr.InstructionsB64 == "" {
			t.Fatalf("unexpected real GIGA R1 FLM fields: %+v", realLdr)
		}
	}
}

func TestDisjointMultiBankAndMissingTargetValidation(t *testing.T) {
	tmp := t.TempDir()

	// 1. Foreign ELF with NO .sigo.target and NO --cpu / target.yaml must fail.
	foreignELF := filepath.Join(tmp, "foreign.elf")
	buildSyntheticELF(t, foreignELF, []elfimg.Segment{{Addr: 0x08000000, Data: []byte{0xAA, 0xBB}}}, "", nil)

	_, err := PrepareAndProgram(context.Background(), &Request{
		Image:  Image{Path: foreignELF},
		DryRun: true,
		Stdout: &bytes.Buffer{},
		Stderr: &bytes.Buffer{},
	})
	if err == nil || !strings.Contains(err.Error(), "target metadata not found") {
		t.Fatalf("expected missing target metadata error, got: %v", err)
	}

	// 2. Multi-bank ELF (0x08000000 .text + 0x08000008 .data + 0x24000000 RAM + 0x90000000 .qspi_flash)
	meta := &elfimg.TargetMetadata{
		CPU: "stm32h747xi",
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH", Origin: 0x08000000, Size: 0x200000, NonVolatile: true},
			{Name: "SRAM_AXI", Origin: 0x24000000, Size: 0x80000, NonVolatile: false},
		},
		Flash: elfimg.FlashSpec{
			JLinkDevice:   "STM32H747XI_M7",
			JLinkCore:     "JLINK_CORE_CORTEX_M7",
			JLinkVendor:   "ST",
			ProbeRsChip:   "STM32H747XI",
			OpenOCDTarget: "target/stm32h7x_dual_bank.cfg",
			DFUVidPid:     "2341:0366",
		},
	}
	encodedMeta, _ := meta.Encode()
	multiELF := filepath.Join(tmp, "multi.elf")
	buildSyntheticELF(t, multiELF, []elfimg.Segment{
		{Addr: 0x08000000, Data: []byte{1, 2, 3, 4}},
		{Addr: 0x08000008, Data: []byte{5, 6, 7, 8}},       // coalesced with 4 bytes of 0xFF padding
		{Addr: 0x24000000, Data: []byte{9, 9, 9, 9}},       // volatile RAM -> ignored
		{Addr: 0x90000000, Data: []byte{0xCA, 0xFE, 0xBA}}, // external QSPI
	}, elfimg.TargetMetadataSection, encodedMeta)

	// Without an external loader covering 0x90000000, PrepareAndProgram must fail fast!
	_, err = PrepareAndProgram(context.Background(), &Request{
		Programmer: "jlink",
		Image:      Image{Path: multiELF},
		DryRun:     true,
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err == nil || !strings.Contains(err.Error(), "0x90000000") {
		t.Fatalf("expected unmapped external segment error for 0x90000000, got: %v", err)
	}

	// With the synthetic .FLM loader configured, J-Link, OpenOCD, CubeProg, and DFU all plan cleanly!
	flmPath := filepath.Join(tmp, "at25sf128a_giga_r1.FLM")
	buildSyntheticFLM(t, flmPath, "AT25SF128A QSPI", 0x90000000, 0x01000000, 0x1000)
	ldr, err := flm.ParseFile(flmPath)
	if err != nil {
		t.Fatal(err)
	}

	for _, drv := range []string{"jlink", "openocd", "cubeprog", "dfu"} {
		var out bytes.Buffer
		plan, pErr := PrepareAndProgram(context.Background(), &Request{
			Programmer: drv,
			Image:      Image{Path: multiELF},
			Loaders:    []flm.Loader{ldr},
			DFUConfig:  DFUYAMLConfig{VidPid: "2341:0366", AltSettings: map[uint64]int{0x08000000: 0, 0x90000000: 1}},
			Verify:     true,
			Reset:      true,
			DryRun:     true,
			Stdout:     &out,
			Stderr:     &out,
		})
		if pErr != nil {
			t.Fatalf("driver %s Plan failed: %v", drv, pErr)
		}
		if len(plan.Steps) == 0 {
			t.Fatalf("driver %s produced empty steps", drv)
		}
		if drv == "jlink" {
			if !strings.Contains(out.String(), "JLinkDevicesXMLPath=") || !strings.Contains(out.String(), "FLASH_ALGO_TYPE_CMSIS") {
				t.Fatalf("jlink dry-run missing synthesized JLinkDevices.xml:\n%s", out.String())
			}
		}
		if drv == "dfu" && len(plan.Steps) != 2 {
			t.Fatalf("dfu expected 2 coalesced bank steps (0x08000000 and 0x90000000), got %d: %+v", len(plan.Steps), plan.Steps)
		}
	}

	// Verify --skip-region=.qspi_flash allows flashing without an external loader when llvm-objcopy is present.
	if _, lookErr := exec.LookPath("llvm-objcopy"); lookErr == nil {
		var out bytes.Buffer
		plan, skipErr := PrepareAndProgram(context.Background(), &Request{
			Programmer:  "jlink",
			Image:       Image{Path: multiELF},
			SkipRegions: []string{".qspi_flash"},
			Verify:      true,
			Reset:       true,
			DryRun:      true,
			Stdout:      &out,
			Stderr:      &out,
		})
		if skipErr != nil {
			t.Fatalf("--skip-region=.qspi_flash failed: %v", skipErr)
		}
		if len(plan.Steps) != 1 {
			t.Fatalf("expected 1 J-Link step after --skip-region, got %d", len(plan.Steps))
		}
	}
}

func TestUF2EncodingAndTargetConfigCollisionGuard(t *testing.T) {
	uf2Bytes, err := elfimg.EncodeUF2([]elfimg.Segment{{Addr: 0x08000000, Data: make([]byte, 300)}}, 0x68ed2b88)
	if err != nil {
		t.Fatalf("EncodeUF2 failed: %v", err)
	}
	if len(uf2Bytes) != 1024 { // 2 blocks of 512 bytes
		t.Fatalf("expected 1024 UF2 bytes, got %d", len(uf2Bytes))
	}

	tmp := t.TempDir()
	// Ensure a directory named "target" does not collide with target.yaml discovery.
	if err := os.MkdirAll(filepath.Join(tmp, "target"), 0o755); err != nil {
		t.Fatal(err)
	}
	found, err := DiscoverTargetConfig(tmp)
	if err != nil || found != "" {
		t.Fatalf("expected empty discovery when only target/ directory exists, got %q (%v)", found, err)
	}

	// Ensure passing a probe-rs chip YAML to LoadTargetConfig gives a clear hint.
	probeYAML := filepath.Join(tmp, "target", "chip.yaml")
	_ = os.WriteFile(probeYAML, []byte("name: STM32\nvariants:\n  - name: STM32H747XI\n"), 0o644)
	if _, loadErr := LoadTargetConfig(probeYAML); loadErr == nil || !strings.Contains(loadErr.Error(), "probe-rs chip description") {
		t.Fatalf("expected probe-rs YAML hint error, got: %v", loadErr)
	}
}

func TestCustomYAMLSubdirectoryFallbackResolution(t *testing.T) {
	modRoot := t.TempDir()
	cfgDir := filepath.Join(modRoot, "configs")
	loaderDir := filepath.Join(modRoot, "cmsis-loader")
	cmdAppDir := filepath.Join(modRoot, "cmd", "app")
	for _, d := range []string{cfgDir, loaderDir, cmdAppDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(modRoot, "go.mod"), []byte("module example.com/test\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modRoot, "main.go"), []byte("package main\nfunc main() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cmdAppDir, "main.go"), []byte("package main\nfunc main() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	flmFile := filepath.Join(loaderDir, "at25sf128a_giga_r1.FLM")
	buildSyntheticFLM(t, flmFile, "AT25SF128A", 0x90000000, 0x01000000, 0x1000)

	yamlContent := `package: ./cmd/app
cpu: stm32h747xi
float: hardfp
output: ./bin/custom.elf
flash:
  image: ./bin/prebuilt.elf
  programmer: jlink
  loaders:
    - path: cmsis-loader/at25sf128a_giga_r1.FLM
`
	customYAML := filepath.Join(cfgDir, "provision.yaml")
	if err := os.WriteFile(customYAML, []byte(yamlContent), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg, err := LoadTargetConfig(customYAML)
	if err != nil {
		t.Fatalf("LoadTargetConfig failed: %v", err)
	}
	cfg.FallbackDir = modRoot

	if got := cfg.ResolvePath(cfg.Flash.Loaders[0].Path); got != flmFile {
		t.Fatalf("expected FallbackDir loader path %q, got %q", flmFile, got)
	}
	wantOut := filepath.Join(modRoot, "bin", "custom.elf")
	if got := cfg.ResolveOutputPath(cfg.Output); got != wantOut {
		t.Fatalf("expected ResolveOutputPath %q, got %q", wantOut, got)
	}
	wantParentOut := filepath.Join(cfgDir, "..", "bin", "parent.elf")
	if got := cfg.ResolveOutputPath("../bin/parent.elf"); got != filepath.Clean(wantParentOut) {
		t.Fatalf("expected parent-relative ResolveOutputPath %q, got %q", filepath.Clean(wantParentOut), got)
	}
	if got := cfg.ResolvePackagePath(cfg.Package); got != cmdAppDir {
		t.Fatalf("expected ResolvePackagePath %q, got %q", cmdAppDir, got)
	}
	if got := cfg.ResolvePackagePath("."); got != modRoot {
		t.Fatalf("expected ResolvePackagePath('.') from non-Go configs/ dir to return %q, got %q", modRoot, got)
	}
}

func TestAnalyzeSizeAndOverlappingRegions(t *testing.T) {
	tmp := t.TempDir()
	meta := &elfimg.TargetMetadata{
		CPU:               "stm32h747xi",
		CompilerVersion:   "v0.1.0-test",
		Optimization:      "s",
		DefaultTextRegion: "FLASH",
		DefaultRAMRegion:  "SRAM_AXI",
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH1", Origin: 0x08000000, Size: 0x100000, NonVolatile: true},
			{Name: "FLASH2", Origin: 0x08100000, Size: 0x100000, NonVolatile: true},
			{Name: "FLASH", Origin: 0x08000000, Size: 0x200000, NonVolatile: true},
			{Name: "SRAM_AXI", Origin: 0x24000000, Size: 0x80000, NonVolatile: false},
		},
	}
	encoded, err := meta.Encode()
	if err != nil {
		t.Fatal(err)
	}
	elfPath := filepath.Join(tmp, "sized.elf")
	buildSyntheticELF(t, elfPath, []elfimg.Segment{
		{Addr: 0x08000000, Data: make([]byte, 4096)},
		{Addr: 0x90000000, Data: make([]byte, 2048)},
	}, elfimg.TargetMetadataSection, encoded)

	extra := []elfimg.MemoryRegion{
		{Name: "AT25SF128A", Origin: 0x90000000, Size: 0x01000000, NonVolatile: true},
	}
	report, err := elfimg.AnalyzeSize(elfPath, nil, extra)
	if err != nil {
		t.Fatalf("AnalyzeSize failed: %v", err)
	}
	if report.CompilerVersion != "v0.1.0-test" || report.Optimization != "s" {
		t.Fatalf("unexpected compiler/opt metadata in SizeReport: %+v", report)
	}
	// FLASH1 and FLASH2 should be collapsed under aggregate FLASH (2 MB).
	var sawFlash, sawQSPI bool
	for _, r := range report.Regions {
		if r.Name == "FLASH1" || r.Name == "FLASH2" {
			t.Fatalf("expected sub-banks FLASH1/FLASH2 to be deduplicated under FLASH, got %+v", report.Regions)
		}
		if r.Name == "FLASH" && r.Size == 0x200000 {
			sawFlash = true
		}
		if r.Name == "AT25SF128A" && r.Used == 2048 {
			sawQSPI = true
		}
	}
	if !sawFlash || !sawQSPI {
		t.Fatalf("missing expected FLASH or AT25SF128A region in %+v", report.Regions)
	}
}

func TestArduinoBossacDiscovery(t *testing.T) {
	fakeArduino := t.TempDir()
	older := filepath.Join(fakeArduino, "packages", "adafruit", "tools", "bossac", "1.7.0", "bossac")
	newer := filepath.Join(fakeArduino, "packages", "arduino", "tools", "bossac", "1.9.1-arduino2", "bossac")
	for _, p := range []string{older, newer} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	drv, ok := LookupDriver("bossac")
	if !ok {
		t.Fatal("bossac driver not registered")
	}
	resolved, avail := drv.Available(map[string]string{
		"PATH":             t.TempDir(), // empty PATH so fallback must be used
		"ARDUINO_DATA_DIR": fakeArduino,
		"HOME":             t.TempDir(),
	})
	if !avail {
		t.Fatal("expected bossac to be discovered from ARDUINO_DATA_DIR")
	}
	if resolved != newer {
		t.Fatalf("expected newest bossac %q, got %q", newer, resolved)
	}

	// Verify bootloader overlap protection rejects 0x0-linked ATSAMD21 images.
	meta := &elfimg.TargetMetadata{
		CPU:    "atsamd21g18a",
		Series: "ATSAMD21",
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH", Origin: 0x0, Size: 256 * 1024, NonVolatile: true},
		},
	}
	encoded, err := meta.Encode()
	if err != nil {
		t.Fatal(err)
	}
	zeroELF := filepath.Join(fakeArduino, "zero.elf")
	buildSyntheticELF(t, zeroELF, []elfimg.Segment{{Addr: 0x0, Data: []byte{1, 2, 3, 4}}}, elfimg.TargetMetadataSection, encoded)
	if _, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "bossac",
		Image:      Image{Path: zeroELF},
		DryRun:     true,
		Env:        map[string]string{"PATH": t.TempDir(), "ARDUINO_DATA_DIR": fakeArduino, "HOME": t.TempDir()},
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	}); err == nil || !strings.Contains(err.Error(), "overlaps the SAM-BA bootloader") {
		t.Fatalf("expected bootloader overlap error for 0x0 ATSAMD21 ELF, got: %v", err)
	}

	// Verify 0x2000-linked ATSAMD21 ELF plans cleanly with Arduino bossac, -U, and -o0x2000.
	offsetELF := filepath.Join(fakeArduino, "app.elf")
	buildSyntheticELF(t, offsetELF, []elfimg.Segment{{Addr: 0x2000, Data: []byte{1, 2, 3, 4}}}, elfimg.TargetMetadataSection, encoded)
	plan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "bossac",
		Probe:      "/dev/ttyACM0",
		Image:      Image{Path: offsetELF},
		Verify:     true,
		Reset:      true,
		DryRun:     true,
		Env:        map[string]string{"PATH": t.TempDir(), "ARDUINO_DATA_DIR": fakeArduino, "HOME": t.TempDir()},
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("bossac Plan failed: %v", err)
	}
	if len(plan.Steps) != 1 || plan.Steps[0].Binary != newer {
		t.Fatalf("unexpected bossac binary in plan: %+v", plan.Steps)
	}
	joinedArgs := strings.Join(plan.Steps[0].Args, " ")
	for _, want := range []string{"--port=ttyACM0", "-U", "-e", "-w", "-v", "-o0x2000", "-b", "-R"} {
		if !strings.Contains(joinedArgs, want) {
			t.Fatalf("expected %q in bossac args %q", want, joinedArgs)
		}
	}

	// Verify standalone non-PATH BOSSA discovery across Windows, macOS, and Linux.
	t.Run("standalone_windows_program_files_x86", func(t *testing.T) {
		pf86 := t.TempDir()
		winBossac := filepath.Join(pf86, "BOSSA", "bossac.exe")
		if err := os.MkdirAll(filepath.Dir(winBossac), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(winBossac, []byte("MZ"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, ok := findStandaloneBossacForOS("windows", map[string]string{
			"ProgramFiles(x86)": pf86,
			"ProgramFiles":      t.TempDir(),
			"ProgramW6432":      t.TempDir(),
			"LOCALAPPDATA":      t.TempDir(),
			"USERPROFILE":       t.TempDir(),
			"HOME":              t.TempDir(),
		})
		if !ok || got != winBossac {
			t.Fatalf("windows standalone bossac = (%q, %v), want %q", got, ok, winBossac)
		}
	})

	t.Run("standalone_darwin_homebrew_and_app", func(t *testing.T) {
		brew := t.TempDir()
		macBossac := filepath.Join(brew, "bin", "bossac")
		if err := os.MkdirAll(filepath.Dir(macBossac), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(macBossac, []byte("#!/bin/sh\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		got, ok := findStandaloneBossacForOS("darwin", map[string]string{
			"HOMEBREW_PREFIX": brew,
			"HOME":            t.TempDir(),
		})
		if !ok || got != macBossac {
			t.Fatalf("darwin standalone bossac = (%q, %v), want %q", got, ok, macBossac)
		}
	})

	t.Run("standalone_linux_local_bin_and_platformio", func(t *testing.T) {
		home := t.TempDir()
		localBossac := filepath.Join(home, ".local", "bin", "bossac")
		if err := os.MkdirAll(filepath.Dir(localBossac), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(localBossac, []byte("#!/bin/sh\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		got, ok := findStandaloneBossacForOS("linux", map[string]string{
			"HOME": home,
		})
		if !ok || got != localBossac {
			t.Fatalf("linux standalone bossac = (%q, %v), want %q", got, ok, localBossac)
		}
	})
	if !isKnownSAMBABootloaderPort("239a", "000b") || isKnownSAMBABootloaderPort("239a", "800b") {
		t.Fatal("expected 239a:000b to be recognized as SAM-BA bootloader and 239a:800b as application")
	}
	if !isKnownSAMBABootloaderPort("2341", "004d") || isKnownSAMBABootloaderPort("2341", "804d") {
		t.Fatal("expected 2341:004d to be recognized as SAM-BA bootloader and 2341:804d as application")
	}
}

func TestMultiCoreTargetConfigAndQEMULoader(t *testing.T) {
	dir := t.TempDir()
	yamlPath := filepath.Join(dir, "target.yaml")
	yamlSrc := `opt: z
debug: true
flash:
  programmer: qemu
  qemu:
    machine: mps2-an521
    cpu: cortex-m33
cores:
  - name: cpu0
    package: ./cpu0
    cpu: mps2an521-cpu0
    float: hardfp
    output: build/cpu0.elf
  - name: cpu1
    package: ./cpu1
    cpu: mps2an521-cpu1
    float: hardfp
    output: build/cpu1.elf
    flash:
      reset: false
`
	if err := os.WriteFile(yamlPath, []byte(yamlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadTargetConfig(yamlPath)
	if err != nil {
		t.Fatalf("LoadTargetConfig: %v", err)
	}
	if !cfg.IsMultiCore() {
		t.Fatal("expected IsMultiCore() == true")
	}
	cores, err := cfg.ExpandCores("")
	if err != nil {
		t.Fatalf("ExpandCores: %v", err)
	}
	if len(cores) != 2 {
		t.Fatalf("expected 2 cores, got %d", len(cores))
	}
	if cores[0].Name != "cpu0" || cores[0].Optimization != "z" || cores[0].Flash.Programmer != "qemu" {
		t.Fatalf("unexpected inherited defaults on cpu0: %+v", cores[0])
	}
	if cores[1].Name != "cpu1" || cores[1].Flash.Reset == nil || *cores[1].Flash.Reset != false {
		t.Fatalf("unexpected cpu1 config: %+v", cores[1])
	}

	single, err := cfg.ExpandCores("cpu1")
	if err != nil || len(single) != 1 || single[0].CPU != "mps2an521-cpu1" {
		t.Fatalf("ExpandCores(cpu1) = (%+v, %v)", single, err)
	}

	cpu0ELF := filepath.Join(dir, "cpu0.elf")
	cpu1ELF := filepath.Join(dir, "cpu1.elf")
	buildSyntheticELF(t, cpu0ELF, []elfimg.Segment{{Addr: 0x10000000, Data: []byte{1, 2, 3, 4}}}, "", nil)
	buildSyntheticELF(t, cpu1ELF, []elfimg.Segment{{Addr: 0x10200000, Data: []byte{5, 6, 7, 8}}}, "", nil)

	qDrv := &qemuDriver{}
	plan, err := qDrv.Plan(&Request{
		Programmer:      "qemu",
		Image:           Image{Path: cpu0ELF, Format: elfimg.FormatELF},
		SecondaryImages: []Image{{Path: cpu1ELF, Format: elfimg.FormatELF}},
		QEMUConfig:      cores[0].Flash.QEMU,
	})
	if err != nil {
		t.Fatalf("qemu Plan: %v", err)
	}
	if len(plan.Steps) != 1 {
		t.Fatalf("expected 1 QEMU step, got %d", len(plan.Steps))
	}
	argsStr := strings.Join(plan.Steps[0].Args, " ")
	wantLoader := "loader,file=" + cpu1ELF + ",cpu-num=1"
	if !strings.Contains(argsStr, wantLoader) || !strings.Contains(argsStr, "-kernel "+cpu0ELF) {
		t.Fatalf("unexpected QEMU multi-ELF args: %s", argsStr)
	}
}

func TestESP32C3BackendsPlan(t *testing.T) {
	dir := t.TempDir()
	meta := &elfimg.TargetMetadata{
		CPU:     "esp32c3",
		Series:  "ESP32C3",
		Arch:    "riscv32",
		CPUType: "rv32imc",
		Memories: []elfimg.MemoryRegion{
			{Name: "IROM", Origin: 0x42000000, Size: 4 << 20, NonVolatile: true},
			{Name: "DROM", Origin: 0x3C000000, Size: 4 << 20, NonVolatile: true},
			{Name: "IRAM", Origin: 0x40380000, Size: 312 << 10},
			{Name: "DRAM", Origin: 0x3FC80000, Size: 376 << 10},
		},
		Flash: elfimg.FlashSpec{
			DefaultProgrammer: "espserial",
			DebugInterface:    "jtag",
			OpenOCDTarget:     "esp32c3",
			ProbeRsChip:       "esp32c3",
			JLinkDevice:       "ESP32-C3",
			ESPChip:           "esp32c3",
		},
	}
	encoded, err := meta.Encode()
	if err != nil {
		t.Fatal(err)
	}
	elfPath := filepath.Join(dir, "esp32c3.elf")
	buildSyntheticELF(t, elfPath, []elfimg.Segment{
		{Addr: 0x3C000020, Data: []byte("rodata")},
		{Addr: 0x42010020, Data: []byte{0x13, 0x00, 0x00, 0x00}},
	}, elfimg.TargetMetadataSection, encoded)

	// 1. Default auto-select picks espserial without touching bootloader.
	autoPlan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "auto",
		Probe:      "/dev/ttyUSB0",
		Image:      Image{Path: elfPath},
		Verify:     true,
		Reset:      true,
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "work-auto"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("espserial auto Plan: %v", err)
	}
	if autoPlan.Driver != "espserial" || len(autoPlan.StagedFiles) != 1 {
		t.Fatalf("expected espserial app-only plan, got driver=%s staged=%d", autoPlan.Driver, len(autoPlan.StagedFiles))
	}

	// 2. OpenOCD uses interface/esp_usb_jtag.cfg, target/esp32c3.cfg, and program_esp.
	ocdPlan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer:      "openocd",
		Image:           Image{Path: elfPath},
		Verify:          true,
		Reset:           true,
		WriteBootloader: true,
		DryRun:          true,
		WorkDir:         filepath.Join(dir, "work-ocd"),
		Stdout:          &bytes.Buffer{},
		Stderr:          &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("openocd Plan: %v", err)
	}
	ocdArgs := strings.Join(ocdPlan.Steps[0].Args, " ")
	for _, want := range []string{
		"-f interface/esp_usb_jtag.cfg",
		"-f target/esp32c3.cfg",
		"bootloader.bin} 0x0 verify",
		"partitions.bin} 0x8000 verify",
		"app.bin} 0x10000 verify reset exit",
	} {
		if !strings.Contains(ocdArgs, want) {
			t.Fatalf("openocd args missing %q in %q", want, ocdArgs)
		}
	}
	if strings.Contains(ocdArgs, "transport select") {
		t.Fatalf("openocd args should not force transport select on esp_usb_jtag: %q", ocdArgs)
	}

	// 3. probe-rs flashes only app.bin at 0x10000 by default (leaving bootloader untouched).
	prsPlan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "probe-rs",
		Image:      Image{Path: elfPath},
		Verify:     true,
		Reset:      true,
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "work-probers"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("probe-rs Plan: %v", err)
	}
	if len(prsPlan.Steps) != 2 {
		t.Fatalf("expected download + reset steps in probe-rs plan, got %d", len(prsPlan.Steps))
	}
	prsArgs := strings.Join(prsPlan.Steps[0].Args, " ")
	for _, want := range []string{"--chip esp32c3", "--protocol jtag", "--binary-format bin", "--base-address 0x10000"} {
		if !strings.Contains(prsArgs, want) {
			t.Fatalf("probe-rs args missing %q in %q", want, prsArgs)
		}
	}

	// 4. J-Link uses JTAG, device ESP32-C3, and loadbin at physical flash offset.
	jlPlan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "jlink",
		Image:      Image{Path: elfPath},
		Verify:     true,
		Reset:      true,
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "work-jlink"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("jlink Plan: %v", err)
	}
	jlScript := jlPlan.StagedFiles[len(jlPlan.StagedFiles)-1].Content
	for _, want := range []string{"si JTAG", "device ESP32-C3", "loadbin", "0x00010000", "verifybin"} {
		if !strings.Contains(jlScript, want) {
			t.Fatalf("jlink script missing %q in:\n%s", want, jlScript)
		}
	}
	jDrv := &jlinkDriver{}
	if gotCore := jDrv.resolveCore(&Request{Target: meta}); gotCore != "JLINK_CORE_RISCV" {
		t.Fatalf("resolveCore = %q, want JLINK_CORE_RISCV", gotCore)
	}
	if gotVendor := jDrv.resolveVendor(&Request{Target: meta}, "ESP32-C3"); gotVendor != "Espressif" {
		t.Fatalf("resolveVendor = %q, want Espressif", gotVendor)
	}
}

func TestESP32S2ExternalJTAGBackends(t *testing.T) {
	dir := t.TempDir()
	elfPath := filepath.Join(dir, "esp32s2.elf")

	meta := &elfimg.TargetMetadata{
		CPU:  "esp32s2",
		Arch: "xtensa",
		Memories: []elfimg.MemoryRegion{
			{Name: "IROM", Origin: 0x40080000, Size: 7680 << 10, NonVolatile: true},
			{Name: "DROM", Origin: 0x3F000000, Size: 4032 << 10, NonVolatile: true},
			{Name: "IRAM", Origin: 0x40024000, Size: 288 << 10, NonVolatile: false},
			{Name: "DRAM", Origin: 0x3FFB4000, Size: 288 << 10, NonVolatile: false},
			{Name: "PSRAM", Origin: 0x3F500000, Size: 2 << 20, NonVolatile: false},
		},
		Flash: elfimg.FlashSpec{
			DefaultProgrammer: "espserial",
			DebugInterface:    "jtag",
			OpenOCDTarget:     "esp32s2",
			ProbeRsChip:       "esp32s2",
			ESPChip:           "esp32s2",
		},
	}
	metaJSON, err := meta.Encode()
	if err != nil {
		t.Fatalf("meta.Encode: %v", err)
	}
	buildSyntheticELF(t, elfPath, []elfimg.Segment{
		{Addr: 0x3F000020, Data: make([]byte, 256)},
		{Addr: 0x40080020, Data: make([]byte, 64)},
	}, elfimg.TargetMetadataSection, metaJSON)

	// OpenOCD on ESP32-S2 must NOT default to esp_usb_jtag.cfg (the S2 has only
	// external JTAG on GPIO39-42), and selects jlink.cfg + JTAG transport when
	// given a J-Link probe selector.
	ocdDefault, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "openocd",
		Image:      Image{Path: elfPath},
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "ocd-default"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("openocd default Plan: %v", err)
	}
	ocdArgs := strings.Join(ocdDefault.Steps[0].Args, " ")
	if strings.Contains(ocdArgs, "esp_usb_jtag.cfg") {
		t.Fatalf("esp32s2 openocd plan unexpectedly used esp_usb_jtag.cfg: %s", ocdArgs)
	}
	for _, want := range []string{"-f interface/cmsis-dap.cfg", "-c transport select jtag", "-f target/esp32s2.cfg", "program_esp"} {
		if !strings.Contains(ocdArgs, want) {
			t.Fatalf("openocd default args missing %q in %q", want, ocdArgs)
		}
	}

	ocdJLink, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "openocd",
		Probe:      "1366:1020",
		Image:      Image{Path: elfPath},
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "ocd-jlink"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("openocd jlink Plan: %v", err)
	}
	ocdJLinkArgs := strings.Join(ocdJLink.Steps[0].Args, " ")
	for _, want := range []string{"-f interface/jlink.cfg", "-c transport select jtag", "-f target/esp32s2.cfg"} {
		if !strings.Contains(ocdJLinkArgs, want) {
			t.Fatalf("openocd jlink args missing %q in %q", want, ocdJLinkArgs)
		}
	}
	if strings.Contains(ocdJLinkArgs, "adapter serial") {
		t.Fatalf("openocd jlink args passed VID:PID as adapter serial: %q", ocdJLinkArgs)
	}

	// probe-rs uses external JTAG (e.g. through a J-Link probe) with --chip esp32s2.
	prsPlan, err := PrepareAndProgram(context.Background(), &Request{
		Programmer: "probe-rs",
		Probe:      "1366:1020",
		Image:      Image{Path: elfPath},
		Verify:     true,
		Reset:      true,
		DryRun:     true,
		WorkDir:    filepath.Join(dir, "probers"),
		Stdout:     &bytes.Buffer{},
		Stderr:     &bytes.Buffer{},
	})
	if err != nil {
		t.Fatalf("probe-rs Plan: %v", err)
	}
	prsArgs := strings.Join(prsPlan.Steps[0].Args, " ")
	for _, want := range []string{"--chip esp32s2", "--protocol jtag", "--probe 1366:1020", "--base-address 0x10000"} {
		if !strings.Contains(prsArgs, want) {
			t.Fatalf("probe-rs args missing %q in %q", want, prsArgs)
		}
	}
}
