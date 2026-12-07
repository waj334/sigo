package programmer

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestNRFDFUCRC16AndHCIPacket(t *testing.T) {
	// Reference vector matching Adafruit_nRF52_nrfutil crc16.calc_crc16(b"123456789", 0xffff) == 0x29B1 (CCITT-FALSE).
	gotCRC := nrfDFUCRC16([]byte("123456789"), 0xFFFF)
	if gotCRC != 0x29B1 {
		t.Fatalf("nrfDFUCRC16(\"123456789\") = 0x%04x, want 0x29B1", gotCRC)
	}

	var seq uint8
	stopPayload := []byte{0x05, 0x00, 0x00, 0x00}
	pkt := encodeNRFDFUHCIPacket(&seq, stopPayload)
	if seq != 1 {
		t.Fatalf("seq = %d, want 1", seq)
	}
	if len(pkt) < 10 || pkt[0] != 0xC0 || pkt[len(pkt)-1] != 0xC0 {
		t.Fatalf("invalid SLIP delimiters: %x", pkt)
	}
	decoded, err := nrfSLIPDecode(pkt[1 : len(pkt)-1])
	if err != nil {
		t.Fatalf("nrfSLIPDecode: %v", err)
	}
	// Header checksum: (hdr[0]+hdr[1]+hdr[2]+hdr[3]) & 0xFF == 0.
	sum := (int(decoded[0]) + int(decoded[1]) + int(decoded[2]) + int(decoded[3])) & 0xFF
	if sum != 0 {
		t.Fatalf("HCI header checksum sum = 0x%02x, want 0", sum)
	}
	if !bytes.Equal(decoded[4:8], stopPayload) {
		t.Fatalf("payload = %x, want %x", decoded[4:8], stopPayload)
	}
}

func TestFlattenNRF52AppSegments(t *testing.T) {
	segs := []elfimg.Segment{
		{Addr: 0x27000, Data: []byte{1, 2, 3, 4}},
		{Addr: 0x27008, Data: []byte{9, 10}},
	}
	flat, base, err := flattenNRF52AppSegments(segs)
	if err != nil {
		t.Fatalf("flattenNRF52AppSegments: %v", err)
	}
	if base != 0x27000 {
		t.Fatalf("base = 0x%x, want 0x27000", base)
	}
	want := []byte{1, 2, 3, 4, 0xFF, 0xFF, 0xFF, 0xFF, 9, 10}
	if !bytes.Equal(flat, want) {
		t.Fatalf("flat = %x, want %x", flat, want)
	}

	// Reject segment overlapping MBR (< 0x1000).
	if _, _, err := flattenNRF52AppSegments([]elfimg.Segment{{Addr: 0x0, Data: []byte{1}}}); err == nil {
		t.Fatal("expected error for segment at 0x0")
	}
}

func TestBootloaderYAMLConfigAndZeroOffsetELFRejection(t *testing.T) {
	tmp := t.TempDir()
	yamlPath := filepath.Join(tmp, "target.yaml")
	const yamlSrc = `cpu: nrf52840
bootloader: false
cores:
  - name: app
  - name: loader
    bootloader: true
`
	if err := os.WriteFile(yamlPath, []byte(yamlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadTargetConfig(yamlPath)
	if err != nil {
		t.Fatalf("LoadTargetConfig: %v", err)
	}
	if cfg.Bootloader == nil || *cfg.Bootloader != false {
		t.Fatalf("top-level Bootloader = %v, want false", cfg.Bootloader)
	}
	cores, err := cfg.ExpandCores("")
	if err != nil || len(cores) != 2 {
		t.Fatalf("ExpandCores: len=%d err=%v", len(cores), err)
	}
	if cores[0].Bootloader == nil || *cores[0].Bootloader != false {
		t.Fatalf("core[0] inherited Bootloader = %v, want false", cores[0].Bootloader)
	}
	if cores[1].Bootloader == nil || *cores[1].Bootloader != true {
		t.Fatalf("core[1] overridden Bootloader = %v, want true", cores[1].Bootloader)
	}

	// Verify UF2 and BOSSA drivers reject a prebuilt 0x0-linked ELF for SAMD21 and nRF52840
	// rather than silently applying a post-link shift or overwriting/corrupting the bootloader.
	uf2 := &uf2Driver{}
	for _, meta := range []*elfimg.TargetMetadata{
		{CPU: "nrf52840", Series: "nrf52840"},
		{CPU: "atsamd21g18a", Series: "atsamd21"},
	} {
		_, err := uf2.Plan(&Request{
			WorkDir: tmp,
			Target:  meta,
			Image: Image{
				Format:   elfimg.FormatELF,
				Segments: []elfimg.Segment{{Addr: 0x0, Data: []byte{1, 2, 3, 4}}},
			},
		})
		if err == nil {
			t.Fatalf("expected uf2.Plan to reject 0x0-linked ELF for %s", meta.CPU)
		}
	}
}

func TestNoBootloaderDriverSelectionAndMaskROMUF2(t *testing.T) {
	tmp := t.TempDir()
	fakeProbeRs := filepath.Join(tmp, "probe-rs")
	if err := os.WriteFile(fakeProbeRs, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	nrfMeta := &elfimg.TargetMetadata{
		CPU:    "nrf52840",
		Series: "nrf52840",
		Flash: elfimg.FlashSpec{
			DefaultProgrammer: "uf2",
			ProbeRsChip:       "nRF52840_xxAA",
			UF2FamilyID:       0xADA52840,
		},
	}

	// 1. With NoBootloader=true and Programmer="auto", SelectDriver skips DefaultProgrammer="uf2"
	// and "nrfdfu" and selects the installed SWD probe ("probe-rs").
	drv, err := SelectDriver(&Request{
		Programmer:   "auto",
		NoBootloader: true,
		Target:       nrfMeta,
		Env:          map[string]string{"PATH": tmp},
	})
	if err != nil {
		t.Fatalf("SelectDriver(auto, NoBootloader): %v", err)
	}
	if drv.Name() != "probe-rs" {
		t.Fatalf("SelectDriver(auto, NoBootloader) = %q, want \"probe-rs\"", drv.Name())
	}

	// 2. Explicit flash-resident bootloader drivers are rejected with --no-bootloader.
	for _, bad := range []string{"uf2", "nrfdfu", "bossac"} {
		if _, err := SelectDriver(&Request{
			Programmer:   bad,
			NoBootloader: true,
			Target:       nrfMeta,
			Env:          map[string]string{"PATH": tmp},
		}); err == nil {
			t.Fatalf("expected conflict error for Programmer=%q with NoBootloader=true", bad)
		}
	}

	// 3. Mask-ROM UF2 targets (RP2040 / RP2350) still allow UF2 even with NoBootloader=true.
	rpMeta := &elfimg.TargetMetadata{
		CPU:    "rp2350",
		Series: "rp2350",
		Flash: elfimg.FlashSpec{
			DefaultProgrammer: "uf2",
			UF2FamilyID:       0xE48BFF59,
		},
	}
	rpDrv, err := SelectDriver(&Request{
		Programmer:   "auto",
		NoBootloader: true,
		Target:       rpMeta,
		Env:          map[string]string{"PATH": tmp},
	})
	if err != nil || rpDrv.Name() != "uf2" {
		t.Fatalf("RP2350 SelectDriver(auto, NoBootloader) = (%v, %v), want uf2", rpDrv, err)
	}
}
