package flm

import "testing"

func TestBuiltinSTM32H750W25Q64(t *testing.T) {
	ldr, err := Builtin("stm32h750-w25q64", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if ldr.Version != 0x0101 || ldr.DeviceType != 5 {
		t.Errorf("version %#x, device type %d; want 0x101, 5 (EXTSPI)", ldr.Version, ldr.DeviceType)
	}
	if ldr.BaseAddr != 0x9000_0000 || ldr.Size != 8<<20 || ldr.PageSize != 256 || ldr.EmptyValue != 0xFF {
		t.Errorf("base %#x size %#x page %d empty %#x", ldr.BaseAddr, ldr.Size, ldr.PageSize, ldr.EmptyValue)
	}
	if len(ldr.Sectors) != 1 || ldr.Sectors[0] != (Sector{Size: 4096, Offset: 0}) {
		t.Errorf("sectors %+v; want one 4 KB sector run from 0", ldr.Sectors)
	}
	if ldr.CodeLoadAddr != 0 || ldr.InstructionsB64 == "" {
		t.Fatalf("code at %#x, %d base64 bytes; want code at 0", ldr.CodeLoadAddr, len(ldr.InstructionsB64))
	}
	// Entry points are Thumb functions inside the code blob, and the data
	// section follows the code.
	for name, pc := range map[string]uint64{
		"Init": ldr.PCInit, "UnInit": ldr.PCUnInit,
		"EraseSector": ldr.PCEraseSector, "ProgramPage": ldr.PCProgramPage,
	} {
		if pc&1 == 0 || pc >= ldr.DataSectionOffset {
			t.Errorf("%s at %#x; want an odd offset below the data section (%#x)", name, pc, ldr.DataSectionOffset)
		}
	}
	if ldr.PCEraseAll == nil {
		t.Error("EraseChip missing")
	}
	if ldr.Slug != "stm32h750_w25q64" {
		t.Errorf("slug %q", ldr.Slug)
	}
}

func TestBuiltinUnknown(t *testing.T) {
	if _, err := Builtin("no-such-loader", t.TempDir()); err == nil {
		t.Fatal("want an error for an unknown loader")
	}
}
