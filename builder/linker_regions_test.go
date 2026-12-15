package builder

import (
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestApplyRegionDefines(t *testing.T) {
	meta := &elfimg.TargetMetadata{
		CPU:               "stm32h750vb",
		DefaultTextRegion: "FLASH",
		DefaultRAMRegion:  "SRAM_AXI",
		Memories:          []elfimg.MemoryRegion{{Name: "FLASH"}, {Name: "QSPI"}, {Name: "SRAM_AXI"}, {Name: "DTCM"}},
	}
	if err := applyRegionDefines(map[string]string{"TEXT_REGION": "QSPI", "STACK_REGION": "DTCM", "OTHER": "x"}, meta); err != nil {
		t.Fatal(err)
	}
	if meta.DefaultTextRegion != "QSPI" || meta.DefaultStackRegion != "DTCM" || meta.DefaultRAMRegion != "SRAM_AXI" {
		t.Errorf("metadata not updated: %+v", meta)
	}

	err := applyRegionDefines(map[string]string{"RAM_REGION": "SRAM9"}, meta)
	if err == nil || !strings.Contains(err.Error(), `"SRAM9"`) || !strings.Contains(err.Error(), "FLASH, QSPI, SRAM_AXI, DTCM") {
		t.Errorf("unknown region: err %v", err)
	}
}
