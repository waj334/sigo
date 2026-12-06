package programmer

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

const espDefaultAppOffset = 0x10000

type espStagedRegion struct {
	Offset      uint32
	Path        string
	Description string
}

func espChipForRequest(req *Request) string {
	if req == nil || req.Target == nil {
		return ""
	}
	return strings.TrimSpace(req.Target.Flash.ESPChip)
}

func espAppOffsetForRequest(req *Request) uint32 {
	if req != nil && req.BaseAddress != nil {
		return uint32(*req.BaseAddress)
	}
	return espDefaultAppOffset
}

func planESPStagedRegions(req *Request, chip string) ([]espStagedRegion, []StagedFile, error) {
	opts, err := espImageOptions(chip)
	if err != nil {
		return nil, nil, err
	}
	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	appPath := filepath.Join(workDir, "app.bin")
	appOff := espAppOffsetForRequest(req)

	var regions []espStagedRegion
	if req.WriteBootloader {
		bootOff, _, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return nil, nil, bErr
		}
		regions = append(regions,
			espStagedRegion{
				Offset:      bootOff,
				Path:        filepath.Join(workDir, "bootloader.bin"),
				Description: "ESP second-stage bootloader",
			},
			espStagedRegion{
				Offset:      elfimg.ESPPartitionTableOffset,
				Path:        filepath.Join(workDir, "partitions.bin"),
				Description: "ESP default single-app partition table",
			},
		)
	}
	regions = append(regions, espStagedRegion{
		Offset:      appOff,
		Path:        appPath,
		Description: "ESP app image converted from " + filepath.Base(req.Image.Path),
	})

	staged := make([]StagedFile, len(regions))
	for i, r := range regions {
		staged[i] = StagedFile{Path: r.Path, Description: r.Description}
	}
	return regions, staged, nil
}

func writeESPStagedRegions(req *Request, chip string) error {
	opts, err := espImageOptions(chip)
	if err != nil {
		return err
	}
	appImg, err := elfimg.EncodeESPImage(req.Image.Path, opts)
	if err != nil {
		return err
	}
	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	if req.WriteBootloader {
		_, bootImg, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return bErr
		}
		parts := elfimg.DefaultESPPartitions(espDefaultFlashSize)
		appPart, _ := elfimg.ESPBootApp(parts)
		if req.BaseAddress == nil && uint32(len(appImg)) > appPart.Size {
			return fmt.Errorf("app (%d bytes) exceeds partition %q (%d bytes)", len(appImg), appPart.Label, appPart.Size)
		}
		partImg, pErr := elfimg.EncodeESPPartitionTable(parts)
		if pErr != nil {
			return pErr
		}
		if err := os.WriteFile(filepath.Join(workDir, "bootloader.bin"), bootImg, 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(workDir, "partitions.bin"), partImg, 0o644); err != nil {
			return err
		}
	}
	return os.WriteFile(filepath.Join(workDir, "app.bin"), appImg, 0o644)
}

// NormalizeOpenOCDTargetCfg expands bare OpenOCD target names (such as
// "esp32c3") into "target/<name>.cfg" while leaving explicit paths or ".cfg"
// filenames unchanged.
func NormalizeOpenOCDTargetCfg(target string) string {
	t := strings.TrimSpace(target)
	if t == "" {
		return ""
	}
	if strings.HasSuffix(t, ".cfg") || strings.ContainsAny(t, "/\\") {
		return t
	}
	return "target/" + t + ".cfg"
}

// DefaultOpenOCDInterfaceCfg returns the default OpenOCD adapter config for
// targetMeta / targetCfg when none is explicitly configured.
func DefaultOpenOCDInterfaceCfg(meta *elfimg.TargetMetadata, targetCfg string) string {
	if meta != nil && (meta.Flash.ESPChip != "" || strings.HasPrefix(strings.ToLower(meta.CPU), "esp32")) {
		return "interface/esp_usb_jtag.cfg"
	}
	if strings.Contains(strings.ToLower(targetCfg), "esp32") {
		return "interface/esp_usb_jtag.cfg"
	}
	return "interface/cmsis-dap.cfg"
}
