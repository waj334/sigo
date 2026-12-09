package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// esptoolDriver flashes Espressif chips through the ROM serial loader with
// esptool. It writes only the app: it reads the device's partition table,
// writes the partition the bootloader boots by default (factory, else
// ota_0), and erases otadata so the bootloader picks it. The bootloader and
// the partition table are left alone.
type esptoolDriver struct{}

func init() {
	registerDriver(&esptoolDriver{})
}

func (d *esptoolDriver) Name() string { return "esptool" }

func (d *esptoolDriver) binary(env map[string]string) string {
	if v := env["ESPTOOL"]; v != "" {
		return v
	}
	if v := os.Getenv("ESPTOOL"); v != "" {
		return v
	}
	for _, name := range []string{"esptool", "esptool.py"} {
		if p, err := lookPathWithEnv(name, env); err == nil {
			return p
		}
	}
	return "esptool"
}

func (d *esptoolDriver) Available(env map[string]string) (string, bool) {
	p, err := lookPathWithEnv(d.binary(env), env)
	return p, err == nil
}

// espImageOptions returns the image settings for a chip.
func espImageOptions(chip string) (elfimg.ESPImageOptions, error) {
	switch chip {
	case "esp32c3":
		return elfimg.ESP32C3ImageOptions, nil
	case "esp32s3":
		return elfimg.ESP32S3ImageOptions, nil
	}
	return elfimg.ESPImageOptions{}, fmt.Errorf("esptool: unsupported chip %q", chip)
}

func espSerialPort(req *Request) (string, error) {
	if req.Probe != "" {
		return req.Probe, nil
	}
	if p := discoverESPSerialPort(); p != "" {
		return p, nil
	}
	if req.DryRun {
		return "<serial-port>", nil
	}
	return "", errors.New("no serial port found (pass --probe <port>)")
}

func (d *esptoolDriver) Plan(req *Request) (*Plan, error) {
	if req.Image.Format != elfimg.FormatELF {
		return nil, fmt.Errorf("esptool programmer requires an ELF image (got %s)", req.Image.Format)
	}
	chip := ""
	if req.Target != nil {
		chip = req.Target.Flash.ESPChip
	}
	if chip == "" {
		chip = req.DeviceOverride
	}
	opts, err := espImageOptions(chip)
	if err != nil {
		return nil, err
	}
	port, err := espSerialPort(req)
	if err != nil {
		return nil, err
	}
	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	app := filepath.Join(workDir, "app.bin")
	table := filepath.Join(workDir, "partitions.bin")

	bin := d.binary(req.Env)
	base := []string{"--chip", chip, "--port", port}
	afterArgs := []string(nil)
	if !req.Reset {
		afterArgs = []string{"--after", "no_reset"}
	}

	if req.WriteBootloader {
		bootOff, _, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return nil, bErr
		}
		bootPath := filepath.Join(workDir, "bootloader.bin")
		parts := elfimg.DefaultESPPartitions(4 << 20)
		appPart, _ := elfimg.ESPBootApp(parts)
		writeArgs := append(append([]string{}, base...), afterArgs...)
		writeArgs = append(writeArgs, "write_flash",
			hex(bootOff), bootPath,
			hex(elfimg.ESPPartitionTableOffset), table,
			hex(appPart.Offset), app,
		)
		return &Plan{
			Driver:     d.Name(),
			TargetDesc: port,
			StagedFiles: []StagedFile{
				{Path: bootPath, Description: "ESP second-stage bootloader"},
				{Path: table, Description: "ESP default single-app partition table"},
				{Path: app, Description: "ESP app image converted from " + filepath.Base(req.Image.Path)},
			},
			Steps: []CommandStep{{Binary: bin, Args: writeArgs}},
		}, nil
	}

	writeArgs := append(append([]string{}, base...), afterArgs...)
	writeArgs = append(writeArgs, "write_flash", "<app partition offset>", app)
	return &Plan{
		Driver:     d.Name(),
		TargetDesc: port,
		StagedFiles: []StagedFile{
			{Path: app, Description: "ESP app image converted from " + filepath.Base(req.Image.Path)},
		},
		Steps: []CommandStep{
			{Binary: bin, Args: append(append([]string{}, base...), "--after", "no_reset", "read_flash",
				hex(elfimg.ESPPartitionTableOffset), hex(elfimg.ESPPartitionTableSize), table)},
			// The offsets below are placeholders: Execute fills them in
			// from the partition table.
			{Binary: bin, Args: append(append([]string{}, base...), "--after", "no_reset", "erase_region", "<otadata offset>", "<otadata size>")},
			{Binary: bin, Args: writeArgs},
		},
	}, nil
}

func hex(v uint32) string { return "0x" + strconv.FormatUint(uint64(v), 16) }

func (d *esptoolDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	chip := plan.Steps[0].Args[1]
	opts, err := espImageOptions(chip)
	if err != nil {
		return err
	}
	img, err := elfimg.EncodeESPImage(req.Image.Path, opts)
	if err != nil {
		return err
	}

	if req.WriteBootloader {
		_, bootImg, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return bErr
		}
		parts := elfimg.DefaultESPPartitions(4 << 20)
		appPart, _ := elfimg.ESPBootApp(parts)
		if uint32(len(img)) > appPart.Size {
			return fmt.Errorf("esptool: the app (%d bytes) does not fit partition %q (%d bytes)", len(img), appPart.Label, appPart.Size)
		}
		partImg, pErr := elfimg.EncodeESPPartitionTable(parts)
		if pErr != nil {
			return pErr
		}
		if err := os.WriteFile(plan.StagedFiles[0].Path, bootImg, 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(plan.StagedFiles[1].Path, partImg, 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(plan.StagedFiles[2].Path, img, 0o644); err != nil {
			return err
		}
		return runSteps(ctx, req, plan.Steps)
	}

	app := plan.StagedFiles[0].Path
	if err := os.WriteFile(app, img, 0o644); err != nil {
		return err
	}

	read := plan.Steps[0]
	if err := runSteps(ctx, req, []CommandStep{read}); err != nil {
		return fmt.Errorf("esptool: reading the partition table: %w", err)
	}
	tableData, err := os.ReadFile(read.Args[len(read.Args)-1])
	if err != nil {
		return err
	}
	parts, err := elfimg.ParseESPPartitionTable(tableData)
	if err != nil {
		return err
	}
	target, ok := elfimg.ESPBootApp(parts)
	if !ok {
		return errors.New("esptool: the partition table has no factory or ota_0 app partition")
	}
	if uint32(len(img)) > target.Size {
		return fmt.Errorf("esptool: the app (%d bytes) does not fit partition %q (%d bytes)", len(img), target.Label, target.Size)
	}
	if req.Stdout != nil {
		fmt.Fprintf(req.Stdout, "Writing %d bytes to partition %q at %s\n", len(img), target.Label, hex(target.Offset))
	}

	var steps []CommandStep
	if ota, ok := elfimg.ESPOTAData(parts); ok {
		erase := plan.Steps[1]
		erase.Args = append(append([]string{}, erase.Args[:len(erase.Args)-2]...), hex(ota.Offset), hex(ota.Size))
		steps = append(steps, erase)
	}
	write := plan.Steps[2]
	write.Args = append(append([]string{}, write.Args[:len(write.Args)-2]...), hex(target.Offset), app)
	steps = append(steps, write)
	return runSteps(ctx, req, steps)
}
