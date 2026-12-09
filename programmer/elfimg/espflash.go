package elfimg

import (
	"bytes"
	"fmt"
)

// ESPFlashImage returns a whole flash image of flashSize bytes for chip: the
// second-stage bootloader, the default single-app partition table and the app
// image converted from elfPath, at the offsets the ROM and bootloader read
// them from, with erased (0xFF) flash elsewhere. Emulators that boot from a
// flash file, such as Espressif's QEMU, take it as is.
func ESPFlashImage(elfPath, chip string, opts ESPImageOptions, flashSize uint32) ([]byte, error) {
	opts.FlashSize = ESPFlashSizeCode(flashSize)
	app, err := EncodeESPImage(elfPath, opts)
	if err != nil {
		return nil, err
	}
	bootOff, boot, err := ESPBootloader(chip, opts)
	if err != nil {
		return nil, err
	}
	parts := DefaultESPPartitions(flashSize)
	table, err := EncodeESPPartitionTable(parts)
	if err != nil {
		return nil, err
	}
	appPart, ok := ESPBootApp(parts)
	if !ok {
		return nil, fmt.Errorf("esp flash image: no app partition")
	}
	if uint32(len(app)) > appPart.Size {
		return nil, fmt.Errorf("esp flash image: app (%d bytes) exceeds partition %q (%d bytes)", len(app), appPart.Label, appPart.Size)
	}

	img := bytes.Repeat([]byte{0xFF}, int(flashSize))
	place := func(off uint32, b []byte, what string) error {
		if uint64(off)+uint64(len(b)) > uint64(flashSize) {
			return fmt.Errorf("esp flash image: %s does not fit in %d bytes", what, flashSize)
		}
		copy(img[off:], b)
		return nil
	}
	if err := place(bootOff, boot, "bootloader"); err != nil {
		return nil, err
	}
	if bootOff+uint32(len(boot)) > ESPPartitionTableOffset {
		return nil, fmt.Errorf("esp flash image: bootloader overlaps the partition table")
	}
	if err := place(ESPPartitionTableOffset, table, "partition table"); err != nil {
		return nil, err
	}
	if err := place(appPart.Offset, app, "app"); err != nil {
		return nil, err
	}
	return img, nil
}
