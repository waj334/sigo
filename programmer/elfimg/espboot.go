package elfimg

import (
	"crypto/sha256"
	_ "embed"
	"errors"
	"fmt"
	"slices"
)

//go:embed bootloaders/esp32-bootloader.bin
var esp32Bootloader []byte

//go:embed bootloaders/esp32c3-bootloader.bin
var esp32c3Bootloader []byte

//go:embed bootloaders/esp32s2-bootloader.bin
var esp32s2Bootloader []byte

//go:embed bootloaders/esp32s3-bootloader.bin
var esp32s3Bootloader []byte

// ESPBootloader returns the flash offset and second-stage bootloader image for
// chip, with its SPI flash mode, frequency, and size header fields patched from
// opts (and its trailing SHA-256 digest updated when hash_appended is set).
//
// Bundled bootloader binaries are built from Espressif's Apache-2.0 ESP-IDF
// bootloader sources (via esp-rs/espflash).
func ESPBootloader(chip string, opts ESPImageOptions) (offset uint32, img []byte, err error) {
	var raw []byte
	switch chip {
	case "esp32":
		// The original ESP32 ROM loads the bootloader from 4 KB into flash.
		offset = 0x1000
		raw = esp32Bootloader
	case "esp32c3":
		offset = 0x0
		raw = esp32c3Bootloader
	case "esp32s2":
		// Like the original ESP32, the S2's ROM loads the bootloader
		// from 4 KB into flash.
		offset = 0x1000
		raw = esp32s2Bootloader
	case "esp32s3":
		offset = 0x0
		raw = esp32s3Bootloader
	default:
		return 0, nil, fmt.Errorf("esp bootloader: unsupported chip %q", chip)
	}
	if len(raw) < espHeaderLen || raw[0] != espImageMagic {
		return 0, nil, errors.New("esp bootloader: invalid embedded image header")
	}

	out := slices.Clone(raw)
	out[2] = opts.FlashMode
	out[3] = opts.FlashSize<<4 | opts.FlashFreq&0xF
	if out[23] == 1 {
		if len(out) < espHeaderLen+sha256.Size {
			return 0, nil, errors.New("esp bootloader: truncated SHA-256 trailer")
		}
		body := out[:len(out)-sha256.Size]
		sum := sha256.Sum256(body)
		copy(out[len(out)-sha256.Size:], sum[:])
	}
	return offset, out, nil
}

// ESPFlashSizeCode converts a flash capacity in bytes into the 4-bit
// esp_image_flash_size_t header code, defaulting to 4 MB (2) if unknown.
func ESPFlashSizeCode(sizeBytes uint32) byte {
	switch sizeBytes {
	case 1 << 20:
		return 0
	case 2 << 20:
		return 1
	case 4 << 20:
		return 2
	case 8 << 20:
		return 3
	case 16 << 20:
		return 4
	default:
		return 2
	}
}
