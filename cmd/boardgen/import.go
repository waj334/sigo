package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"
)

// CircuitPython's board pins.c maps silkscreen names to MCU pins. Names in
// silkscreen style (D13, A0, SCK, TX1) are kept as they are; descriptive
// names become Go identifiers; aliases CircuitPython keeps for
// compatibility are dropped.
var cpRename = map[string]string{
	"NEOPIXEL": "NeoPixel", "NEOPIXEL_POWER": "NeoPixelPower",
	"DOTSTAR_DATA": "DotStarData", "DOTSTAR_CLOCK": "DotStarClock",
	"VOLTAGE_MONITOR": "VoltageMonitor", "SMPS_MODE": "SMPSMode", "VBUS_SENSE": "VBUSSense",
	"LED_R": "LEDRed", "LED_G": "LEDGreen", "LED_B": "LEDBlue",
	"LED_RX": "LEDRX", "LED_TX": "LEDTX",
	"LED_INVERTED": "LED", "RX_LED_INVERTED": "LEDRX", "TX_LED_INVERTED": "LEDTX",
	"SW_A": "SwitchA", "SW_BOOT": "SwitchBoot",
	"CAN_RX": "CANRX", "CAN_TX": "CANTX", "CAN_STANDBY": "CANStandby", "BOOST_ENABLE": "BoostEnable",
	"SD_MOSI": "SDMOSI", "SD_MISO": "SDMISO", "SD_SCK": "SDSCK", "SD_CS": "SDCS",
	"SD_CARD_DETECT": "SDCardDetect",
	"ESP_RESET":      "NINAReset", "ESP_MOSI": "NINAMOSI", "ESP_MISO": "NINAMISO", "ESP_CS": "NINACS",
	"ESP_SCK": "NINASCK", "ESP_TX": "NINATX", "ESP_RX": "NINARX", "ESP_GPIO0": "NINAGPIO0",
	"ESP_BUSY": "NINABusy",
	"SPICE_CS": "SPCECS", "SPICE_SCK": "SPCESCK", "SPICE_TX": "SPCETX", "SPICE_RX": "SPCERX",
	"SPICE_BL": "SPCEBL", "BAT_ADC_EN": "BatteryADCEnable",
}

var (
	cpDrop = regexp.MustCompile(`^(APA102_\w+|GP\d+_A\d|PCC_\w+|SDIO_\w+|BATTERY|BUTTON|BOOT|USER_SW|L|IO\d+|` +
		`YELLOW_LED_INVERTED|BLUE_LED\d_INVERTED|TFT_BACKLIGHT)$`)
	silkscreen = regexp.MustCompile(`^[A-Z]+\d*[NP]?$`)
	cpEntry    = regexp.MustCompile(`MP_QSTR_(\w+)\)\s*,\s*MP_ROM_PTR\(&pin_(\w+)\)`)
)

var cpComments = map[string]string{
	"LED": "on-board LED", "NeoPixel": "on-board NeoPixel", "DotStarData": "on-board DotStar",
	"DotStarClock": "on-board DotStar", "NeoPixelPower": "NeoPixel power enable",
	"VoltageMonitor": "battery/supply voltage divider",
}

// importCircuitPython fills a draft spec from a CircuitPython pins.c, read
// from a file or an https URL. The default UART, SPI and I2C buses are
// added when the board has TX/RX, SCK/MOSI/MISO and SDA/SCL.
func importCircuitPython(src string, s *Spec) error {
	text, err := readSource(src)
	if err != nil {
		return err
	}
	if strings.HasPrefix(src, "https://") {
		s.Sources = append(s.Sources, src)
	}
	first := map[string]string{} // MCU pin -> first name given to it
	seen := map[string]bool{}
	for _, m := range cpEntry.FindAllStringSubmatch(text, -1) {
		raw, mcu := m[1], m[2]
		if cpDrop.MatchString(raw) || strings.HasPrefix(mcu, "CYW") {
			continue // dropped alias, or a GPIO of the radio rather than the MCU
		}
		name, renamed := cpRename[raw]
		if !renamed {
			name = raw
			if !silkscreen.MatchString(raw) {
				name = camel(raw)
				renamed = true
				fmt.Fprintf(os.Stderr, "boardgen: renamed %s to %s; check the name\n", raw, name)
			}
		}
		if seen[name] {
			continue
		}
		seen[name] = true
		value := mcu
		if f, ok := first[mcu]; ok {
			value = f
		} else {
			first[mcu] = name
		}
		p := Pin{Name: name, Pin: value, Comment: cpComments[name]}
		if strings.HasSuffix(raw, "_INVERTED") {
			p.Comment = "active low"
		}
		if renamed {
			s.Onboard = append(s.Onboard, p)
		} else {
			s.Header = append(s.Header, p)
		}
	}
	if len(s.Header)+len(s.Onboard) == 0 {
		return fmt.Errorf("%s: no pins found", src)
	}
	if seen["TX"] && seen["RX"] {
		s.UARTs = append(s.UARTs, UART{Name: "UART", TX: "TX", RX: "RX", Instance: noInstance})
	}
	if seen["SCK"] && seen["MOSI"] && seen["MISO"] {
		s.SPIs = append(s.SPIs, SPI{Name: "SPI", SCK: "SCK", SDO: "MOSI", SDI: "MISO", Instance: noInstance})
	}
	if seen["SDA"] && seen["SCL"] {
		s.I2Cs = append(s.I2Cs, I2C{Name: "I2C", SDA: "SDA", SCL: "SCL", Instance: noInstance})
	}
	return nil
}

func readSource(src string) (string, error) {
	if !strings.HasPrefix(src, "https://") {
		b, err := os.ReadFile(src)
		return string(b), err
	}
	// GitHub page links are fetched from the raw file host.
	url := src
	if rest, ok := strings.CutPrefix(url, "https://github.com/"); ok {
		url = "https://raw.githubusercontent.com/" + strings.Replace(rest, "/blob/", "/", 1)
	}
	client := http.Client{Timeout: 30 * time.Second}
	resp, err := client.Get(url)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%s: %s", url, resp.Status)
	}
	b, err := io.ReadAll(resp.Body)
	return string(b), err
}

// camel turns NAME_WITH_PARTS into NameWithParts, keeping parts of up to
// three letters (likely acronyms) upper case.
func camel(s string) string {
	var out strings.Builder
	for _, part := range strings.Split(s, "_") {
		if len(part) <= 3 {
			out.WriteString(part)
			continue
		}
		out.WriteString(part[:1] + strings.ToLower(part[1:]))
	}
	return out.String()
}
