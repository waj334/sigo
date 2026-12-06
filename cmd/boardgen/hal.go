package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

const chipModule = "pkg.si-go.dev/chip"

// family describes a chip family's HAL as far as board packages need it.
type family struct {
	// platformPrefix is the directory under chip holding platform packages
	// (defaults to "arm/cortexm/platform" when empty).
	platformPrefix string
	// halDir is the platform directory, relative to platformPrefix.
	halDir string
	// pinFile is the HAL pin source, relative to halDir.
	pinFile string
	// pinPattern matches one pin constant; group 1 is its name and group 2,
	// if any, its encoding.
	pinPattern *regexp.Regexp
	// constPeripherals lists the peripheral kinds whose HAL instances are
	// constants rather than pointer variables.
	constPeripherals map[string]bool
	// derive returns the instances a bus's pins can all reach; nil means
	// the spec must name the instance.
	derive func(h *hal, kind string, pins []string) ([]int, error)
}

var (
	samdPinPattern  = regexp.MustCompile(`(?m)^\t(P[A-D]\d+)\s+Pin\s*=\s*(.*)$`)
	stm32PinPattern = regexp.MustCompile(`(?m)^\t(P[A-K]\d+)\s+Pin\s*=`)
	rpPinPattern    = regexp.MustCompile(`(?m)^\t(GPIO\d+)\b`)
)

var families = map[string]*family{
	"atsamd21": {
		halDir: "microchip/atsamd21", pinFile: "hal/pin/pin_atsamd21.go",
		pinPattern: samdPinPattern, derive: deriveSERCOM,
	},
	"atsamx5x": {
		halDir: "microchip/atsamx5x", pinFile: "hal/pin/pin_atsamx5x.go",
		pinPattern: samdPinPattern, derive: deriveSERCOM,
	},
	"rp2040": {
		halDir: "raspberrypi/rp2040", pinFile: "hal/pin/pin_rp2040.go",
		pinPattern: rpPinPattern, derive: deriveRP2,
	},
	"rp2350": {
		platformPrefix: "platform",
		halDir:         "raspberrypi/rp2350", pinFile: "hal/pin/pin_rp2350.go",
		pinPattern: rpPinPattern, derive: deriveRP2,
	},
	"stm32h7x7": {
		halDir: "st/stm32h7x7", pinFile: "hal/pin/pin_stm32h7x7.go",
		pinPattern: stm32PinPattern, constPeripherals: map[string]bool{"uart": true},
	},
}

// hal is a family's pin table, read from the chip sources.
type hal struct {
	name string
	*family
	// pins maps each pin to its encoding (empty where the HAL has none).
	pins map[string]string

	chipRoot string
	// idents caches the top-level names of HAL packages (see identifiers).
	idents map[string]map[string]bool
}

func (f *family) prefix() string {
	if f.platformPrefix != "" {
		return f.platformPrefix
	}
	return "arm/cortexm/platform"
}

func loadHAL(chipRoot, name string) (*hal, error) {
	f := families[name]
	if f == nil {
		return nil, fmt.Errorf("unknown family %q", name)
	}
	h := &hal{name: name, family: f, pins: map[string]string{}, chipRoot: chipRoot, idents: map[string]map[string]bool{}}
	src, err := os.ReadFile(filepath.Join(chipRoot, f.prefix(), f.halDir, f.pinFile))
	if err != nil {
		return nil, err
	}
	for _, m := range f.pinPattern.FindAllStringSubmatch(string(src), -1) {
		enc := ""
		if len(m) > 2 {
			enc = m[2]
		}
		h.pins[m[1]] = enc
	}
	if len(h.pins) == 0 {
		return nil, fmt.Errorf("%s: no pins found in %s", name, f.pinFile)
	}
	return h, nil
}

func (h *hal) importPath(pkg string) string {
	return chipModule + "/" + h.prefix() + "/" + h.halDir + "/hal/" + pkg
}

var (
	sercomPattern    = regexp.MustCompile(`(?:^|[^t])SERCOM(\d)`)
	altSercomPattern = regexp.MustCompile(`AltSERCOM(\d)`)
)

// deriveSERCOM returns the SERCOMs every pin reaches, through its normal or
// alternate peripheral function, as the HAL pin constants encode them.
func deriveSERCOM(h *hal, kind string, pins []string) ([]int, error) {
	var common []int
	for i, p := range pins {
		var s []int
		for _, re := range []*regexp.Regexp{sercomPattern, altSercomPattern} {
			for _, m := range re.FindAllStringSubmatch(h.pins[p], -1) {
				n, _ := strconv.Atoi(m[1])
				if !slices.Contains(s, n) {
					s = append(s, n)
				}
			}
		}
		if i == 0 {
			common = s
			continue
		}
		common = slices.DeleteFunc(common, func(n int) bool { return !slices.Contains(s, n) })
	}
	slices.Sort(common)
	return common, nil
}

// deriveRP2 applies the RP2040/RP2350 function select table: each GPIO
// reaches one UART, SPI and I2C instance, in a fixed pattern. UART0 is on
// GPIO 0-3, 12-19 and 28-29 (and on to 31 on the RP2350, which repeats the
// pattern every 32 pins); UART1 is on GPIO 4-11 and 20-27.
func deriveRP2(h *hal, kind string, pins []string) ([]int, error) {
	g := make([]int, len(pins))
	for i, p := range pins {
		n, err := strconv.Atoi(strings.TrimPrefix(p, "GPIO"))
		if err != nil {
			return nil, fmt.Errorf("%s is not a GPIO", p)
		}
		g[i] = n
	}
	var inst int
	var need string
	switch kind {
	case "uart": // TX, RX
		if g[0]%4 != 0 || g[1]%4 != 1 || g[0]>>2 != g[1]>>2 {
			need = "TX on GPIO 4n and RX on GPIO 4n+1"
		}
		inst = (g[0] + 4) >> 3 & 1
	case "spi": // SCK, SDO, SDI
		if g[0]%4 != 2 || g[1]%4 != 3 || g[2]%4 != 0 ||
			g[0]>>3&1 != g[1]>>3&1 || g[0]>>3&1 != g[2]>>3&1 {
			need = "SCK on GPIO 4n+2, SDO on 4n+3 and SDI on 4n, all of one instance"
		}
		inst = g[0] >> 3 & 1
	case "i2c": // SDA, SCL
		if g[0]%2 != 0 || g[1]%2 != 1 || g[0]>>1&1 != g[1]>>1&1 {
			need = "SDA on an even and SCL on an odd GPIO of one instance"
		}
		inst = g[0] >> 1 & 1
	}
	if need != "" {
		return nil, fmt.Errorf("%s pins %v do not form a bus: need %s", kind, pins, need)
	}
	return []int{inst}, nil
}
