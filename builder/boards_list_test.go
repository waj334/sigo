package builder

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestDiscoverBoards(t *testing.T) {
	root := t.TempDir()
	write := func(rel, text string) {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module pkg.si-go.dev/board\n\ngo 1.25\n")
	write("raspberrypi/pico2/board.yaml", "name: Raspberry Pi Pico 2\nvendor: Raspberry Pi\ncpus: [rp2350, rp2350-riscv]\nled: LED\n")
	write("raspberrypi/pico2/board.go", "//go:build rp2350\n\npackage pico2\n\nimport \"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin\"\n\nconst LED = pin.GPIO25\n")
	write("adafruit/featherm0/board.yaml", "name: Adafruit Feather M0\nvendor: Adafruit\ncpus: [atsamd21g18a]\nprogrammer: bossac\n")
	write("adafruit/featherm0/board.go", "package featherm0\n")
	write("adafruit/featherm0/usb.go", "package featherm0\n\nfunc ConfigureUSBSerial(rxBuf, txBuf []byte) error { return nil }\n")
	// Skipped: no name, no CPUs, and a hidden directory.
	write("acme/noname/board.yaml", "cpus: [rp2040]\n")
	write("acme/nocpu/board.yaml", "name: No CPU\n")
	write(".hidden/x/board.yaml", "name: Hidden\ncpus: [rp2040]\n")

	t.Setenv("SIGO_BOARD_DIR", root)
	env := Env{"GOWORK": "off"}

	got, err := DiscoverBoards("", env, "")
	if err != nil {
		t.Fatal(err)
	}
	want := []BoardSummary{
		{
			Package:       "pkg.si-go.dev/board/adafruit/featherm0",
			Name:          "Adafruit Feather M0",
			Vendor:        "Adafruit",
			CPUs:          []string{"atsamd21g18a"},
			Programmer:    "bossac",
			USBSerialCPUs: []string{"atsamd21g18a"},
			Dir:           filepath.Join(root, "adafruit", "featherm0"),
		},
		{
			Package:    "pkg.si-go.dev/board/raspberrypi/pico2",
			Name:       "Raspberry Pi Pico 2",
			Vendor:     "Raspberry Pi",
			CPUs:       []string{"rp2350", "rp2350-riscv"},
			LED:        "LED",
			PinPackage: "pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin",
			Dir:        filepath.Join(root, "raspberrypi", "pico2"),
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("DiscoverBoards:\n got %+v\nwant %+v", got, want)
	}

	for filter, n := range map[string]int{"PICO": 1, "rp2350-riscv": 1, "adafruit": 1, "nothing": 0} {
		got, err := DiscoverBoards("", env, filter)
		if err != nil || len(got) != n {
			t.Errorf("DiscoverBoards(%q) = %d boards, %v; want %d", filter, len(got), err, n)
		}
	}
}

func TestBoardUSBSerialCPUs(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tags := map[string]map[string]bool{
		"stm32h747xi-cm7": {"stm32h747xi_cm7": true, "stm32h7": true},
		"stm32h747xi-cm4": {"stm32h747xi_cm4": true, "stm32h7": true},
	}
	tagsOf := func(cpu string) map[string]bool { return tags[cpu] }
	cpus := []string{"stm32h747xi-cm7", "stm32h747xi-cm4"}

	write("board.go", "package giga\n\nfunc ConfigureLEDs() {}\n")
	if got := boardUSBSerialCPUs(dir, cpus, tagsOf); got != nil {
		t.Fatalf("no ConfigureUSBSerial: got %v", got)
	}
	// Only the Cortex-M7 drives the USB port.
	write("usb.go", "//go:build stm32h747xi_cm7\n\npackage giga\n\nfunc ConfigureUSBSerial(rxBuf, txBuf []byte) error { return nil }\n")
	write("usb_test.go", "package giga\n\nfunc ConfigureUSBSerial() {}\n")
	if got := boardUSBSerialCPUs(dir, cpus, tagsOf); !reflect.DeepEqual(got, []string{"stm32h747xi-cm7"}) {
		t.Fatalf("got %v, want the CM7", got)
	}
	// A method of that name doesn't count.
	write("usb.go", "package giga\n\ntype T struct{}\n\nfunc (T) ConfigureUSBSerial() {}\n")
	if got := boardUSBSerialCPUs(dir, cpus, tagsOf); got != nil {
		t.Fatalf("method: got %v", got)
	}
}
