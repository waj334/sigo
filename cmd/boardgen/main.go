// Command boardgen generates the board packages of the board module
// (pkg.si-go.dev/board/<manufacturer>/<model>) from their TableGen
// definitions.
//
// Each board directory holds a board.td defining one Board (classes in
// base.td at the root of the board module) and the board.go generated from
// it. Every pin is checked against the chip HAL's pin list, read from the
// chip module's sources, and each bus's peripheral instance is derived from
// its pins where the HAL encodes that.
//
// Usage:
//
//	boardgen [-boards dir] [-chip dir] [-check]
//	    Regenerate every board.go under the board module. With -check,
//	    only report the packages that are out of date.
//
//	boardgen import [-boards dir] -family f -chip-name part -title t \
//	    [-tags expr] <manufacturer>/<model> <pins.c file or https URL>
//	    Draft a board.td from a CircuitPython pins.c. Review the names,
//	    add sources and doc, then run boardgen.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "import" {
		os.Exit(runImport(os.Args[2:]))
	}
	os.Exit(runGenerate(os.Args[1:]))
}

func runGenerate(args []string) int {
	fl := flag.NewFlagSet("boardgen", flag.ExitOnError)
	boards := fl.String("boards", ".", "root of the board module")
	chip := fl.String("chip", "../chip", "root of the chip module")
	check := fl.Bool("check", false, "report out-of-date packages instead of writing them")
	fl.Parse(args)

	var specs []string
	err := filepath.WalkDir(*boards, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && d.Name() == "board.td" {
			specs = append(specs, path)
		}
		return err
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "boardgen:", err)
		return 1
	}
	slices.Sort(specs)

	status := 0
	hals := map[string]*hal{}
	for _, path := range specs {
		if err := generateOne(path, *boards, *chip, hals, *check); err != nil {
			fmt.Fprintf(os.Stderr, "boardgen: %v\n", err)
			status = 1
		}
	}
	return status
}

func generateOne(path, boards, chip string, hals map[string]*hal, check bool) error {
	s, err := loadSpec(path, boards)
	if err != nil {
		return err
	}
	h := hals[s.Family]
	if h == nil {
		if h, err = loadHAL(chip, s.Family); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		hals[s.Family] = h
	}
	b, err := newBoard(s, h)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	src, err := b.generate()
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	out := filepath.Join(filepath.Dir(path), "board.go")
	old, _ := os.ReadFile(out)
	if bytes.Equal(old, src) {
		return nil
	}
	if check {
		return fmt.Errorf("%s is out of date", out)
	}
	fmt.Println("boardgen: wrote", out)
	return os.WriteFile(out, src, 0o644)
}

func runImport(args []string) int {
	fl := flag.NewFlagSet("boardgen import", flag.ExitOnError)
	boards := fl.String("boards", ".", "root of the board module")
	familyName := fl.String("family", "", "chip family: atsamd21, atsamx5x, rp2040, rp2350 or stm32h7x7")
	part := fl.String("chip-name", "", "MCU part number, e.g. ATSAMD21G18A or RP2350")
	title := fl.String("title", "", "board product name")
	tags := fl.String("tags", "", "build constraint expression (default: the lower-cased part number)")
	fl.Parse(args)
	if fl.NArg() != 2 || *familyName == "" || *part == "" || *title == "" {
		fmt.Fprintln(os.Stderr, "usage: boardgen import [-boards dir] -family f -chip-name part -title t "+
			"[-tags expr] <manufacturer>/<model> <pins.c file or URL>")
		return 2
	}
	if families[*familyName] == nil {
		fmt.Fprintf(os.Stderr, "boardgen: unknown family %q\n", *familyName)
		return 2
	}
	dir := filepath.Join(*boards, fl.Arg(0))
	out := filepath.Join(dir, "board.td")
	if _, err := os.Stat(out); err == nil {
		fmt.Fprintf(os.Stderr, "boardgen: %s exists\n", out)
		return 1
	}
	s := &Spec{Package: filepath.Base(dir), Title: *title, Chip: *part, Family: *familyName, Tags: *tags}
	if err := importCircuitPython(fl.Arg(1), s); err != nil {
		fmt.Fprintln(os.Stderr, "boardgen:", err)
		return 1
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, "boardgen:", err)
		return 1
	}
	if err := writeSpec(out, s); err != nil {
		fmt.Fprintln(os.Stderr, "boardgen:", err)
		return 1
	}
	fmt.Println("boardgen: wrote", out)
	return 0
}
