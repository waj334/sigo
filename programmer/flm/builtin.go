package flm

import (
	"embed"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// Built-in flash algorithms, for external flash that a target's start-up
// code already assumes (a chip variant names one in its flash metadata).
// Their sources and build scripts are under builtin/src.
//
//go:embed builtin/*.FLM
var builtinFS embed.FS

// builtinFiles maps a built-in loader name to its file under builtin/.
var builtinFiles = map[string]string{
	// W25Q64 on the QUADSPI bank 1 pins of WeAct-style STM32H750VB core
	// boards, at 0x90000000 (the stm32h750vb-qspi target).
	"stm32h750-w25q64": "STM32H750_W25Q64.FLM",
}

// BuiltinNames returns the names of the built-in loaders.
func BuiltinNames() []string {
	names := make([]string, 0, len(builtinFiles))
	for n := range builtinFiles {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// Builtin writes the built-in loader name into dir, where the programming
// tools can read it, and parses it.
func Builtin(name, dir string) (Loader, error) {
	file, ok := builtinFiles[name]
	if !ok {
		return Loader{}, fmt.Errorf("unknown built-in flash loader %q (have %v)", name, BuiltinNames())
	}
	data, err := builtinFS.ReadFile("builtin/" + file)
	if err != nil {
		return Loader{}, err
	}
	path := filepath.Join(dir, file)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return Loader{}, fmt.Errorf("writing built-in flash loader %s: %w", name, err)
	}
	ldr, err := ParseFile(path)
	if err != nil {
		return Loader{}, err
	}
	ldr.Slug = sanitizeSlug(name)
	return ldr, nil
}
