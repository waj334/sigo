package builder

import (
	"debug/elf"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

// flashLoaderScript is the linker script for every CMSIS flash loader.
//
//go:embed flm.ld
var flashLoaderScript []byte

// flashLoaderRequired are the symbols every CMSIS flash loader defines. Hosts
// also call EraseChip, BlankCheck and Verify when a loader has them.
var flashLoaderRequired = []string{"FlashDevice", "Init", "UnInit", "EraseSector", "ProgramPage"}

// IsFlashLoaderOutput reports whether output names a CMSIS flash loader, which
// selects freestanding mode. The extension is matched in any case.
func IsFlashLoaderOutput(output string) bool {
	return strings.EqualFold(filepath.Ext(output), ".flm")
}

// linkFlashLoader links objectOut into a CMSIS flash loader at
// buildOptions.Output. Only memcpy, memmove and memset from the C library and
// the compiler-rt builtins are linked; the freestanding check already
// rejected anything else from outside the package.
func linkFlashLoader(
	options linkOptions,
	buildOptions BuildOptions,
	toolchain Toolchain,
	sysroot string,
	sysrootLibDir string,
	objectOut string,
) error {
	if err := warnAbsoluteDataRelocations(objectOut, buildOptions.stderr()); err != nil {
		return errors.Join(ErrCompilerFailed, err)
	}

	scriptPath := filepath.Join(buildOptions.BuildDir, "flm.ld")
	if err := os.WriteFile(scriptPath, flashLoaderScript, 0644); err != nil {
		return err
	}

	elfOut := filepath.Join(buildOptions.BuildDir, "loader.elf")
	args := []string{
		"--sysroot=" + sysroot,
		// No page alignment: the host copies the image as it is.
		"-n",
		"--gc-sections",
		"-nostdlib",
		// Hosts call the entry points directly; Init is first, as in CMSIS.
		"--entry=Init",
		"-o", elfOut,
		"-L" + sysrootLibDir,
		"-T" + scriptPath,
	}

	// The package's exports are the roots that --gc-sections keeps.
	roots := options.prog.Symbols.ExportedSymbols(options.prog.RootPackage.PkgPath)
	if err := missingFlashLoaderEntries(func(name string) bool {
		return slices.Contains(roots, name)
	}); err != nil {
		return err
	}
	for _, root := range roots {
		args = append(args, "--undefined="+root)
	}

	if buildOptions.GenerateDebugInfo {
		args = append(args, "-g")
	}

	args = append(args, objectOut)
	if options.preambleObj != "" {
		args = append(args, options.preambleObj)
	}

	// Assemble ISA-specific __sigo_memiszero / __sigo_memequal helpers so
	// freestanding flash loaders resolve them without importing runtime;
	// --gc-sections drops them when unused.
	sigoRoot := buildOptions.Environment.Value("SIGOROOT")
	memAsm := filepath.Join(sigoRoot, "src", "runtime", "mem_"+goarch(options.arch)+".S")
	if _, statErr := os.Stat(memAsm); statErr == nil {
		memObj := filepath.Join(buildOptions.BuildDir, "sigo_mem.o")
		asmArgs := clangTargetFlags(
			options.triplet,
			options.cpu,
			options.fpu,
			buildOptions.Float,
			options.cflags,
		)
		asmArgs = append(asmArgs, "-x", "assembler-with-cpp", "-c", memAsm, "-o", memObj)
		if buildOptions.GenerateDebugInfo {
			asmArgs = append(asmArgs, "-g")
		}
		asmCmd := exec.Command(toolchain.CC, asmArgs...)
		asmCmd.Stderr = buildOptions.stderr()
		if err := asmCmd.Run(); err != nil {
			return errors.Join(ErrCompilerFailed, err)
		}
		args = append(args, memObj)
	}

	args = append(args, "-lc", "-lclang_rt.builtins")

	lldCmd := exec.Command(toolchain.LD, append(linkerFlavorArgs(toolchain.LD), args...)...)
	lldCmd.Stderr = buildOptions.stderr()
	if err := lldCmd.Run(); err != nil {
		if !buildOptions.Quiet {
			fmt.Println()
			fmt.Println("Command failed: ", lldCmd.String())
		}
		return errors.Join(ErrCompilerFailed, err)
	}

	if err := checkFlashLoaderEntries(elfOut); err != nil {
		return err
	}

	// A PrgData holding only zero-initialized data links as NOBITS. Some
	// hosts read only a section's file contents, so write it out as zeros.
	// It already sits inside its segment's file image, so nothing moves.
	objCopyCmd := exec.Command(toolchain.ObjCopy, "--set-section-flags", "PrgData=alloc,load,contents,data", elfOut)
	objCopyCmd.Stderr = buildOptions.stderr()
	if err := objCopyCmd.Run(); err != nil {
		return errors.Join(ErrCompilerFailed, fmt.Errorf("making PrgData PROGBITS: %w", err))
	}

	elfBytes, err := os.ReadFile(elfOut)
	if err != nil {
		return err
	}
	return os.WriteFile(buildOptions.Output, elfBytes, 0644)
}

// checkFlashLoaderEntries reports the required CMSIS symbols that the linked
// loader at path does not define.
func checkFlashLoaderEntries(path string) error {
	f, err := elf.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	syms, err := f.Symbols()
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return err
	}
	defined := map[string]bool{}
	for _, sym := range syms {
		if sym.Section != elf.SHN_UNDEF && elf.ST_BIND(sym.Info) == elf.STB_GLOBAL {
			defined[sym.Name] = true
		}
	}

	return missingFlashLoaderEntries(func(name string) bool { return defined[name] })
}

// missingFlashLoaderEntries reports the required CMSIS symbols for which
// defined returns false.
func missingFlashLoaderEntries(defined func(string) bool) error {
	var missing []string
	for _, name := range flashLoaderRequired {
		if !defined(name) {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("flash loader is missing required entry points: %s; export each with //sigo:export",
			strings.Join(missing, ", "))
	}
	return nil
}

// warnAbsoluteDataRelocations warns about each writable global in the object
// at path that holds an absolute address. The address is fixed at link time
// and is wrong wherever the host loads the loader. Fixed hardware addresses
// need no relocation and are not reported.
func warnAbsoluteDataRelocations(path string, w io.Writer) error {
	f, err := elf.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if f.Machine != elf.EM_ARM {
		return nil
	}

	syms, err := f.Symbols()
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return err
	}

	var warnings []string
	for _, rel := range f.Sections {
		if rel.Type != elf.SHT_REL || int(rel.Info) >= len(f.Sections) {
			continue
		}
		target := f.Sections[rel.Info]
		if target.Flags&elf.SHF_ALLOC == 0 || target.Flags&elf.SHF_EXECINSTR != 0 {
			continue
		}
		if target.Flags&elf.SHF_WRITE == 0 && !strings.HasPrefix(target.Name, ".data") {
			continue
		}

		data, err := rel.Data()
		if err != nil {
			return err
		}
		for off := 0; off+8 <= len(data); off += 8 {
			info := binary.LittleEndian.Uint32(data[off+4:])
			if elf.R_ARM(info&0xff) != elf.R_ARM_ABS32 {
				continue
			}
			referenced := "an address"
			if idx := int(info >> 8); idx > 0 && idx <= len(syms) {
				sym := syms[idx-1]
				name := sym.Name
				// -fdata-sections puts each global in its own section, so a
				// section symbol names the global too.
				if elf.ST_TYPE(sym.Info) == elf.STT_SECTION && int(sym.Section) < len(f.Sections) {
					name = globalOfSection(f.Sections[sym.Section].Name)
				}
				if name != "" {
					referenced = "the address of " + name
				}
			}
			warnings = append(warnings, fmt.Sprintf(
				"warning: %s holds %s, which is fixed at link time and wrong wherever the host loads the loader; set it in Init instead",
				globalOfSection(target.Name), referenced))
		}
	}

	slices.Sort(warnings)
	for _, warning := range slices.Compact(warnings) {
		fmt.Fprintln(w, warning)
	}
	return nil
}

// globalOfSection returns the global a -fdata-sections section holds.
func globalOfSection(name string) string {
	for _, prefix := range []string{".data.rel.ro.", ".data.rel.", ".data.", ".bss.", ".rodata."} {
		if rest, ok := strings.CutPrefix(name, prefix); ok {
			return rest
		}
	}
	return name
}
