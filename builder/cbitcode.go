package builder

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// writeCGoExportHeaders generates `_cgo_export.h` header files for every
// package containing `//export FuncName` Go functions and returns a map of
// package directory -> generated include directory (plus the ordered list of
// all generated include directories for C preamble compilation).
func writeCGoExportHeaders(buildDir string, program *ssa.Program, wordSize int64) (map[string]string, []string, error) {
	if program == nil || len(program.CGoExports) == 0 {
		return nil, nil, nil
	}
	pkgDirs := make([]string, 0, len(program.CGoExports))
	for d := range program.CGoExports {
		pkgDirs = append(pkgDirs, d)
	}
	sort.Strings(pkgDirs)

	byPkg := make(map[string]string, len(pkgDirs))
	var allDirs []string
	for _, pkgDir := range pkgDirs {
		exports := program.CGoExports[pkgDir]
		if len(exports) == 0 {
			continue
		}
		genDir := filepath.Join(buildDir, "cgo_export", sanitizeFileComponent(pkgDir))
		if err := os.MkdirAll(genDir, 0o755); err != nil {
			return nil, nil, err
		}
		hdr := generateCGoExportHeader(exports, wordSize)
		if err := os.WriteFile(filepath.Join(genDir, "_cgo_export.h"), []byte(hdr), 0o644); err != nil {
			return nil, nil, err
		}
		byPkg[pkgDir] = genDir
		allDirs = append(allDirs, genDir)
	}
	return byPkg, allDirs, nil
}

func generateCGoExportHeader(exports []ssa.CGoExportDecl, wordSize int64) string {
	var b strings.Builder
	b.WriteString("#pragma once\n")
	b.WriteString("#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n\n")
	b.WriteString("typedef int8_t GoInt8;\ntypedef uint8_t GoUint8;\n")
	b.WriteString("typedef int16_t GoInt16;\ntypedef uint16_t GoUint16;\n")
	b.WriteString("typedef int32_t GoInt32;\ntypedef uint32_t GoUint32;\n")
	b.WriteString("typedef int64_t GoInt64;\ntypedef uint64_t GoUint64;\n")
	if wordSize == 8 {
		b.WriteString("typedef int64_t GoInt;\ntypedef uint64_t GoUint;\n")
	} else {
		b.WriteString("typedef int32_t GoInt;\ntypedef uint32_t GoUint;\n")
	}
	b.WriteString("typedef uintptr_t GoUintptr;\n")
	b.WriteString("typedef float GoFloat32;\ntypedef double GoFloat64;\n")
	b.WriteString("typedef struct { const char *p; ptrdiff_t n; } GoString;\n")
	b.WriteString("typedef struct { void *data; GoInt len; GoInt cap; } GoSlice;\n\n")
	b.WriteString("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n")

	for _, exp := range exports {
		if exp.Signature == nil {
			fmt.Fprintf(&b, "extern void %s(void);\n", exp.ExportName)
			continue
		}
		res := exp.Signature.Results()
		retType := "void"
		if res != nil && res.Len() == 1 {
			retType = goTypeToCExportType(res.At(0).Type())
		} else if res != nil && res.Len() > 1 {
			retStruct := fmt.Sprintf("struct %s_return", exp.ExportName)
			fmt.Fprintf(&b, "%s {\n", retStruct)
			for i := 0; i < res.Len(); i++ {
				fmt.Fprintf(&b, "    %s r%d;\n", goTypeToCExportType(res.At(i).Type()), i)
			}
			b.WriteString("};\n")
			retType = retStruct
		}

		params := exp.Signature.Params()
		var pdecls []string
		if params != nil {
			for i := 0; i < params.Len(); i++ {
				p := params.At(i)
				pname := p.Name()
				if pname == "" || pname == "_" {
					pname = fmt.Sprintf("p%d", i)
				}
				pdecls = append(pdecls, goTypeToCExportType(p.Type())+" "+pname)
			}
		}
		plist := "void"
		if len(pdecls) > 0 {
			plist = strings.Join(pdecls, ", ")
		}
		fmt.Fprintf(&b, "extern %s %s(%s);\n", retType, exp.ExportName, plist)
	}

	b.WriteString("\n#ifdef __cplusplus\n}\n#endif\n")
	return b.String()
}

func goTypeToCExportType(t types.Type) string {
	if t == nil {
		return "void"
	}
	u := types.Unalias(t).Underlying()
	switch x := u.(type) {
	case *types.Basic:
		switch x.Kind() {
		case types.Bool:
			return "bool"
		case types.Int8:
			return "GoInt8"
		case types.Uint8:
			return "GoUint8"
		case types.Int16:
			return "GoInt16"
		case types.Uint16:
			return "GoUint16"
		case types.Int32:
			return "GoInt32"
		case types.Uint32:
			return "GoUint32"
		case types.Int64:
			return "GoInt64"
		case types.Uint64:
			return "GoUint64"
		case types.Int:
			return "GoInt"
		case types.Uint:
			return "GoUint"
		case types.Uintptr:
			return "GoUintptr"
		case types.Float32:
			return "GoFloat32"
		case types.Float64:
			return "GoFloat64"
		case types.UnsafePointer:
			return "void *"
		case types.String:
			return "GoString"
		}
	case *types.Pointer:
		return goTypeToCExportType(x.Elem()) + " *"
	case *types.Slice:
		return "GoSlice"
	}
	return "void *"
}

// mergeCBitcodeModules compiles any referenced `static inline` C header
// helpers (from native `import "c/..."` packages) and co-located `.c` source
// files to LLVM bitcode (.bc) and links them into llvmModule via
// llvm::Linker::linkModules BEFORE SiGo's LLVM optimization pipeline runs.
func mergeCBitcodeModules(
	options BuildOptions,
	program *ssa.Program,
	llvmModule mlir.LLVMModuleRef,
	ccPath string,
	targetFlags []string,
	includePaths []string,
	cgoExportDirs map[string]string,
) error {
	if program == nil {
		return nil
	}

	// Collect all include paths and flags from the program and C modules.
	allIncludes := append([]string(nil), includePaths...)
	var allCFlags []string
	for _, m := range options.CModules {
		allIncludes = append(allIncludes, m.IncludeDirs...)
		for _, def := range m.Defines {
			allCFlags = append(allCFlags, "-D"+def)
		}
		allCFlags = append(allCFlags, m.CFlags...)
	}

	// Collect per-package `//sigo:cflag` flags so co-located `.c` files and
	// `static inline` header helpers compile with their package's include paths
	// and defines without leaking across unrelated packages.
	pkgCFlagsByDir := make(map[string][]string)
	cImportFlags := make(map[string][]string)
	cImportDirs := make(map[string][]string)
	for _, pkg := range program.Packages {
		if pkg == nil {
			continue
		}
		if pkg.Dir != "" && len(pkg.CFlags) > 0 {
			pkgCFlagsByDir[pkg.Dir] = append(pkgCFlagsByDir[pkg.Dir], pkg.CFlags...)
		}
		for cpath := range pkg.CImports {
			if pkg.Dir != "" {
				cImportDirs[cpath] = append(cImportDirs[cpath], pkg.Dir)
			}
			if len(pkg.CFlags) > 0 {
				cImportFlags[cpath] = append(cImportFlags[cpath], pkg.CFlags...)
			}
		}
	}

	// 1. Emit & merge bitcode for referenced `static inline` C header functions.
	// Collect from both SSA-recorded calls and TypesInfo.Uses so per-package
	// `.goir.bc` cache hits still merge every referenced inline C helper.
	inlineByPkg := make(map[string]map[string]bool)
	for cp, names := range program.CInlineFuncs {
		for n := range names {
			if inlineByPkg[cp] == nil {
				inlineByPkg[cp] = make(map[string]bool)
			}
			inlineByPkg[cp][n] = true
		}
	}
	for _, pkg := range program.Packages {
		if pkg == nil || pkg.TypesInfo == nil {
			continue
		}
		for _, obj := range pkg.TypesInfo.Uses {
			fnObj, ok := obj.(*types.Func)
			if !ok || fnObj == nil || fnObj.Pkg() == nil || !types.IsCObject(fnObj) {
				continue
			}
			if meta := types.GetCObjectMeta(fnObj); meta != nil && meta.IsInline {
				cp := fnObj.Pkg().Path()
				if inlineByPkg[cp] == nil {
					inlineByPkg[cp] = make(map[string]bool)
				}
				inlineByPkg[cp][fnObj.Name()] = true
			}
		}
	}
	if len(program.CImportedPkgs) > 0 {
		cPaths := make([]string, 0, len(program.CImportedPkgs))
		for cp := range program.CImportedPkgs {
			cPaths = append(cPaths, cp)
		}
		sort.Strings(cPaths)

		for _, cpath := range cPaths {
			cip := program.CImportedPkgs[cpath]
			if cip == nil {
				continue
			}
			inlineNames := inlineByPkg[cpath]
			var unitSrc string
			var labelPrefix string
			if cip.IsCGoPreamble {
				hasNonStaticDef := false
				for i := range cip.Funcs {
					fn := &cip.Funcs[i]
					if fn.FromPreamble && !fn.IsStatic && fn.HasBody {
						hasNonStaticDef = true
						break
					}
				}
				if !hasNonStaticDef {
					for i := range cip.Vars {
						vd := &cip.Vars[i]
						if vd.FromPreamble && !vd.IsStatic && vd.HasDefinition {
							hasNonStaticDef = true
							break
						}
					}
				}
				if !hasNonStaticDef && len(inlineNames) == 0 {
					continue
				}
				unitSrc = generateCPreambleBitcodeUnit(cip, inlineNames)
				labelPrefix = "cpreamble_"
			} else {
				if cip.IncludeExpr == "" || len(inlineNames) == 0 {
					continue
				}
				unitSrc = generateCInlineBitcodeUnit(cip, inlineNames)
				labelPrefix = "cinline_"
			}
			if unitSrc == "" {
				continue
			}
			inc := append([]string(nil), cImportDirs[cpath]...)
			for _, d := range cImportDirs[cpath] {
				if genDir := cgoExportDirs[d]; genDir != "" {
					inc = append(inc, genDir)
				}
			}
			inc = append(inc, allIncludes...)
			cf := append([]string(nil), cImportFlags[cpath]...)
			cf = append(cf, allCFlags...)
			bcPath, err := compileCachedCBitcode(
				options,
				ccPath,
				targetFlags,
				inc,
				cf,
				labelPrefix+sanitizeFileComponent(cpath),
				unitSrc,
			)
			if err != nil {
				return fmt.Errorf("compiling C bitcode for %s: %w", cpath, err)
			}
			if err := goir.LinkBitcodeFile(llvmModule, bcPath, true); err != nil {
				return fmt.Errorf("linking C bitcode for %s: %w", cpath, err)
			}
		}
	}

	// 2. Compile & merge any co-located `.c` source files in Go packages.
	cFiles := append([]string(nil), program.Files[".c"]...)
	sort.Strings(cFiles)
	for _, cFile := range cFiles {
		srcBytes, err := os.ReadFile(cFile)
		if err != nil {
			return fmt.Errorf("reading C source %s: %w", cFile, err)
		}
		cDir := filepath.Dir(cFile)
		inc := []string{cDir}
		if genDir := cgoExportDirs[cDir]; genDir != "" {
			inc = append(inc, genDir)
		}
		inc = append(inc, allIncludes...)
		cf := append([]string(nil), pkgCFlagsByDir[cDir]...)
		cf = append(cf, allCFlags...)
		bcPath, err := compileCachedCBitcode(
			options,
			ccPath,
			targetFlags,
			inc,
			cf,
			"csrc_"+sanitizeFileComponent(cFile),
			string(srcBytes),
		)
		if err != nil {
			return fmt.Errorf("compiling C source %s to bitcode: %w", cFile, err)
		}
		if err := goir.LinkBitcodeFile(llvmModule, bcPath, false); err != nil {
			return fmt.Errorf("linking C source bitcode %s: %w", cFile, err)
		}
	}

	// 3. Compile & merge C-ABI shims for multi-return / aggregate `//export`
	// Go functions so Clang generates the exact target C struct-return / arg ABI.
	if len(program.CGoExports) > 0 {
		exportDirs := make([]string, 0, len(program.CGoExports))
		for d := range program.CGoExports {
			exportDirs = append(exportDirs, d)
		}
		sort.Strings(exportDirs)
		for _, pkgDir := range exportDirs {
			shimSrc := generateCGoExportABIShimUnit(program.CGoExports[pkgDir])
			if shimSrc == "" {
				continue
			}
			var inc []string
			if genDir := cgoExportDirs[pkgDir]; genDir != "" {
				inc = append(inc, genDir)
			}
			if pkgDir != "" {
				inc = append(inc, pkgDir)
			}
			inc = append(inc, allIncludes...)
			cf := append([]string(nil), pkgCFlagsByDir[pkgDir]...)
			cf = append(cf, allCFlags...)
			bcPath, err := compileCachedCBitcode(
				options,
				ccPath,
				targetFlags,
				inc,
				cf,
				"cexport_"+sanitizeFileComponent(pkgDir),
				shimSrc,
			)
			if err != nil {
				return fmt.Errorf("compiling //export ABI shim for %s: %w", pkgDir, err)
			}
			if err := goir.LinkBitcodeFile(llvmModule, bcPath, true); err != nil {
				return fmt.Errorf("linking //export ABI shim for %s: %w", pkgDir, err)
			}
		}
	}

	return nil
}

// generateCGoExportABIShimUnit builds a C translation unit that defines the
// public C entrypoints matching `_cgo_export.h` for `//export` functions that
// require a C-ABI shim (multi-return `struct <Name>_return` or aggregate
// parameters/results) and forwards them to `__sigo_cgo_export_<Name>`.
func generateCGoExportABIShimUnit(exports []ssa.CGoExportDecl) string {
	var shims []ssa.CGoExportDecl
	seen := make(map[string]bool)
	for _, exp := range exports {
		if exp.ShimSymbol == "" || exp.Signature == nil || seen[exp.ExportName] {
			continue
		}
		seen[exp.ExportName] = true
		shims = append(shims, exp)
	}
	if len(shims) == 0 {
		return ""
	}
	sort.Slice(shims, func(i, j int) bool {
		return shims[i].ExportName < shims[j].ExportName
	})

	var b strings.Builder
	b.WriteString("#include \"_cgo_export.h\"\n\n")
	for _, exp := range shims {
		sig := exp.Signature
		params := sig.Params()
		results := sig.Results()
		numParams := 0
		if params != nil {
			numParams = params.Len()
		}
		numResults := 0
		if results != nil {
			numResults = results.Len()
		}

		var cParams []string
		var shimParams []string
		var callArgs []string
		for i := 0; i < numParams; i++ {
			pT := params.At(i).Type()
			ct := goTypeToCExportType(pT)
			pname := fmt.Sprintf("__p%d", i)
			cParams = append(cParams, ct+" "+pname)
			if ssa.IsCExportAggregateType(pT) {
				shimParams = append(shimParams, "const "+ct+" *"+pname)
				callArgs = append(callArgs, "&"+pname)
			} else {
				shimParams = append(shimParams, ct+" "+pname)
				callArgs = append(callArgs, pname)
			}
		}
		for j := 0; j < numResults; j++ {
			rt := goTypeToCExportType(results.At(j).Type())
			shimParams = append(shimParams, rt+fmt.Sprintf(" *__r%d", j))
		}

		cParamList := "void"
		if len(cParams) > 0 {
			cParamList = strings.Join(cParams, ", ")
		}
		shimParamList := "void"
		if len(shimParams) > 0 {
			shimParamList = strings.Join(shimParams, ", ")
		}

		retType := "void"
		if numResults == 1 {
			retType = goTypeToCExportType(results.At(0).Type())
		} else if numResults > 1 {
			retType = fmt.Sprintf("struct %s_return", exp.ExportName)
		}

		fmt.Fprintf(&b, "extern void %s(%s);\n", exp.ShimSymbol, shimParamList)
		fmt.Fprintf(&b, "%s %s(%s) {\n", retType, exp.ExportName, cParamList)
		switch {
		case numResults == 0:
			fmt.Fprintf(&b, "    %s(%s);\n", exp.ShimSymbol, strings.Join(callArgs, ", "))
		case numResults == 1:
			fmt.Fprintf(&b, "    %s __r0;\n", retType)
			args := append(append([]string(nil), callArgs...), "&__r0")
			fmt.Fprintf(&b, "    %s(%s);\n", exp.ShimSymbol, strings.Join(args, ", "))
			b.WriteString("    return __r0;\n")
		default:
			fmt.Fprintf(&b, "    %s __r;\n", retType)
			args := append([]string(nil), callArgs...)
			for j := 0; j < numResults; j++ {
				args = append(args, fmt.Sprintf("&__r.r%d", j))
			}
			fmt.Fprintf(&b, "    %s(%s);\n", exp.ShimSymbol, strings.Join(args, ", "))
			b.WriteString("    return __r;\n")
		}
		b.WriteString("}\n\n")
	}
	return b.String()
}

// generateCPreambleBitcodeUnit builds a per-package C translation unit from
// cip.PreambleSource plus thin `__attribute__((always_inline))` wrappers for
// any referenced `static` or `static inline` functions.
func generateCPreambleBitcodeUnit(cip *cimport.ImportedPackage, wanted map[string]bool) string {
	var b strings.Builder
	b.WriteString(cip.PreambleSource)
	if !strings.HasSuffix(cip.PreambleSource, "\n") {
		b.WriteByte('\n')
	}
	b.WriteByte('\n')
	appendCInlineWrappers(&b, cip, wanted)
	return b.String()
}

// generateCInlineBitcodeUnit builds a small C translation unit containing
// thin external definitions (`__sigo_cinline_<name>`) wrapping each referenced
// `static inline` function from cip. When compiled with `clang -O1 -emit-llvm -c`
// and merged with `internalizeInline=true`, LLVM inlines the C body straight
// into Go callers and eliminates the helper symbol completely.
func generateCInlineBitcodeUnit(cip *cimport.ImportedPackage, wanted map[string]bool) string {
	var b strings.Builder
	fmt.Fprintf(&b, "#include %s\n\n", cip.IncludeExpr)
	if appendCInlineWrappers(&b, cip, wanted) == 0 {
		return ""
	}
	return b.String()
}

func appendCInlineWrappers(b *strings.Builder, cip *cimport.ImportedPackage, wanted map[string]bool) int {
	if len(wanted) == 0 {
		return 0
	}
	byName := make(map[string]*cimport.CFuncDecl, len(cip.Funcs))
	for i := range cip.Funcs {
		byName[cip.Funcs[i].Name] = &cip.Funcs[i]
	}

	names := make([]string, 0, len(wanted))
	for name := range wanted {
		names = append(names, name)
	}
	sort.Strings(names)

	emitted := 0
	for _, name := range names {
		fn := byName[name]
		if fn == nil || fn.Variadic {
			continue
		}
		retType := fn.CRetType
		if strings.TrimSpace(retType) == "" {
			retType = "void"
		}
		wrapperSym := "__sigo_cinline_" + name
		if fn.LinkName != "" && strings.HasPrefix(fn.LinkName, "__sigo_cinline_") {
			wrapperSym = fn.LinkName
		}
		var paramDecls []string
		var argNames []string
		for i, p := range fn.Params {
			pname := fmt.Sprintf("p%d", i)
			pqual := strings.TrimSpace(p.Type.CQualType)
			if pqual == "" {
				pqual = "void *"
			}
			paramDecls = append(paramDecls, formatCParamDecl(pqual, pname))
			argNames = append(argNames, pname)
		}
		paramList := "void"
		if len(paramDecls) > 0 {
			paramList = strings.Join(paramDecls, ", ")
		}
		fmt.Fprintf(b, "__attribute__((always_inline)) %s %s(%s) {\n", retType, wrapperSym, paramList)
		if retType == "void" {
			fmt.Fprintf(b, "    %s(%s);\n", name, strings.Join(argNames, ", "))
		} else {
			fmt.Fprintf(b, "    return %s(%s);\n", name, strings.Join(argNames, ", "))
		}
		b.WriteString("}\n")
		emitted++
	}
	return emitted
}

func formatCParamDecl(qualType, paramName string) string {
	// Function pointer types look like `int (*)(void *, int)` -> `int (*p0)(void *, int)`.
	if idx := strings.Index(qualType, "(*)"); idx >= 0 {
		return qualType[:idx+2] + paramName + qualType[idx+2:]
	}
	return qualType + " " + paramName
}

func compileCachedCBitcode(
	options BuildOptions,
	ccPath string,
	targetFlags []string,
	includes []string,
	cflags []string,
	label string,
	cSource string,
) (string, error) {
	if ccPath == "" {
		ccPath = "clang"
	}

	args := make([]string, 0, len(targetFlags)+len(includes)+len(cflags)+12)
	args = append(args, targetFlags...)
	args = append(args, "-O1", "-emit-llvm", "-c", "-fno-builtin", "-ffunction-sections", "-fdata-sections")
	if options.GenerateDebugInfo {
		args = append(args, "-g")
	}
	seenInc := make(map[string]bool, len(includes))
	for _, inc := range includes {
		if inc == "" || seenInc[inc] {
			continue
		}
		seenInc[inc] = true
		args = append(args, "-I"+inc)
	}
	for _, cf := range cflags {
		if cf != "" {
			args = append(args, cf)
		}
	}

	var bcPath string
	if !cacheDisabled(options) {
		h := sha256.New()
		fmt.Fprintf(h, "cimport-bc-v1\ncc=%s\n", ccPath)
		for _, a := range args {
			fmt.Fprintf(h, "a=%s\n", a)
		}
		fmt.Fprintf(h, "src=\n%s\n", cSource)
		key := hex.EncodeToString(h.Sum(nil))
		cacheDir := filepath.Join(sigoCacheRoot(options.Environment), "cimport-bc-v1")
		if err := os.MkdirAll(cacheDir, 0o755); err == nil {
			bcPath = filepath.Join(cacheDir, key+".bc")
			metaPath := filepath.Join(cacheDir, key+".deps.json")
			if _, err := os.Stat(bcPath); err == nil {
				if depData, err := os.ReadFile(metaPath); err == nil && cBitcodeDepsFresh(depData) {
					return bcPath, nil
				}
			}
			cPath := filepath.Join(options.BuildDir, label+".c")
			depPath := filepath.Join(options.BuildDir, label+".d")
			if err := os.WriteFile(cPath, []byte(cSource), 0o644); err != nil {
				return "", err
			}
			tmpBC := bcPath + ".tmp"
			cmdArgs := append(slices.Clone(args), "-MD", "-MF", depPath, "-o", tmpBC, cPath)
			cmd := exec.Command(ccPath, cmdArgs...)
			if out, err := cmd.CombinedOutput(); err != nil {
				return "", fmt.Errorf("clang -emit-llvm failed: %w\n%s", err, strings.TrimSpace(string(out)))
			}
			if err := os.Rename(tmpBC, bcPath); err != nil {
				return "", err
			}
			writeCBitcodeDepStamps(depPath, metaPath)
			return bcPath, nil
		}
	}

	cPath := filepath.Join(options.BuildDir, label+".c")
	bcPath = filepath.Join(options.BuildDir, label+".bc")
	if err := os.WriteFile(cPath, []byte(cSource), 0o644); err != nil {
		return "", err
	}
	cmdArgs := append(slices.Clone(args), "-o", bcPath, cPath)
	cmd := exec.Command(ccPath, cmdArgs...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("clang -emit-llvm failed: %w\n%s", err, strings.TrimSpace(string(out)))
	}
	return bcPath, nil
}

func cBitcodeDepsFresh(metaBytes []byte) bool {
	lines := strings.Split(strings.TrimSpace(string(metaBytes)), "\n")
	for _, line := range lines {
		if line == "" {
			continue
		}
		var path string
		var size, mod int64
		if _, err := fmt.Sscanf(line, "%d %d %s", &size, &mod, &path); err != nil {
			return false
		}
		fi, err := os.Stat(path)
		if err != nil || fi.Size() != size || fi.ModTime().UnixNano() != mod {
			return false
		}
	}
	return true
}

func writeCBitcodeDepStamps(depPath, metaPath string) {
	raw, err := os.ReadFile(depPath)
	if err != nil {
		return
	}
	joined := strings.ReplaceAll(string(raw), "\\\r\n", " ")
	joined = strings.ReplaceAll(joined, "\\\n", " ")
	colon := strings.IndexByte(joined, ':')
	if colon < 0 {
		return
	}
	var b strings.Builder
	seen := make(map[string]bool)
	for _, tok := range strings.Fields(joined[colon+1:]) {
		if tok == "" || seen[tok] {
			continue
		}
		seen[tok] = true
		fi, err := os.Stat(tok)
		if err != nil {
			continue
		}
		fmt.Fprintf(&b, "%d %d %s\n", fi.Size(), fi.ModTime().UnixNano(), tok)
	}
	_ = os.WriteFile(metaPath, []byte(b.String()), 0o644)
}

func sanitizeFileComponent(s string) string {
	return strings.NewReplacer("/", "_", "\\", "_", ".", "_", ":", "_", " ", "_").Replace(s)
}
