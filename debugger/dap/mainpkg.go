package dap

import (
	"debug/dwarf"
	"debug/elf"
	"path/filepath"
	"strings"
)

// MainPrefix returns the symbol prefix of the main package's functions in
// the ELF at path: SiGo names main.main so, and the package's other
// functions after its import path (github.com/user/app.handler). It's read
// from functions declared in main.main's directory; "main" when there are
// none or the image has no DWARF.
func MainPrefix(path string) string {
	f, err := elf.Open(path)
	if err != nil {
		return "main"
	}
	defer f.Close()
	d, err := f.DWARF()
	if err != nil {
		return "main"
	}
	type fn struct{ name, dir string }
	var fns []fn
	mainDir := ""
	r := d.Reader()
	var lines *dwarf.LineReader
	var files []*dwarf.LineFile
	for {
		e, err := r.Next()
		if err != nil || e == nil {
			break
		}
		switch e.Tag {
		case dwarf.TagCompileUnit:
			lines, _ = d.LineReader(e)
			files = nil
			if lines != nil {
				files = lines.Files()
			}
		case dwarf.TagSubprogram:
			// The linkage name is the symbol; DW_AT_name is the short name.
			name, _ := e.Val(dwarf.AttrLinkageName).(string)
			if name == "" {
				name, _ = e.Val(dwarf.AttrName).(string)
			}
			idx, ok := e.Val(dwarf.AttrDeclFile).(int64)
			if name == "" || !ok || idx <= 0 || int(idx) >= len(files) || files[idx] == nil {
				continue
			}
			dir := filepath.Dir(files[idx].Name)
			if name == "main.main" {
				mainDir = dir
				continue
			}
			fns = append(fns, fn{name, dir})
		}
	}
	if mainDir == "" {
		return "main"
	}
	for _, f := range fns {
		if f.dir == mainDir {
			if prefix := packageOf(f.name); prefix != "" && prefix != "main" {
				return prefix
			}
		}
	}
	return "main"
}

// packageOf returns the package path of a function symbol:
// "github.com/u/app" for "github.com/u/app.(*T).M".
func packageOf(symbol string) string {
	slash := strings.LastIndexByte(symbol, '/')
	dot := strings.IndexByte(symbol[slash+1:], '.')
	if dot < 0 {
		return ""
	}
	return symbol[:slash+1+dot]
}
