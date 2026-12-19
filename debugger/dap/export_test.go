package dap

import "strconv"

// SymbolLocations gives the image's sized symbols' names with where each is
// declared or used ("path:line"), for the external tests.
func SymbolLocations(path string) (map[string]string, error) {
	info, err := loadELFInfo(path)
	if err != nil {
		return nil, err
	}
	symbols, err := loadSizedSymbols(path, info)
	if err != nil {
		return nil, err
	}
	out := make(map[string]string, len(symbols))
	for _, s := range symbols {
		if s.Path != "" {
			out[s.Name] = s.Path + ":" + strconv.Itoa(s.Line)
		}
	}
	return out, nil
}
