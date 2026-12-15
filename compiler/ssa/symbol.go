package ssa

import (
	"slices"
	"strings"
	"sync"
)

type SymbolInfo struct {
	LinkName        string
	Exported        bool
	ExternalLinkage bool
	IsCGoFunc       bool
	IsInterrupt     bool
	IsRequired      bool
	Linkage         string
	Attributes      map[string]struct{}
	Section         string
	Alignment       int64
	EmbedPatterns   []string
	AssetPath       string
	AssetArgs       []string

	// StackSize, when non-zero, overrides the default goroutine/coroutine
	// stack size for callers that launch this function via `go` or
	// `runtime.newcoro`. Set by `//sigo:stacksize N` on the function
	// declaration.
	StackSize uint64
}

type SymbolInfoStore struct {
	info map[string]*SymbolInfo
	mu   sync.RWMutex
}

var emptySymbolInfo SymbolInfo

func NewSymbolInfoStore() *SymbolInfoStore {
	return &SymbolInfoStore{
		info: map[string]*SymbolInfo{},
	}
}

func (s *SymbolInfoStore) LookupSymbolInfo(symbol string) *SymbolInfo {
	s.mu.RLock()
	info, ok := s.info[symbol]
	s.mu.RUnlock()
	if !ok {
		return &emptySymbolInfo
	}
	return info
}

func (s *SymbolInfoStore) GetSymbolInfo(symbol string) *SymbolInfo {
	s.mu.Lock()
	defer s.mu.Unlock()

	info, ok := s.info[symbol]
	if !ok {
		info = &SymbolInfo{
			Attributes: map[string]struct{}{},
		}
		s.info[symbol] = info
	}
	return info
}

// ExportedSymbols returns the link names of the symbols that package pkgPath
// marks with //sigo:export (or //go:export), sorted.
func (s *SymbolInfoStore) ExportedSymbols(pkgPath string) []string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	prefix := pkgPath + "."
	var names []string
	for symbol, info := range s.info {
		if !info.Exported || !strings.HasPrefix(symbol, prefix) {
			continue
		}
		// A method's qualified name is pkgPath.Type.Method: skip anything
		// that is not a package-level name.
		if strings.Contains(symbol[len(prefix):], ".") {
			continue
		}
		name := symbol
		if len(info.LinkName) > 0 {
			name = info.LinkName
		}
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}
