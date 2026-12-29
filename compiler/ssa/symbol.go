package ssa

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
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

	// Ownership & borrow-checking metadata populated by //sigo:* directives.
	IsAffine     bool   // //sigo:affine on a type declaration
	IsDrop       bool   // //sigo:drop on a method declaration
	DropType     string // qualified receiver type name for a //sigo:drop method
	DropMethod   string // qualified drop method symbol recorded on a type
	LifetimeSpec string // raw //sigo:lifetime mapping expression
	ReceiverMode string // "ro", "mut", or "move" from //sigo:ro / //sigo:mut / //sigo:move
	IsTrusted    bool   // //sigo:trusted on a function
	IsSafe       bool   // //sigo:safe on a function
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

// DigestForPackage returns a deterministic SHA-256 hex digest of all
// SymbolInfo entries belonging to pkgPath (including //go:linkname,
// //sigo:export, //sigo:section, //sigo:linkage, and ownership directives).
func (s *SymbolInfoStore) DigestForPackage(pkgPath string) string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	prefix := pkgPath + "."
	var keys []string
	for k := range s.info {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}
	if len(keys) == 0 {
		return ""
	}
	slices.Sort(keys)

	h := sha256.New()
	for _, k := range keys {
		info := s.info[k]
		var attrs []string
		for a := range info.Attributes {
			attrs = append(attrs, a)
		}
		slices.Sort(attrs)
		fmt.Fprintf(h, "%s\x00%s\x00%t\x00%t\x00%t\x00%t\x00%t\x00%s\x00%s\x00%d\x00%d\x00%t\x00%t\x00%s\x00%s\x00%s\x00%s\x00%t\x00%t\x00%s\x00%s\x00%s\x00%s\n",
			k, info.LinkName, info.Exported, info.ExternalLinkage, info.IsCGoFunc,
			info.IsInterrupt, info.IsRequired, info.Linkage, info.Section,
			info.Alignment, info.StackSize, info.IsAffine, info.IsDrop,
			info.DropType, info.DropMethod, info.LifetimeSpec, info.ReceiverMode,
			info.IsTrusted, info.IsSafe,
			strings.Join(attrs, ","), strings.Join(info.EmbedPatterns, ","),
			info.AssetPath, strings.Join(info.AssetArgs, ","),
		)
	}
	return hex.EncodeToString(h.Sum(nil))
}
