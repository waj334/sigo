package ssa

import (
	"context"
	"encoding/binary"
	"fmt"
	"go/token"
	"hash/fnv"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"pkg.si-go.dev/go-mlir/mlir"
)

const locCacheShards = 64

type locCacheShard struct {
	mu sync.RWMutex
	m  map[token.Pos]mlir.FileLineColLoc
}

func (b *Builder) resolveFilename(raw string) string {
	if raw == "" {
		return ""
	}
	b.resolvedPathsMutex.RLock()
	resolved, ok := b.resolvedPaths[raw]
	b.resolvedPathsMutex.RUnlock()
	if ok {
		return resolved
	}

	resolved, err := filepath.EvalSymlinks(raw)
	if err != nil {
		resolved = raw
	}

	b.resolvedPathsMutex.Lock()
	b.resolvedPaths[raw] = resolved
	b.resolvedPathsMutex.Unlock()
	return resolved
}

func (b *Builder) unscopedLocation(p token.Pos) mlir.FileLineColLoc {
	if !p.IsValid() {
		return b._noFileLoc
	}

	shard := &b.locCache[uint(p)&(locCacheShards-1)]
	shard.mu.RLock()
	loc, ok := shard.m[p]
	shard.mu.RUnlock()
	if ok {
		return loc
	}

	// Get the file positioning information associated with the location.
	pos := b.config.Fset.Position(p)
	if !pos.IsValid() {
		return b._noFileLoc
	}

	filename := b.resolveFilename(pos.Filename)
	loc = mlir.NewFileLineCol(b.config.Ctx, filename, pos.Line, pos.Column)

	shard.mu.Lock()
	shard.m[p] = loc
	shard.mu.Unlock()
	return loc
}

func (b *Builder) location(ctx context.Context, p token.Pos) mlir.LocationLike {
	locAttr := b.unscopedLocation(p)

	// Fuse the current scope information with the location.
	if scope := currentScope(ctx); !scope.IsNull() {
		return mlir.NewFusedLoc(b.ctx, []mlir.LocationLike{locAttr}, scope)
	}

	return locAttr
}

func (b *Builder) locationHashString(p token.Pos) string {
	pos := b.config.Fset.Position(p)
	if !pos.IsValid() {
		panic("attempting to hash invalid position")
	}

	filename := b.resolveFilename(pos.Filename)

	// Create the hasher that will generate the unique hash for the token position.
	hasher := fnv.New32()
	io.WriteString(hasher, filename)
	var lineCol [8]byte
	binary.LittleEndian.PutUint32(lineCol[0:4], uint32(pos.Line))
	binary.LittleEndian.PutUint32(lineCol[4:8], uint32(pos.Column))
	hasher.Write(lineCol[:])
	return fmt.Sprintf("%X", hasher.Sum32())
}

func (b *Builder) locationString(pos token.Pos) string {
	if pos.IsValid() {
		pos := b.config.Fset.Position(pos)
		if buf, err := os.ReadFile(pos.Filename); err == nil {
			line := strings.Split(string(buf), "\n")[pos.Line-1]
			column := []rune(strings.Repeat(" ", len(line)))
			for i, r := range line {
				switch r {
				case '\t':
					// Copy tabs.
					column[i] = r
				}
				if i == pos.Column-1 {
					column[i] = '^'
				}
			}
			return fmt.Sprintf("%s\n%s", line, string(column))
		}
	}
	return ""
}
