package mcpserver

import (
	"os"
	"strings"
	"sync"
)

// builtImages remembers the image each target's last build or flash
// wrote, for flash's build: false.
type builtImages struct {
	mu     sync.Mutex
	images map[string]string
}

func builtKey(dir string, targetArgs []string, core string) string {
	return dir + "\x00" + strings.Join(targetArgs, "\x00") + "\x00" + core
}

// builtImage is the ELF image r wrote for core (""; the only one, or a
// multi-core target's combined image): "" for none, or several to choose
// from.
func builtImage(r OpResult, core string) string {
	var found, combined string
	for _, a := range r.Artifacts {
		if a.Format != "" && a.Format != "elf" {
			continue
		}
		switch {
		case a.Combined:
			combined = a.Path
		case core == "" || a.Core == core:
			if found != "" {
				found = "-"
			} else {
				found = a.Path
			}
		}
	}
	if core == "" && combined != "" {
		return combined
	}
	if found == "-" {
		return ""
	}
	return found
}

func (b *builtImages) remember(key, image string) {
	if image == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.images == nil {
		b.images = map[string]string{}
	}
	b.images[key] = image
}

// last is the image key's last build wrote, if it's still there.
func (b *builtImages) last(key string) string {
	b.mu.Lock()
	image := b.images[key]
	b.mu.Unlock()
	if image == "" {
		return ""
	}
	if _, err := os.Stat(image); err != nil {
		return ""
	}
	return image
}
