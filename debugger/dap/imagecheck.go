package dap

import (
	"bytes"
	"debug/elf"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"path/filepath"
	"time"
)

// ImageMismatchWarning starts the console line saying the target doesn't
// run the debugged image.
const ImageMismatchWarning = "Warning: the target isn't running "

// checkImage compares the start of the image's code, as the ELF has it,
// with the target's memory once GDB has attached. Attaching without
// flashing to firmware built from other sources gives wrong stacks and
// values and breakpoints that never hit; this says so up front.
func (p *Proxy) checkImage() {
	p.mu.Lock()
	b := p.backend
	p.mu.Unlock()
	if b == nil || b.ELF == "" {
		return
	}
	addr, want, err := imageSample(b.ELF, 64)
	if err != nil || len(want) == 0 {
		return
	}
	args, _ := json.Marshal(map[string]any{"memoryReference": fmt.Sprintf("%#x", addr), "count": len(want)})
	r := p.call("readMemory", args, 10*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		return
	}
	var body struct {
		Data string `json:"data"`
	}
	_ = json.Unmarshal(r.Body, &body)
	got, err := base64.StdEncoding.DecodeString(body.Data)
	if err != nil || len(got) != len(want) || bytes.Equal(got, want) {
		return
	}
	p.Output("stderr", fmt.Sprintf("%s%s: its code at %#x differs from the image's. "+
		"Program it, or debug the image the target runs: stacks, values and breakpoints will be wrong.\n",
		ImageMismatchWarning, filepath.Base(b.ELF), addr))
}

// imageSample returns up to n bytes of the image's code where the target
// runs it from flash: the loadable executable segment that holds the entry
// point, else the first one, that isn't copied to RAM at startup.
func imageSample(path string, n int) (uint64, []byte, error) {
	f, err := elf.Open(path)
	if err != nil {
		return 0, nil, err
	}
	defer f.Close()
	var pick *elf.Prog
	for _, prog := range f.Progs {
		if prog.Type != elf.PT_LOAD || prog.Flags&elf.PF_X == 0 || prog.Filesz < 16 || prog.Vaddr != prog.Paddr {
			continue
		}
		entry := f.Entry &^ 1
		if entry >= prog.Vaddr && entry < prog.Vaddr+prog.Filesz {
			pick = prog
			break
		}
		if pick == nil {
			pick = prog
		}
	}
	if pick == nil {
		return 0, nil, nil
	}
	size := min(uint64(n), pick.Filesz)
	data := make([]byte, size)
	if _, err := io.ReadFull(pick.Open(), data); err != nil {
		return 0, nil, err
	}
	return pick.Vaddr, data, nil
}
