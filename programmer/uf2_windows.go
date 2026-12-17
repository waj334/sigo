//go:build windows

package programmer

import (
	"os"
	"path/filepath"
	"runtime"
	"syscall"
	"unsafe"
)

var (
	modKernel32UF2       = syscall.NewLazyDLL("kernel32.dll")
	procGetLogicalDrives = modKernel32UF2.NewProc("GetLogicalDrives")
	procGetDriveTypeW    = modKernel32UF2.NewProc("GetDriveTypeW")
)

const (
	winDriveRemovable = 2
	winDriveFixed     = 3
)

// listPlatformUF2Mounts scans mounted Windows drive letters for UF2
// mass-storage volumes containing INFO_UF2.TXT at their root (e.g. D:\INFO_UF2.TXT),
// returning DRIVE_REMOVABLE volumes ahead of DRIVE_FIXED volumes and skipping
// network/optical drives.
func listPlatformUF2Mounts() []string {
	mask, _, _ := procGetLogicalDrives.Call()
	if mask == 0 {
		return nil
	}

	var out []string
	collectType := func(wantType uintptr, skipBelow byte) {
		for letter := byte('A'); letter <= byte('Z'); letter++ {
			if letter < skipBelow || mask&(1<<(letter-'A')) == 0 {
				continue
			}
			root := string([]byte{letter, ':', '\\'})
			rootPtr, err := syscall.UTF16PtrFromString(root)
			if err != nil {
				continue
			}
			dt, _, _ := procGetDriveTypeW.Call(uintptr(unsafe.Pointer(rootPtr)))
			runtime.KeepAlive(rootPtr)
			if dt != wantType {
				continue
			}
			if info, err := os.Stat(filepath.Join(root, "INFO_UF2.TXT")); err == nil && !info.IsDir() {
				out = append(out, root)
			}
		}
	}

	collectType(winDriveRemovable, 'A')
	collectType(winDriveFixed, 'D')
	return out
}
