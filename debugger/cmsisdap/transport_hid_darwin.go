//go:build darwin && cgo

package cmsisdap

import "github.com/sstallion/go-hid"

func configureCMSISHIDPlatform() {
	hid.SetOpenExclusive(false)
}
