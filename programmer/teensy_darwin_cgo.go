//go:build darwin && cgo

package programmer

/*
#cgo LDFLAGS: -framework IOKit -framework CoreFoundation

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/hid/IOHIDLib.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
	IOHIDManagerRef mgr;
	IOHIDDeviceRef  dev;
} sigo_halfkay_t;

// sigo_halfkay_open locates and opens the first HalfKay HID device (vid:pid:usagePage).
// Returns:
//   1  on success (*out_handle populated),
//   0  when no matching HalfKay device is attached,
//  <0  when opening the manager or device failed with an IOReturn error.
static int sigo_halfkay_open(int32_t vid, int32_t pid, int32_t usagePage, sigo_halfkay_t **out_handle, int *out_kr) {
	*out_handle = NULL;
	*out_kr = 0;

	IOHIDManagerRef mgr = IOHIDManagerCreate(kCFAllocatorDefault, kIOHIDOptionsTypeNone);
	if (mgr == NULL) {
		*out_kr = -1;
		return -1;
	}

	CFMutableDictionaryRef match = CFDictionaryCreateMutable(
		kCFAllocatorDefault,
		3,
		&kCFTypeDictionaryKeyCallBacks,
		&kCFTypeDictionaryValueCallBacks
	);
	if (match == NULL) {
		CFRelease(mgr);
		*out_kr = -1;
		return -1;
	}

	CFNumberRef vidNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &vid);
	CFNumberRef pidNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pid);
	CFNumberRef upNum  = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &usagePage);
	if (vidNum != NULL && pidNum != NULL && upNum != NULL) {
		CFDictionarySetValue(match, CFSTR(kIOHIDVendorIDKey), vidNum);
		CFDictionarySetValue(match, CFSTR(kIOHIDProductIDKey), pidNum);
		CFDictionarySetValue(match, CFSTR(kIOHIDPrimaryUsagePageKey), upNum);
	}
	if (vidNum != NULL) CFRelease(vidNum);
	if (pidNum != NULL) CFRelease(pidNum);
	if (upNum != NULL) CFRelease(upNum);

	IOHIDManagerSetDeviceMatching(mgr, match);
	CFRelease(match);

	IOReturn kr = IOHIDManagerOpen(mgr, kIOHIDOptionsTypeNone);
	if (kr != kIOReturnSuccess) {
		CFRelease(mgr);
		*out_kr = (int)kr;
		return -1;
	}

	CFSetRef set = IOHIDManagerCopyDevices(mgr);
	if (set == NULL) {
		IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
		CFRelease(mgr);
		return 0;
	}

	CFIndex count = CFSetGetCount(set);
	if (count <= 0) {
		CFRelease(set);
		IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
		CFRelease(mgr);
		return 0;
	}

	const void **vals = (const void **)calloc((size_t)count, sizeof(void *));
	if (vals == NULL) {
		CFRelease(set);
		IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
		CFRelease(mgr);
		*out_kr = -1;
		return -1;
	}
	CFSetGetValues(set, vals);

	IOHIDDeviceRef chosen = NULL;
	IOReturn lastErr = kIOReturnSuccess;
	for (CFIndex i = 0; i < count; i++) {
		IOHIDDeviceRef dev = (IOHIDDeviceRef)vals[i];
		if (dev == NULL) continue;
		IOReturn openKr = IOHIDDeviceOpen(dev, kIOHIDOptionsTypeNone);
		if (openKr == kIOReturnSuccess) {
			CFRetain(dev);
			chosen = dev;
			break;
		}
		lastErr = openKr;
	}

	free(vals);
	CFRelease(set);

	if (chosen == NULL) {
		IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
		CFRelease(mgr);
		if (lastErr != kIOReturnSuccess) {
			*out_kr = (int)lastErr;
			return -1;
		}
		return 0;
	}

	sigo_halfkay_t *h = (sigo_halfkay_t *)calloc(1, sizeof(sigo_halfkay_t));
	if (h == NULL) {
		IOHIDDeviceClose(chosen, kIOHIDOptionsTypeNone);
		CFRelease(chosen);
		IOHIDManagerClose(mgr, kIOHIDOptionsTypeNone);
		CFRelease(mgr);
		*out_kr = -1;
		return -1;
	}
	h->mgr = mgr;
	h->dev = chosen;
	*out_handle = h;
	return 1;
}

static int sigo_halfkay_write(sigo_halfkay_t *h, const uint8_t *report, CFIndex len) {
	if (h == NULL || h->dev == NULL) {
		return -1;
	}
	return (int)IOHIDDeviceSetReport(h->dev, kIOHIDReportTypeOutput, 0, report, len);
}

static void sigo_halfkay_close(sigo_halfkay_t *h) {
	if (h == NULL) return;
	if (h->dev != NULL) {
		IOHIDDeviceClose(h->dev, kIOHIDOptionsTypeNone);
		CFRelease(h->dev);
		h->dev = NULL;
	}
	if (h->mgr != NULL) {
		IOHIDManagerClose(h->mgr, kIOHIDOptionsTypeNone);
		CFRelease(h->mgr);
		h->mgr = NULL;
	}
	free(h);
}
*/
import "C"

import (
	"fmt"
	"time"
	"unsafe"
)

const (
	ioReturnNotAttached = -0x1ffffd27 // kIOReturnNotAttached (0xe00002d9)
	ioReturnOffline     = -0x1ffffd1f // kIOReturnOffline     (0xe00002e1)
)

type darwinHalfKay struct {
	h *C.sigo_halfkay_t
}

func halfKaySupported() bool { return true }

func openHalfKay() (halfKayDevice, error) {
	var h *C.sigo_halfkay_t
	var kr C.int
	rc := C.sigo_halfkay_open(C.int32_t(halfKayVID), C.int32_t(halfKayPID), C.int32_t(halfKayUsagePage), &h, &kr)
	if rc == 0 {
		return nil, errNoHalfKay
	}
	if rc < 0 {
		return nil, fmt.Errorf("opening HalfKay via IOKit failed (IOReturn 0x%08x)", uint32(kr))
	}
	return &darwinHalfKay{h: h}, nil
}

func (d *darwinHalfKay) WriteReport(report []byte, timeout time.Duration) error {
	if d.h == nil || len(report) == 0 {
		return fmt.Errorf("HalfKay device is closed")
	}
	isReboot := len(report) >= 3 && report[0] == 0xFF && report[1] == 0xFF && report[2] == 0xFF
	deadline := time.Now().Add(timeout)
	for {
		kr := int(C.sigo_halfkay_write(
			d.h,
			(*C.uint8_t)(unsafe.Pointer(&report[0])),
			C.CFIndex(len(report)),
		))
		if kr == 0 {
			return nil
		}
		if isReboot && (kr == ioReturnNotAttached || kr == ioReturnOffline) {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("IOHIDDeviceSetReport failed (IOReturn 0x%08x)", uint32(kr))
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func (d *darwinHalfKay) Close() error {
	if d.h != nil {
		C.sigo_halfkay_close(d.h)
		d.h = nil
	}
	return nil
}
