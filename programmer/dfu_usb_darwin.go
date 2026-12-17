//go:build darwin && cgo

package programmer

/*
#cgo LDFLAGS: -framework IOKit -framework CoreFoundation

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/usb/IOUSBLib.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	uint16_t vid;
	uint16_t pid;
	uint16_t bcdDevice;
	uint32_t locationID;
	char serial[128];
	char product[128];
	char manufacturer[128];
	uint8_t *cfgDesc;
	uint16_t cfgDescLen;
} sigo_darwin_usb_info_t;

typedef struct {
	IOUSBDeviceInterface182 **dev;
	IOUSBInterfaceInterface190 **iface;
	int ifaceOpen;
	uint8_t openIfaceNum;
} sigo_darwin_dfu_handle_t;

static void sigo_cfstr_to_cstr(CFTypeRef ref, char *dst, size_t cap) {
	dst[0] = '\0';
	if (ref == NULL || CFGetTypeID(ref) != CFStringGetTypeID()) {
		return;
	}
	CFStringGetCString((CFStringRef)ref, dst, (CFIndex)cap, kCFStringEncodingUTF8);
}

static IOUSBDeviceInterface182 **sigo_query_usb_device(io_service_t service) {
	IOCFPlugInInterface **plugIn = NULL;
	SInt32 score = 0;
	kern_return_t kr = IOCreatePlugInInterfaceForService(
		service,
		kIOUSBDeviceUserClientTypeID,
		kIOCFPlugInInterfaceID,
		&plugIn,
		&score
	);
	if (kr != kIOReturnSuccess || plugIn == NULL) {
		return NULL;
	}
	IOUSBDeviceInterface182 **dev = NULL;
	HRESULT hr = (*plugIn)->QueryInterface(
		plugIn,
		CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID182),
		(LPVOID *)&dev
	);
	(*plugIn)->Release(plugIn);
	if (hr != 0 || dev == NULL) {
		return NULL;
	}
	return dev;
}

static int sigo_darwin_list_usb(sigo_darwin_usb_info_t **outArr) {
	*outArr = NULL;
	CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
	if (matching == NULL) {
		return 0;
	}
	io_iterator_t iter = 0;
	if (IOServiceGetMatchingServices(0, matching, &iter) != kIOReturnSuccess) {
		return 0;
	}

	int cap = 16;
	int count = 0;
	sigo_darwin_usb_info_t *arr = (sigo_darwin_usb_info_t *)calloc((size_t)cap, sizeof(sigo_darwin_usb_info_t));
	if (arr == NULL) {
		IOObjectRelease(iter);
		return 0;
	}

	io_service_t service;
	while ((service = IOIteratorNext(iter)) != 0) {
		IOUSBDeviceInterface182 **dev = sigo_query_usb_device(service);
		if (dev != NULL) {
			IOUSBConfigurationDescriptorPtr cfgPtr = NULL;
			if ((*dev)->GetConfigurationDescriptorPtr(dev, 0, &cfgPtr) == kIOReturnSuccess && cfgPtr != NULL) {
				uint16_t totalLen = USBToHostWord(cfgPtr->wTotalLength);
				if (totalLen >= 9 && totalLen <= 4096) {
					if (count == cap) {
						cap *= 2;
						sigo_darwin_usb_info_t *grown = (sigo_darwin_usb_info_t *)realloc(arr, (size_t)cap * sizeof(sigo_darwin_usb_info_t));
						if (grown == NULL) {
							(*dev)->Release(dev);
							IOObjectRelease(service);
							break;
						}
						arr = grown;
					}
					sigo_darwin_usb_info_t * dst = &arr[count];
					memset(dst, 0, sizeof(*dst));
					(*dev)->GetDeviceVendor(dev, &dst->vid);
					(*dev)->GetDeviceProduct(dev, &dst->pid);
					(*dev)->GetDeviceReleaseNumber(dev, &dst->bcdDevice);
					(*dev)->GetLocationID(dev, &dst->locationID);

					CFTypeRef sSer = IORegistryEntryCreateCFProperty(service, CFSTR("USB Serial Number"), kCFAllocatorDefault, 0);
					CFTypeRef sProd = IORegistryEntryCreateCFProperty(service, CFSTR("USB Product Name"), kCFAllocatorDefault, 0);
					CFTypeRef sMfg = IORegistryEntryCreateCFProperty(service, CFSTR("USB Vendor Name"), kCFAllocatorDefault, 0);
					sigo_cfstr_to_cstr(sSer, dst->serial, sizeof(dst->serial));
					sigo_cfstr_to_cstr(sProd, dst->product, sizeof(dst->product));
					sigo_cfstr_to_cstr(sMfg, dst->manufacturer, sizeof(dst->manufacturer));
					if (sSer) CFRelease(sSer);
					if (sProd) CFRelease(sProd);
					if (sMfg) CFRelease(sMfg);

					dst->cfgDesc = (uint8_t *)malloc(totalLen);
					if (dst->cfgDesc != NULL) {
						memcpy(dst->cfgDesc, cfgPtr, totalLen);
						dst->cfgDescLen = totalLen;
						count++;
					}
				}
			}
			(*dev)->Release(dev);
		}
		IOObjectRelease(service);
	}

	IOObjectRelease(iter);
	*outArr = arr;
	return count;
}

static void sigo_darwin_free_usb_list(sigo_darwin_usb_info_t *arr, int count) {
	if (arr == NULL) return;
	for (int i = 0; i < count; i++) {
		free(arr[i].cfgDesc);
	}
	free(arr);
}

static sigo_darwin_dfu_handle_t *sigo_darwin_open_dfu(uint16_t wantVID, uint16_t wantPID, uint32_t wantLoc) {
	CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
	if (matching == NULL) return NULL;
	io_iterator_t iter = 0;
	if (IOServiceGetMatchingServices(0, matching, &iter) != kIOReturnSuccess) {
		return NULL;
	}

	sigo_darwin_dfu_handle_t *handle = NULL;
	io_service_t service;
	while ((service = IOIteratorNext(iter)) != 0) {
		IOUSBDeviceInterface182 **dev = sigo_query_usb_device(service);
		IOObjectRelease(service);
		if (dev == NULL) continue;

		uint16_t vid = 0, pid = 0;
		uint32_t loc = 0;
		(*dev)->GetDeviceVendor(dev, &vid);
		(*dev)->GetDeviceProduct(dev, &pid);
		(*dev)->GetLocationID(dev, &loc);

		if (vid == wantVID && pid == wantPID && (wantLoc == 0 || loc == wantLoc)) {
			if ((*dev)->USBDeviceOpenSeize(dev) == kIOReturnSuccess) {
				uint8_t curCfg = 0;
				if ((*dev)->GetConfiguration(dev, &curCfg) == kIOReturnSuccess && curCfg == 0) {
					IOUSBConfigurationDescriptorPtr cfgPtr = NULL;
					if ((*dev)->GetConfigurationDescriptorPtr(dev, 0, &cfgPtr) == kIOReturnSuccess && cfgPtr != NULL) {
						(*dev)->SetConfiguration(dev, cfgPtr->bConfigurationValue);
					}
				}
				handle = (sigo_darwin_dfu_handle_t *)calloc(1, sizeof(sigo_darwin_dfu_handle_t));
				if (handle != NULL) {
					handle->dev = dev;
					break;
				}
				(*dev)->USBDeviceClose(dev);
			}
		}
		(*dev)->Release(dev);
	}

	IOObjectRelease(iter);
	return handle;
}

static int sigo_darwin_claim_alt(sigo_darwin_dfu_handle_t *h, uint8_t ifaceNum, uint8_t altSetting) {
	if (h == NULL || h->dev == NULL) return -1;

	if (!h->ifaceOpen || h->openIfaceNum != ifaceNum) {
		if (h->ifaceOpen && h->iface != NULL) {
			(*h->iface)->USBInterfaceClose(h->iface);
			(*h->iface)->Release(h->iface);
			h->iface = NULL;
			h->ifaceOpen = 0;
		}

		IOUSBFindInterfaceRequest req;
		req.bInterfaceClass = kIOUSBFindInterfaceDontCare;
		req.bInterfaceSubClass = kIOUSBFindInterfaceDontCare;
		req.bInterfaceProtocol = kIOUSBFindInterfaceDontCare;
		req.bAlternateSetting = kIOUSBFindInterfaceDontCare;

		io_iterator_t iter = 0;
		if ((*h->dev)->CreateInterfaceIterator(h->dev, &req, &iter) != kIOReturnSuccess) {
			return -1;
		}
		io_service_t serv;
		while ((serv = IOIteratorNext(iter)) != 0) {
			IOCFPlugInInterface **plugIn = NULL;
			SInt32 score = 0;
			if (IOCreatePlugInInterfaceForService(serv, kIOUSBInterfaceUserClientTypeID, kIOCFPlugInInterfaceID, &plugIn, &score) == kIOReturnSuccess && plugIn != NULL) {
				IOUSBInterfaceInterface190 **ifc = NULL;
				if ((*plugIn)->QueryInterface(plugIn, CFUUIDGetUUIDBytes(kIOUSBInterfaceInterfaceID190), (LPVOID *)&ifc) == 0 && ifc != NULL) {
					uint8_t num = 0xFF;
					(*ifc)->GetInterfaceNumber(ifc, &num);
					if (num == ifaceNum) {
						if ((*ifc)->USBInterfaceOpenSeize(ifc) == kIOReturnSuccess ||
							(*ifc)->USBInterfaceOpen(ifc) == kIOReturnSuccess) {
							h->iface = ifc;
							h->ifaceOpen = 1;
							h->openIfaceNum = ifaceNum;
							(*plugIn)->Release(plugIn);
							IOObjectRelease(serv);
							break;
						}
					}
					(*ifc)->Release(ifc);
				}
				(*plugIn)->Release(plugIn);
			}
			IOObjectRelease(serv);
		}
		IOObjectRelease(iter);
	}

	if (h->ifaceOpen && h->iface != NULL) {
		IOReturn kr = (*h->iface)->SetAlternateInterface(h->iface, altSetting);
		if (kr != kIOReturnSuccess && altSetting != 0) {
			return (int)kr;
		}
	}
	return 0;
}

static int sigo_darwin_control(
	sigo_darwin_dfu_handle_t *h,
	uint8_t bmReqType,
	uint8_t bRequest,
	uint16_t wValue,
	uint16_t wIndex,
	void *data,
	uint16_t wLength,
	uint32_t timeoutMs,
	uint32_t *outTransferred
) {
	if (h == NULL || h->dev == NULL) return -1;
	IOUSBDevRequestTO req;
	memset(&req, 0, sizeof(req));
	req.bmRequestType = bmReqType;
	req.bRequest = bRequest;
	req.wValue = wValue;
	req.wIndex = wIndex;
	req.wLength = wLength;
	req.pData = data;
	req.noDataTimeout = timeoutMs;
	req.completionTimeout = timeoutMs;

	IOReturn kr = (*h->dev)->DeviceRequestTO(h->dev, &req);
	if (kr != kIOReturnSuccess) {
		return (int)kr;
	}
	if (outTransferred != NULL) {
		*outTransferred = req.wLenDone;
	}
	return 0;
}

static int sigo_darwin_reset_usb(sigo_darwin_dfu_handle_t *h) {
	if (h == NULL || h->dev == NULL) return -1;
	return (int)(*h->dev)->ResetDevice(h->dev);
}

static void sigo_darwin_close_dfu(sigo_darwin_dfu_handle_t *h) {
	if (h == NULL) return;
	if (h->ifaceOpen && h->iface != NULL) {
		(*h->iface)->USBInterfaceClose(h->iface);
		(*h->iface)->Release(h->iface);
		h->iface = NULL;
		h->ifaceOpen = 0;
	}
	if (h->dev != NULL) {
		(*h->dev)->USBDeviceClose(h->dev);
		(*h->dev)->Release(h->dev);
		h->dev = NULL;
	}
	free(h);
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"time"
	"unsafe"
)

func nativeDFUSupported() bool { return true }

func enumeratePlatformDFUDevices() []dfuDeviceInfo {
	var rawArr *C.sigo_darwin_usb_info_t
	count := int(C.sigo_darwin_list_usb(&rawArr))
	if count <= 0 || rawArr == nil {
		return nil
	}
	defer C.sigo_darwin_free_usb_list(rawArr, C.int(count))

	slice := unsafe.Slice(rawArr, count)
	var out []dfuDeviceInfo
	for i := range slice {
		item := &slice[i]
		if item.cfgDesc == nil || item.cfgDescLen < 9 {
			continue
		}
		cfgBytes := C.GoBytes(unsafe.Pointer(item.cfgDesc), C.int(item.cfgDescLen))
		alts := parseUSBConfigDFUInterfaces(cfgBytes)
		if len(alts) == 0 {
			continue
		}
		out = append(out, dfuDeviceInfo{
			VID:          uint16(item.vid),
			PID:          uint16(item.pid),
			BCDDevice:    uint16(item.bcdDevice),
			Serial:       strings.TrimSpace(C.GoString(&item.serial[0])),
			Product:      strings.TrimSpace(C.GoString(&item.product[0])),
			Manufacturer: strings.TrimSpace(C.GoString(&item.manufacturer[0])),
			Path:         fmt.Sprintf("iokit:0x%08x", uint32(item.locationID)),
			AltSettings:  alts,
		})
	}
	return out
}

type darwinDFUUSBHandle struct {
	ptr  *C.sigo_darwin_dfu_handle_t
	info dfuDeviceInfo
}

func openPlatformDFUDevice(info dfuDeviceInfo) (dfuUSBHandle, error) {
	var loc uint32
	if hexLoc, ok := strings.CutPrefix(info.Path, "iokit:"); ok {
		if v, err := strconv.ParseUint(hexLoc, 0, 32); err == nil {
			loc = uint32(v)
		}
	}
	ptr := C.sigo_darwin_open_dfu(C.uint16_t(info.VID), C.uint16_t(info.PID), C.uint32_t(loc))
	if ptr == nil {
		return nil, fmt.Errorf("opening IOKit USB DFU device %s (%s) failed", info.VIDPID(), info.Path)
	}
	return &darwinDFUUSBHandle{ptr: ptr, info: info}, nil
}

func (h *darwinDFUUSBHandle) Info() dfuDeviceInfo { return h.info }

func (h *darwinDFUUSBHandle) ClaimAndSetAlt(interfaceNum, altSetting uint8) error {
	rc := C.sigo_darwin_claim_alt(h.ptr, C.uint8_t(interfaceNum), C.uint8_t(altSetting))
	if rc != 0 {
		return fmt.Errorf("IOKit SetAlternateInterface(iface=%d, alt=%d) failed: 0x%x", interfaceNum, altSetting, uint32(rc))
	}
	return nil
}

func (h *darwinDFUUSBHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	ms := C.uint32_t(max(timeout.Milliseconds(), 100))
	var ptr unsafe.Pointer
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		ptr = unsafe.Pointer(&buf[0])
	}
	var done C.uint32_t
	rc := C.sigo_darwin_control(
		h.ptr,
		C.uint8_t(bmRequestType),
		C.uint8_t(bRequest),
		C.uint16_t(wValue),
		C.uint16_t(wIndex),
		ptr,
		C.uint16_t(len(buf)),
		ms,
		&done,
	)
	runtime.KeepAlive(buf)
	if rc != 0 {
		return 0, fmt.Errorf("IOKit USB control transfer failed (IOReturn 0x%x)", uint32(rc))
	}
	return int(done), nil
}

func (h *darwinDFUUSBHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *darwinDFUUSBHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *darwinDFUUSBHandle) ResetUSB() error {
	rc := C.sigo_darwin_reset_usb(h.ptr)
	if rc != 0 {
		return fmt.Errorf("IOKit ResetDevice failed (0x%x)", uint32(rc))
	}
	return nil
}

func (h *darwinDFUUSBHandle) Close() error {
	if h.ptr != nil {
		C.sigo_darwin_close_dfu(h.ptr)
		h.ptr = nil
	}
	return nil
}
