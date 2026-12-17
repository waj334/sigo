//go:build darwin && cgo

package usbtransport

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
} sigo_usb_darwin_info_t;

typedef struct {
	IOUSBDeviceInterface182 **dev;
	IOUSBInterfaceInterface190 **iface;
	int devOpen;
	int ifaceOpen;
	uint8_t inPipeRef;
	uint8_t outPipeRef;
} sigo_usb_darwin_handle_t;

static void sigo_usb_cfstr(CFTypeRef ref, char *dst, size_t cap) {
	dst[0] = '\0';
	if (ref == NULL || CFGetTypeID(ref) != CFStringGetTypeID()) {
		return;
	}
	CFStringGetCString((CFStringRef)ref, dst, (CFIndex)cap, kCFStringEncodingUTF8);
}

static IOUSBDeviceInterface182 **sigo_usb_query_dev(io_service_t service) {
	IOCFPlugInInterface **plugIn = NULL;
	SInt32 score = 0;
	if (IOCreatePlugInInterfaceForService(service, kIOUSBDeviceUserClientTypeID, kIOCFPlugInInterfaceID, &plugIn, &score) != kIOReturnSuccess || plugIn == NULL) {
		return NULL;
	}
	IOUSBDeviceInterface182 **dev = NULL;
	HRESULT hr = (*plugIn)->QueryInterface(plugIn, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID182), (LPVOID *)&dev);
	(*plugIn)->Release(plugIn);
	if (hr != 0 || dev == NULL) {
		return NULL;
	}
	return dev;
}

static int sigo_usb_darwin_list(sigo_usb_darwin_info_t **outArr) {
	*outArr = NULL;
	CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
	if (matching == NULL) return 0;
	io_iterator_t iter = 0;
	if (IOServiceGetMatchingServices(0, matching, &iter) != kIOReturnSuccess) return 0;

	int cap = 16, count = 0;
	sigo_usb_darwin_info_t *arr = (sigo_usb_darwin_info_t *)calloc((size_t)cap, sizeof(sigo_usb_darwin_info_t));
	if (arr == NULL) {
		IOObjectRelease(iter);
		return 0;
	}

	io_service_t service;
	while ((service = IOIteratorNext(iter)) != 0) {
		IOUSBDeviceInterface182 **dev = sigo_usb_query_dev(service);
		if (dev != NULL) {
			IOUSBConfigurationDescriptorPtr cfgPtr = NULL;
			if ((*dev)->GetConfigurationDescriptorPtr(dev, 0, &cfgPtr) == kIOReturnSuccess && cfgPtr != NULL) {
				uint16_t totalLen = USBToHostWord(cfgPtr->wTotalLength);
				if (totalLen >= 9 && totalLen <= 4096) {
					if (count == cap) {
						cap *= 2;
						sigo_usb_darwin_info_t *grown = (sigo_usb_darwin_info_t *)realloc(arr, (size_t)cap * sizeof(sigo_usb_darwin_info_t));
						if (grown == NULL) {
							(*dev)->Release(dev);
							IOObjectRelease(service);
							break;
						}
						arr = grown;
					}
					sigo_usb_darwin_info_t *dst = &arr[count];
					memset(dst, 0, sizeof(*dst));
					(*dev)->GetDeviceVendor(dev, &dst->vid);
					(*dev)->GetDeviceProduct(dev, &dst->pid);
					(*dev)->GetDeviceReleaseNumber(dev, &dst->bcdDevice);
					(*dev)->GetLocationID(dev, &dst->locationID);

					CFTypeRef sSer = IORegistryEntryCreateCFProperty(service, CFSTR("USB Serial Number"), kCFAllocatorDefault, 0);
					CFTypeRef sProd = IORegistryEntryCreateCFProperty(service, CFSTR("USB Product Name"), kCFAllocatorDefault, 0);
					CFTypeRef sMfg = IORegistryEntryCreateCFProperty(service, CFSTR("USB Vendor Name"), kCFAllocatorDefault, 0);
					sigo_usb_cfstr(sSer, dst->serial, sizeof(dst->serial));
					sigo_usb_cfstr(sProd, dst->product, sizeof(dst->product));
					sigo_usb_cfstr(sMfg, dst->manufacturer, sizeof(dst->manufacturer));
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

static void sigo_usb_darwin_free_list(sigo_usb_darwin_info_t *arr, int count) {
	if (arr == NULL) return;
	for (int i = 0; i < count; i++) {
		free(arr[i].cfgDesc);
	}
	free(arr);
}

static sigo_usb_darwin_handle_t *sigo_usb_darwin_open(uint16_t wantVID, uint16_t wantPID, uint32_t wantLoc, uint8_t ifaceNum, uint8_t altSetting) {
	CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
	if (matching == NULL) return NULL;
	io_iterator_t iter = 0;
	if (IOServiceGetMatchingServices(0, matching, &iter) != kIOReturnSuccess) return NULL;

	sigo_usb_darwin_handle_t *h = NULL;
	io_service_t service;
	while ((service = IOIteratorNext(iter)) != 0) {
		IOUSBDeviceInterface182 **dev = sigo_usb_query_dev(service);
		IOObjectRelease(service);
		if (dev == NULL) continue;

		uint16_t vid = 0, pid = 0;
		uint32_t loc = 0;
		(*dev)->GetDeviceVendor(dev, &vid);
		(*dev)->GetDeviceProduct(dev, &pid);
		(*dev)->GetLocationID(dev, &loc);

		if (vid == wantVID && pid == wantPID && (wantLoc == 0 || loc == wantLoc)) {
			// On composite devices, avoid seizing the whole device when another
			// driver (such as AppleUSBCDC) owns sibling interfaces; open only the
			// target interface exclusively.
			int devOpened = ((*dev)->USBDeviceOpen(dev) == kIOReturnSuccess) ? 1 : 0;

			IOUSBFindInterfaceRequest req;
			req.bInterfaceClass = kIOUSBFindInterfaceDontCare;
			req.bInterfaceSubClass = kIOUSBFindInterfaceDontCare;
			req.bInterfaceProtocol = kIOUSBFindInterfaceDontCare;
			req.bAlternateSetting = kIOUSBFindInterfaceDontCare;

			io_iterator_t ifIter = 0;
			if ((*dev)->CreateInterfaceIterator(dev, &req, &ifIter) == kIOReturnSuccess) {
				io_service_t serv;
				while ((serv = IOIteratorNext(ifIter)) != 0) {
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
									if (altSetting != 0) {
										(*ifc)->SetAlternateInterface(ifc, altSetting);
									}
									h = (sigo_usb_darwin_handle_t *)calloc(1, sizeof(sigo_usb_darwin_handle_t));
									if (h != NULL) {
										h->dev = dev;
										h->devOpen = devOpened;
										h->iface = ifc;
										h->ifaceOpen = 1;

										UInt8 numEP = 0;
										(*ifc)->GetNumEndpoints(ifc, &numEP);
										for (UInt8 p = 1; p <= numEP; p++) {
											UInt8 dir = 0, epNum = 0, tType = 0, interval = 0;
											UInt16 mps = 0;
											if ((*ifc)->GetPipeProperties(ifc, p, &dir, &epNum, &tType, &mps, &interval) == kIOReturnSuccess) {
												if (tType == kUSBBulk) {
													if (dir == kUSBIn && h->inPipeRef == 0) h->inPipeRef = p;
													if (dir == kUSBOut && h->outPipeRef == 0) h->outPipeRef = p;
												}
											}
										}
									}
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
				IOObjectRelease(ifIter);
			}

			if (h != NULL) {
				break;
			}
			if (devOpened) {
				(*dev)->USBDeviceClose(dev);
			}
		}
		(*dev)->Release(dev);
	}
	IOObjectRelease(iter);
	return h;
}

static int sigo_usb_darwin_read_bulk(sigo_usb_darwin_handle_t *h, void *buf, uint32_t len, uint32_t timeoutMs, uint32_t *outDone) {
	if (h == NULL || !h->ifaceOpen || h->iface == NULL || h->inPipeRef == 0) return -1;
	UInt32 sz = len;
	IOReturn kr = (*h->iface)->ReadPipeTO(h->iface, h->inPipeRef, buf, &sz, timeoutMs, timeoutMs);
	if (kr != kIOReturnSuccess) {
		if (kr == kIOUSBTransactionTimeout) {
			(*h->iface)->ClearPipeStallBothEnds(h->iface, h->inPipeRef);
		}
		return (int)kr;
	}
	*outDone = (uint32_t)sz;
	return 0;
}

static int sigo_usb_darwin_write_bulk(sigo_usb_darwin_handle_t *h, void *data, uint32_t len, uint32_t timeoutMs) {
	if (h == NULL || !h->ifaceOpen || h->iface == NULL || h->outPipeRef == 0) return -1;
	IOReturn kr = (*h->iface)->WritePipeTO(h->iface, h->outPipeRef, data, len, timeoutMs, timeoutMs);
	return (int)kr;
}

static int sigo_usb_darwin_control(sigo_usb_darwin_handle_t *h, uint8_t bmReqType, uint8_t bRequest, uint16_t wValue, uint16_t wIndex, void *data, uint16_t wLength, uint32_t timeoutMs, uint32_t *outDone) {
	if (h == NULL || h->iface == NULL) return -1;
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

	IOReturn kr = (*h->iface)->ControlRequestTO(h->iface, 0, &req);
	if (kr != kIOReturnSuccess && h->dev != NULL) {
		kr = (*h->dev)->DeviceRequestTO(h->dev, &req);
	}
	if (kr != kIOReturnSuccess) {
		return (int)kr;
	}
	if (outDone != NULL) {
		*outDone = req.wLenDone;
	}
	return 0;
}

static int sigo_usb_darwin_reset(sigo_usb_darwin_handle_t *h) {
	if (h == NULL || h->dev == NULL) return -1;
	return (int)(*h->dev)->ResetDevice(h->dev);
}

static void sigo_usb_darwin_close(sigo_usb_darwin_handle_t *h) {
	if (h == NULL) return;
	if (h->ifaceOpen && h->iface != NULL) {
		(*h->iface)->USBInterfaceClose(h->iface);
		(*h->iface)->Release(h->iface);
		h->iface = NULL;
		h->ifaceOpen = 0;
	}
	if (h->dev != NULL) {
		if (h->devOpen) {
			(*h->dev)->USBDeviceClose(h->dev);
		}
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
	"sync"
	"time"
	"unsafe"
)

const (
	darwinIOUSBTransactionTimeout = 0xE0004051
	darwinIOReturnAborted         = 0xE00002EB
	darwinIOReturnNoDevice        = 0xE00002C0
	darwinIOReturnNotResponding   = 0xE00002ED
)

func enumeratePlatformDevices(_ Filter) ([]DeviceInfo, error) {
	var rawArr *C.sigo_usb_darwin_info_t
	count := int(C.sigo_usb_darwin_list(&rawArr))
	if count <= 0 || rawArr == nil {
		return nil, nil
	}
	defer C.sigo_usb_darwin_free_list(rawArr, C.int(count))

	slice := unsafe.Slice(rawArr, count)
	var out []DeviceInfo
	for i := range slice {
		item := &slice[i]
		if item.cfgDesc == nil || item.cfgDescLen < 9 {
			continue
		}
		cfgBytes := C.GoBytes(unsafe.Pointer(item.cfgDesc), C.int(item.cfgDescLen))
		out = append(out, DeviceInfo{
			VID:          uint16(item.vid),
			PID:          uint16(item.pid),
			BCDDevice:    uint16(item.bcdDevice),
			Serial:       strings.TrimSpace(C.GoString(&item.serial[0])),
			Product:      strings.TrimSpace(C.GoString(&item.product[0])),
			Manufacturer: strings.TrimSpace(C.GoString(&item.manufacturer[0])),
			Path:         fmt.Sprintf("iokit:0x%08x", uint32(item.locationID)),
			Interfaces:   ParseConfigDescriptor(cfgBytes),
		})
	}
	return out, nil
}

type darwinHandle struct {
	mu     sync.RWMutex
	ptr    *C.sigo_usb_darwin_handle_t
	dev    DeviceInfo
	ifc    InterfaceInfo
	closed bool
}

func openPlatformDevice(dev DeviceInfo, interfaceNum uint8) (Handle, error) {
	var selected InterfaceInfo
	found := false
	for _, ifc := range dev.Interfaces {
		if ifc.Number == interfaceNum {
			selected = ifc
			found = true
			if ifc.HasBulkPair() {
				break
			}
		}
	}
	if !found {
		return nil, fmt.Errorf("USB device %s (%s) has no interface %d", dev.VIDPID(), dev.Path, interfaceNum)
	}

	var loc uint32
	if hexLoc, ok := strings.CutPrefix(dev.Path, "iokit:"); ok {
		if v, err := strconv.ParseUint(hexLoc, 0, 32); err == nil {
			loc = uint32(v)
		}
	}
	ptr := C.sigo_usb_darwin_open(C.uint16_t(dev.VID), C.uint16_t(dev.PID), C.uint32_t(loc), C.uint8_t(interfaceNum), C.uint8_t(selected.AltSetting))
	if ptr == nil {
		return nil, fmt.Errorf("opening IOKit USB interface %d on %s (%s) failed", interfaceNum, dev.VIDPID(), dev.Path)
	}
	return &darwinHandle{
		ptr: ptr,
		dev: dev,
		ifc: selected,
	}, nil
}

func (h *darwinHandle) Device() DeviceInfo       { return h.dev }
func (h *darwinHandle) Interface() InterfaceInfo { return h.ifc }

func mapDarwinRC(rc C.int) error {
	u := uint32(rc)
	switch u {
	case darwinIOUSBTransactionTimeout, darwinIOReturnAborted:
		return ErrTimeout
	case darwinIOReturnNoDevice, darwinIOReturnNotResponding, 0xFFFFFFFF:
		return fmt.Errorf("%w: IOReturn 0x%x", ErrDisconnected, u)
	default:
		return fmt.Errorf("IOKit USB error 0x%x", u)
	}
}

func (h *darwinHandle) BulkRead(buf []byte, timeout time.Duration) (int, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed || h.ptr == nil {
		return 0, ErrDisconnected
	}
	ms := C.uint32_t(100)
	if timeout > 0 {
		ms = C.uint32_t(max(timeout.Milliseconds(), 1))
	}
	var pinner runtime.Pinner
	pinner.Pin(&buf[0])
	defer pinner.Unpin()
	var done C.uint32_t
	rc := C.sigo_usb_darwin_read_bulk(h.ptr, unsafe.Pointer(&buf[0]), C.uint32_t(len(buf)), ms, &done)
	runtime.KeepAlive(buf)
	if rc != 0 {
		return 0, mapDarwinRC(rc)
	}
	return int(done), nil
}

func (h *darwinHandle) BulkWrite(data []byte, timeout time.Duration) (int, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed || h.ptr == nil {
		return 0, ErrDisconnected
	}
	ms := C.uint32_t(1000)
	if timeout > 0 {
		ms = C.uint32_t(max(timeout.Milliseconds(), 1))
	}
	var ptr unsafe.Pointer
	var pinner runtime.Pinner
	if len(data) > 0 {
		pinner.Pin(&data[0])
		defer pinner.Unpin()
		ptr = unsafe.Pointer(&data[0])
	}
	rc := C.sigo_usb_darwin_write_bulk(h.ptr, ptr, C.uint32_t(len(data)), ms)
	runtime.KeepAlive(data)
	if rc != 0 {
		return 0, mapDarwinRC(rc)
	}
	return len(data), nil
}

func (h *darwinHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed || h.ptr == nil {
		return 0, ErrDisconnected
	}
	ms := C.uint32_t(1000)
	if timeout > 0 {
		ms = C.uint32_t(max(timeout.Milliseconds(), 10))
	}
	var ptr unsafe.Pointer
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		ptr = unsafe.Pointer(&buf[0])
	}
	var done C.uint32_t
	rc := C.sigo_usb_darwin_control(h.ptr, C.uint8_t(bmRequestType), C.uint8_t(bRequest), C.uint16_t(wValue), C.uint16_t(wIndex), ptr, C.uint16_t(len(buf)), ms, &done)
	runtime.KeepAlive(buf)
	if rc != 0 {
		return 0, mapDarwinRC(rc)
	}
	return int(done), nil
}

func (h *darwinHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *darwinHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *darwinHandle) ResetDevice() error {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed || h.ptr == nil {
		return ErrDisconnected
	}
	rc := C.sigo_usb_darwin_reset(h.ptr)
	if rc != 0 {
		return mapDarwinRC(rc)
	}
	return nil
}

func (h *darwinHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	if h.ptr != nil {
		C.sigo_usb_darwin_close(h.ptr)
		h.ptr = nil
	}
	return nil
}
