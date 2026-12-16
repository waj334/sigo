package programmer

import (
	"bytes"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestHalfKayBlocks(t *testing.T) {
	model := teensyModel{name: "test", flashBase: 0x60000000, codeSize: 8 * 1024, blockSize: 1024}
	boot := bytes.Repeat([]byte{0xA5}, 100)
	app := []byte{1, 2, 3}
	blocks, err := halfKayBlocks(model, []elfimg.Segment{
		{Addr: 0x60000000 + 4*1024, Data: app}, // block 4
		{Addr: 0x60000000, Data: boot},         // block 0
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(blocks) != 2 || blocks[0].offset != 0 || blocks[1].offset != 4*1024 {
		t.Fatalf("blocks at %v, want offsets 0 and 4096 (blank blocks skipped)", offsets(blocks))
	}
	if !bytes.Equal(blocks[0].data[:100], boot) || blocks[0].data[100] != 0xFF {
		t.Fatal("block 0 should hold the boot data, padded with 0xFF")
	}
	if !bytes.Equal(blocks[1].data[:3], app) || len(blocks[1].data) != 1024 {
		t.Fatal("block 4 should hold the app data in a full block")
	}

	if _, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x60000000 + 8*1024 - 1, Data: []byte{1, 2}}}); err == nil {
		t.Fatal("a segment past codeSize must be rejected")
	}
	if _, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x20000000, Data: []byte{1}}}); err == nil {
		t.Fatal("a segment below the flash base must be rejected")
	}
}

func TestHalfKayFirstBlockAlwaysWritten(t *testing.T) {
	model := teensyModel{name: "test", flashBase: 0x60000000, codeSize: 4096, blockSize: 1024}
	blocks, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x60000400, Data: []byte{7}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(blocks) != 2 || blocks[0].offset != 0 {
		t.Fatalf("blocks at %v; the blank first block must still be written to start the erase", offsets(blocks))
	}
}

func TestHalfKayReport(t *testing.T) {
	model := teensyModel{blockSize: 1024}
	r := halfKayReport(model, 0x123456, []byte{9})
	if len(r) != 1088 || r[0] != 0x56 || r[1] != 0x34 || r[2] != 0x12 || r[3] != 0 || r[64] != 9 {
		t.Fatalf("report header % x, data[0] %x, len %d", r[:4], r[64], len(r))
	}
	reboot := halfKayReport(model, halfKayRebootAddr, nil)
	if reboot[0] != 0xFF || reboot[1] != 0xFF || reboot[2] != 0xFF {
		t.Fatal("reboot report must start with 0xFFFFFF")
	}
}

func TestHalfKayHostDiscoveryHelpers(t *testing.T) {
	if !isTeensyUSBInstanceID(`USB\VID_16C0&PID_048B&MI_00\7&2A3B4C5D&0&0000`) {
		t.Fatal("expected PJRC Dual Serial Windows instance ID to match")
	}
	if isTeensyUSBInstanceID(`USB\VID_303A&PID_1001\123456`) {
		t.Fatal("non-PJRC Windows instance ID must not match")
	}

	const sampleIOReg = `
+-o Espressif USB JTAG  <class IOUSBHostDevice, id 0x100000910, registered, matched, active, busy 0 (2 ms), retain 15>
  | {
  |   "idVendor" = 12346
  |   "idProduct" = 4097
  | }
  | +-o IOUSBHostInterface@0  <class IOUSBHostInterface, id 0x100000915>
  |   +-o AppleUSBACMData  <class AppleUSBACMData, id 0x100000918>
  |     +-o IOModemSerialStreamSync  <class IOModemSerialStreamSync, id 0x10000091a>
  |       +-o IOSerialBSDClient  <class IOSerialBSDClient, id 0x10000091b>
  |         {
  |           "IOCalloutDevice" = "/dev/cu.usbmodem1101"
  |         }
+-o Teensy 4.1 Dual Serial@02400000  <class IOUSBHostDevice, id 0x100000a20, registered, matched, active, busy 0 (4 ms), retain 22>
  | {
  |   "idProduct" = 1163
  |   "idVendor" = 5824
  | }
  | +-o stdio@0  <class IOUSBHostInterface, id 0x100000a26>
  |   +-o AppleUSBACMData  <class AppleUSBACMData, id 0x100000a29>
  |     +-o IOModemSerialStreamSync  <class IOModemSerialStreamSync, id 0x100000a2b>
  |       +-o IOSerialBSDClient  <class IOSerialBSDClient, id 0x100000a2c>
  |         {
  |           "IOCalloutDevice" = "/dev/cu.usbmodem14203"
  |         }
  | +-o debug@2  <class IOUSBHostInterface, id 0x100000a30>
  |   +-o AppleUSBACMData  <class AppleUSBACMData, id 0x100000a33>
  |     +-o IOModemSerialStreamSync  <class IOModemSerialStreamSync, id 0x100000a35>
  |       +-o IOSerialBSDClient  <class IOSerialBSDClient, id 0x100000a36>
  |         {
  |           "IOCalloutDevice" = "/dev/cu.usbmodem14201"
  |         }
+-o FT232R USB UART@02500000  <class IOUSBHostDevice, id 0x100000b10>
  | {
  |   "idVendor" = 1027
  | }
  | +-o IOSerialBSDClient  <class IOSerialBSDClient, id 0x100000b19>
  |   {
  |     "IOCalloutDevice" = "/dev/cu.usbserial-A50285BI"
  |   }
`
	if got := parseDarwinTeensySerialPort(sampleIOReg); got != "/dev/cu.usbmodem14201" {
		t.Fatalf("parseDarwinTeensySerialPort = %q, want /dev/cu.usbmodem14201", got)
	}
}

func offsets(blocks []halfKayBlock) []int {
	var o []int
	for _, b := range blocks {
		o = append(o, b.offset)
	}
	return o
}
