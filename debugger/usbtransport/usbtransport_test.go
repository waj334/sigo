package usbtransport

import "testing"

func TestParseConfigDescriptorCompositeCDCAndGDB(t *testing.T) {
	// Composite Configuration Descriptor:
	//   - CDC Comm (iface 0, interrupt IN 0x81)
	//   - CDC Data (iface 1, bulk OUT 0x02, bulk IN 0x82)
	//   - SiGo GDB Vendor Bulk (iface 2, class 0xFF/0x53/0x47, strIdx 4, bulk OUT 0x03, bulk IN 0x83)
	cfg := []byte{
		// Configuration Descriptor (9)
		9, 0x02, 75 + 23, 0x00, 3, 1, 0, 0x80, 250,
		// IAD (8)
		8, 0x0B, 0, 2, 0x02, 0x02, 0x00, 0,
		// Interface 0: CDC Comm (9)
		9, 0x04, 0, 0, 1, 0x02, 0x02, 0x00, 0,
		// Endpoint 0x81 Interrupt IN (7)
		7, 0x05, 0x81, 0x03, 0x08, 0x00, 16,
		// Interface 1: CDC Data (9)
		9, 0x04, 1, 0, 2, 0x0A, 0x00, 0x00, 0,
		// Endpoint 0x02 Bulk OUT (7)
		7, 0x05, 0x02, 0x02, 0x40, 0x00, 0,
		// Endpoint 0x82 Bulk IN (7)
		7, 0x05, 0x82, 0x02, 0x40, 0x00, 0,
		// Interface 2: SiGo GDB Vendor Bulk (9)
		9, 0x04, 2, 0, 2, 0xFF, 0x53, 0x47, 4,
		// Endpoint 0x03 Bulk OUT 512B (7)
		7, 0x05, 0x03, 0x02, 0x00, 0x02, 0,
		// Endpoint 0x83 Bulk IN 512B (7)
		7, 0x05, 0x83, 0x02, 0x00, 0x02, 0,
	}

	ifaces := ParseConfigDescriptor(cfg)
	if len(ifaces) != 3 {
		t.Fatalf("len(ifaces) = %d, want 3", len(ifaces))
	}

	if ifaces[0].HasBulkPair() {
		t.Fatalf("iface 0 (CDC Comm) unexpectedly reported HasBulkPair")
	}
	if !ifaces[1].HasBulkPair() || ifaces[1].BulkOut != 0x02 || ifaces[1].BulkIn != 0x82 {
		t.Fatalf("iface 1 (CDC Data) = %+v", ifaces[1])
	}

	gdbIf := ifaces[2]
	if !gdbIf.HasBulkPair() || gdbIf.Number != 2 || gdbIf.Class != 0xFF || gdbIf.SubClass != 0x53 || gdbIf.Protocol != 0x47 {
		t.Fatalf("iface 2 (SiGo GDB) = %+v", gdbIf)
	}
	if gdbIf.BulkOut != 0x03 || gdbIf.BulkIn != 0x83 || gdbIf.MaxPacketIn != 512 || gdbIf.MaxPacketOut != 512 {
		t.Fatalf("iface 2 endpoints = %+v", gdbIf)
	}

	f := Filter{
		InterfaceClass:    Uint8Ptr(0xFF),
		InterfaceSubClass: Uint8Ptr(0x53),
		InterfaceProtocol: Uint8Ptr(0x47),
		RequireBulkPair:   true,
	}
	dev := DeviceInfo{VID: 0x0483, PID: 0x5740, Serial: "ABC123", Interfaces: ifaces}
	matched, ok := f.MatchDevice(dev)
	if !ok || matched.Number != 2 {
		t.Fatalf("MatchDevice = (%+v, %v), want interface 2", matched, ok)
	}
}

func TestDecodeUTF16LEStringDescriptor(t *testing.T) {
	// "SiGo GDB" (8 UTF-16LE code units -> bLength = 18)
	desc := []byte{
		18, 0x03,
		'S', 0, 'i', 0, 'G', 0, 'o', 0, ' ', 0, 'G', 0, 'D', 0, 'B', 0,
	}
	if got := DecodeUTF16LEStringDescriptor(desc); got != "SiGo GDB" {
		t.Fatalf("DecodeUTF16LEStringDescriptor = %q, want %q", got, "SiGo GDB")
	}
}
