package elfimg

import (
	"bytes"
	"crypto/md5"
	"crypto/sha256"
	"encoding/binary"
	"testing"
)

func espEntry(typ, sub byte, off, size uint32, label string) []byte {
	e := make([]byte, 32)
	binary.LittleEndian.PutUint16(e, espPartMagic)
	e[2], e[3] = typ, sub
	binary.LittleEndian.PutUint32(e[4:], off)
	binary.LittleEndian.PutUint32(e[8:], size)
	copy(e[12:28], label)
	return e
}

// The ESP32-C3-DevKitM-1 v1.6 factory layout: no factory partition, so the
// bootloader boots ota_0 when otadata is blank.
func TestESPPartitionTableDevKitM1(t *testing.T) {
	var table []byte
	table = append(table, espEntry(1, 0x02, 0x10000, 0x6000, "nvs")...)
	table = append(table, espEntry(1, 0x00, 0x16000, 0x2000, "otadata")...)
	table = append(table, espEntry(1, 0x01, 0x18000, 0x1000, "phy_init")...)
	table = append(table, espEntry(0, 0x10, 0x20000, 0x190000, "ota_0")...)
	table = append(table, espEntry(0, 0x11, 0x1B0000, 0x190000, "ota_1")...)
	md5 := make([]byte, 32)
	binary.LittleEndian.PutUint16(md5, espPartMD5Magic)
	table = append(table, md5...)
	for len(table) < ESPPartitionTableSize {
		table = append(table, 0xFF)
	}

	parts, err := ParseESPPartitionTable(table)
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 5 {
		t.Fatalf("got %d partitions, want 5", len(parts))
	}
	app, ok := ESPBootApp(parts)
	if !ok || app.Label != "ota_0" || app.Offset != 0x20000 {
		t.Fatalf("boot app = %+v, want ota_0 at 0x20000", app)
	}
	ota, ok := ESPOTAData(parts)
	if !ok || ota.Offset != 0x16000 || ota.Size != 0x2000 {
		t.Fatalf("otadata = %+v, want 0x16000+0x2000", ota)
	}

	// A factory app wins over ota_0.
	parts = append(parts, ESPPartition{Type: 0, Subtype: 0, Offset: 0x300000, Size: 0x100000, Label: "factory"})
	if app, _ := ESPBootApp(parts); app.Label != "factory" {
		t.Fatalf("boot app = %s, want factory", app.Label)
	}
}

func TestESPPartitionTableBlank(t *testing.T) {
	blank := make([]byte, ESPPartitionTableSize)
	for i := range blank {
		blank[i] = 0xFF
	}
	if _, err := ParseESPPartitionTable(blank); err == nil {
		t.Fatal("blank table parsed without error")
	}
}

func TestEncodeDefaultESPPartitions(t *testing.T) {
	want := DefaultESPPartitions(4 << 20)
	raw, err := EncodeESPPartitionTable(want)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != ESPPartitionTableSize {
		t.Fatalf("encoded len = %#x, want %#x", len(raw), ESPPartitionTableSize)
	}
	md5Off := len(want) * 32
	if got := binary.LittleEndian.Uint16(raw[md5Off:]); got != espPartMD5Magic {
		t.Fatalf("MD5 magic = %#x, want %#x", got, espPartMD5Magic)
	}
	for i := 2; i < 16; i++ {
		if raw[md5Off+i] != 0xFF {
			t.Fatalf("MD5 filler[%d] = %#x, want 0xFF", i, raw[md5Off+i])
		}
	}
	sum := md5.Sum(raw[:md5Off])
	if string(raw[md5Off+16:md5Off+32]) != string(sum[:]) {
		t.Fatal("MD5 digest mismatch")
	}

	got, err := ParseESPPartitionTable(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("decoded %d partitions, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("partition[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
	app, ok := ESPBootApp(got)
	if !ok || app.Label != "factory" || app.Offset != 0x10000 || app.Size != 0x300000 {
		t.Fatalf("boot app = %+v, want factory at 0x10000+0x300000", app)
	}
}

func TestESPBootloaderPatch(t *testing.T) {
	opts := ESP32C3ImageOptions
	opts.FlashSize = ESPFlashSizeCode(4 << 20)
	opts.FlashFreq = 0xF // 80 MHz
	off, img, err := ESPBootloader("esp32c3", opts)
	if err != nil {
		t.Fatal(err)
	}
	if off != 0 {
		t.Fatalf("offset = %#x, want 0", off)
	}
	if img[0] != espImageMagic || img[2] != opts.FlashMode || img[3] != 0x2F {
		t.Fatalf("patched header = %x, want magic 0xe9 mode %d size/freq 0x2f", img[:4], opts.FlashMode)
	}
	if img[23] != 1 {
		t.Fatalf("hash_appended = %d, want 1", img[23])
	}
	wantSum := sha256.Sum256(img[:len(img)-32])
	if string(img[len(img)-32:]) != string(wantSum[:]) {
		t.Fatal("bootloader SHA-256 mismatch after header patch")
	}
}

func TestESPAppTargetKeepsFactory(t *testing.T) {
	// The Arduino Nano ESP32's factory layout: recovery firmware in a
	// factory partition at the end of flash, two OTA slots.
	parts := []ESPPartition{
		{Type: ESPPartTypeData, Subtype: ESPPartSubtypeNVS, Offset: 0x9000, Size: 0x5000, Label: "nvs"},
		{Type: ESPPartTypeData, Subtype: ESPPartSubtypeOTAData, Offset: 0xE000, Size: 0x2000, Label: "otadata"},
		{Type: ESPPartTypeApp, Subtype: ESPPartSubtypeOTA0, Offset: 0x10000, Size: 0x300000, Label: "app0"},
		{Type: ESPPartTypeApp, Subtype: ESPPartSubtypeOTA0 + 1, Offset: 0x310000, Size: 0x300000, Label: "app1"},
		{Type: ESPPartTypeApp, Subtype: ESPPartSubtypeFactory, Offset: 0xF70000, Size: 0x80000, Label: "factory"},
	}
	app, selectOTA, ok := ESPAppTarget(parts)
	if !ok || app.Label != "app0" || !selectOTA {
		t.Fatalf("ESPAppTarget = %+v, %v, %v; want app0 with otadata select", app, selectOTA, ok)
	}

	// Without otadata the factory app is the only one the bootloader boots.
	app, selectOTA, ok = ESPAppTarget([]ESPPartition{parts[0], parts[2], parts[4]})
	if !ok || app.Label != "factory" || selectOTA {
		t.Fatalf("ESPAppTarget without otadata = %+v, %v, %v; want factory", app, selectOTA, ok)
	}
}

func TestESPOTADataSelectingOTA0(t *testing.T) {
	img := ESPOTADataSelectingOTA0(0x2000)
	if len(img) != 0x2000 {
		t.Fatalf("len = %#x", len(img))
	}
	// The entry the Arduino Nano ESP32 shipped with: seq 1, state and
	// label erased, CRC 0x4743989A.
	want := []byte{0x01, 0, 0, 0}
	want = append(want, bytes.Repeat([]byte{0xFF}, 24)...)
	want = append(want, 0x9A, 0x98, 0x43, 0x47)
	if !bytes.Equal(img[:32], want) {
		t.Fatalf("entry = % x\nwant    % x", img[:32], want)
	}
	for i, b := range img[32:] {
		if b != 0xFF {
			t.Fatalf("byte %#x = %#x, want erased", 32+i, b)
		}
	}
}
