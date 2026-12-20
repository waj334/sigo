package jlink

import (
	"bytes"
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

func TestJLinkPlanCommandStagesFLMAndTrimsSerial(t *testing.T) {
	tmp := t.TempDir()
	fakeFLM := filepath.Join(tmp, "ext_qspi.flm")
	if err := os.WriteFile(fakeFLM, []byte("FAKE_FLM"), 0o644); err != nil {
		t.Fatal(err)
	}

	sp := New(Config{
		Binary:    "/usr/bin/JLinkGDBServerCLExe",
		Target:    &elfimg.TargetMetadata{CPU: "stm32h750vb", CPUType: "cortex-m7", Flash: elfimg.FlashSpec{JLinkDevice: "STM32H750VB"}},
		Interface: "swd",
		SpeedKHz:  8000,
		Probe:     "000602001721",
		WorkDir:   tmp,
		Loaders: []flm.Loader{
			{
				Name:          "W25Q64_QSPI",
				Path:          fakeFLM,
				BaseAddr:      0x90000000,
				Size:          0x00800000,
				AlwaysPresent: true,
			},
		},
	})

	step, err := sp.PlanCommand(45678)
	if err != nil {
		t.Fatalf("PlanCommand failed: %v", err)
	}

	cmdStr := step.String()
	for _, want := range []string{
		"-JLinkDevicesXMLPath",
		"jlink-devices/",
		"-select USB=602001721",
		"-device STM32H750VB",
		"-if SWD",
		"-speed 8000",
		"-port 45678",
		"-noir",
		"-nogui",
		// Without it, J-Link leaves the target halted when GDB detaches.
		"-nohalt",
	} {
		if !strings.Contains(cmdStr, want) {
			t.Fatalf("PlanCommand missing %q:\n%s", want, cmdStr)
		}
	}

	xmlBytes, err := os.ReadFile(filepath.Join(tmp, "jlink-devices", "JLinkDevices.xml"))
	if err != nil {
		t.Fatalf("reading staged JLinkDevices.xml: %v", err)
	}
	if !strings.Contains(string(xmlBytes), `Loader="ext_qspi.FLM"`) || !strings.Contains(string(xmlBytes), `BaseAddr="0x90000000"`) {
		t.Fatalf("unexpected staged JLinkDevices.xml:\n%s", string(xmlBytes))
	}
}

func TestStreamAuxTCP(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	go func() {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		_, _ = c.Write([]byte("hello from RTT\n"))
		_ = c.Close()
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	done := make(chan error)
	var out bytes.Buffer
	streamAuxTCP(ctx, ln.Addr().String(), &out, done)

	if out.String() != "hello from RTT\n" {
		t.Fatalf("RTT output = %q, want %q", out.String(), "hello from RTT\n")
	}
}
