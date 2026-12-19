package openocd

import (
	"slices"
	"testing"
)

func TestPlanSetsEspressifRTOS(t *testing.T) {
	for _, tc := range []struct {
		target string
		want   bool
	}{
		{"target/esp32s3.cfg", true},
		{"board/esp32c3-builtin.cfg", true},
		{"target/rp2040.cfg", false},
	} {
		s := New(Config{Binary: "openocd", TargetCfg: tc.target})
		step, err := s.PlanCommand(3333)
		if err != nil {
			t.Fatalf("%s: %v", tc.target, err)
		}
		i := slices.Index(step.Args, "set ESP_RTOS hwthread")
		if got := i >= 0; got != tc.want {
			t.Fatalf("%s: ESP_RTOS set = %v, want %v: %q", tc.target, got, tc.want, step.Args)
		}
		if tc.want && i > slices.Index(step.Args, tc.target) {
			t.Fatalf("%s: ESP_RTOS must come before the target config: %q", tc.target, step.Args)
		}
	}
}

func TestPlanSetsESPUSBJTAGSpeed(t *testing.T) {
	plan := func(cfg Config) []string {
		t.Helper()
		step, err := New(cfg).PlanCommand(3333)
		if err != nil {
			t.Fatal(err)
		}
		return step.Args
	}
	args := plan(Config{Binary: "openocd", InterfaceCfg: "interface/esp_usb_jtag.cfg", TargetCfg: "target/esp32s3.cfg"})
	if !slices.Contains(args, "adapter speed 40000") {
		t.Errorf("esp_usb_jtag without a speed: %q", args)
	}
	args = plan(Config{Binary: "openocd", InterfaceCfg: "interface/esp_usb_jtag.cfg", TargetCfg: "target/esp32s3.cfg", SpeedKHz: 1000, ExplicitSpeed: true})
	if !slices.Contains(args, "adapter speed 1000") || slices.Contains(args, "adapter speed 40000") {
		t.Errorf("esp_usb_jtag at 1000 kHz: %q", args)
	}
	args = plan(Config{Binary: "openocd", InterfaceCfg: "interface/cmsis-dap.cfg", TargetCfg: "target/rp2040.cfg"})
	if slices.ContainsFunc(args, func(a string) bool { return len(a) > 13 && a[:13] == "adapter speed" }) {
		t.Errorf("cmsis-dap got a speed: %q", args)
	}
}
