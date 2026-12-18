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
		i := slices.Index(step.Args, "set ESP_RTOS none")
		if got := i >= 0; got != tc.want {
			t.Fatalf("%s: ESP_RTOS set = %v, want %v: %q", tc.target, got, tc.want, step.Args)
		}
		if tc.want && i > slices.Index(step.Args, tc.target) {
			t.Fatalf("%s: ESP_RTOS must come before the target config: %q", tc.target, step.Args)
		}
	}
}
