package builder

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestTargetTags(t *testing.T) {
	for _, tc := range []struct {
		name         string
		user         []string
		noBootloader bool
		platform     []string
		numCores     int
		want         []string
		wantCores    int
	}{
		{
			name:     "single core",
			user:     []string{"enable_tls"},
			platform: []string{"stm32h7x7", "stm32h747xi_cm7", "hardfp"},
			numCores: 1,
			want:     []string{"baremetal", "enable_tls", "stm32h7x7", "stm32h747xi_cm7", "hardfp"},
		},
		{
			name:     "multi-core adds smp",
			platform: []string{"rp2040", "softfp"},
			numCores: 2,
			want:     []string{"baremetal", "rp2040", "softfp", "smp"},
		},
		{
			name:     "nosmp in target.yaml",
			user:     []string{"nosmp"},
			platform: []string{"rp2040", "softfp"},
			numCores: 2,
			want:     []string{"baremetal", "nosmp", "rp2040", "softfp"},
		},
		{
			name:      "NOSMP in any case",
			user:      []string{"NOSMP"},
			platform:  []string{"rp2040", "softfp"},
			numCores:  2,
			want:      []string{"baremetal", "NOSMP", "rp2040", "softfp"},
			wantCores: 1,
		},
		{
			name:     "smp on a single-core part",
			user:     []string{"smp"},
			platform: []string{"qemu"},
			numCores: 1,
			want:     []string{"baremetal", "smp", "qemu"},
		},
		{
			name:         "no bootloader, duplicates dropped",
			user:         []string{"baremetal", "rp2040"},
			noBootloader: true,
			platform:     []string{"rp2040"},
			numCores:     1,
			want:         []string{"baremetal", "rp2040", "no_bootloader"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, cores := targetTags(tc.user, tc.noBootloader, tc.platform, tc.numCores)
			if !slices.Equal(got, tc.want) {
				t.Errorf("tags = %v, want %v", got, tc.want)
			}
			wantCores := tc.wantCores
			if wantCores == 0 {
				switch {
				case slices.Contains(tc.want, "nosmp"):
					wantCores = 1
				case tc.numCores <= 1 && slices.Contains(tc.want, "smp"):
					wantCores = 2
				default:
					wantCores = tc.numCores
				}
			}
			if cores != wantCores {
				t.Errorf("cores = %d, want %d", cores, wantCores)
			}
		})
	}
}

// TestResolveActiveTarget runs against the chip checkout next to SIGOROOT
// (../chip), passed as the module directory.
func TestResolveActiveTarget(t *testing.T) {
	chip, err := filepath.Abs("../../chip")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(chip, "go.mod")); err != nil {
		t.Skip("no chip checkout at ../../chip")
	}
	env := Env{}

	rp, err := ResolveActiveTarget(chip, env, "RP2040", "hardfp", []string{"Extra"}, false)
	if err != nil {
		t.Fatal(err)
	}
	if rp.Float != "softfp" {
		t.Errorf("rp2040 float = %q, want softfp (no FPU)", rp.Float)
	}
	for _, want := range []string{"baremetal", "extra", "rp2040", "softfp", "smp"} {
		if !slices.Contains(rp.Tags, want) {
			t.Errorf("rp2040 tags %v lack %q", rp.Tags, want)
		}
	}
	if rp.Tags[0] != "baremetal" || rp.Tags[1] != "extra" {
		t.Errorf("rp2040 tags %v: want baremetal, then the user's tags", rp.Tags)
	}

	single, err := ResolveActiveTarget(chip, env, "rp2040", "softfp", []string{"nosmp"}, true)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(single.Tags, "smp") || !slices.Contains(single.Tags, "no_bootloader") || single.NumCores != 1 {
		t.Errorf("rp2040 nosmp: tags %v, cores %d; want no smp, no_bootloader, 1 core", single.Tags, single.NumCores)
	}

	h7, err := ResolveActiveTarget(chip, env, "stm32h747xi-cm7", "hardfp", nil, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"fpu", "hardfp", "stm32h747xi_cm7"} {
		if !slices.Contains(h7.Tags, want) {
			t.Errorf("stm32h747xi-cm7 tags %v lack %q", h7.Tags, want)
		}
	}

	if _, err := ResolveActiveTarget(chip, env, "no-such-cpu", "softfp", nil, false); err == nil {
		t.Error("unknown CPU: want an error")
	}
}
