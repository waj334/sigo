package main

import (
	"context"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/debugger/cmsisdap"
	"pkg.si-go.dev/sigo/programmer"
)

var (
	devicesJSON bool

	devicesCmd = &cobra.Command{
		Use:   "devices",
		Short: "List attached boards, serial ports, bootloaders and debug probes",
		Long: `List attached UF2 volumes, HalfKay and DFU bootloaders, USB serial ports and
debug probes (J-Link, ST-LINK, CMSIS-DAP), each with the flash programmers and
'sigoc gdb' backends that may use it. Pass a device's id to --device-id or
--probe.`,
		Args: cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			env, err := builder.Environment()
			if err != nil {
				if devicesJSON {
					writeJSONError(fmt.Errorf("toolchain error: %w", err))
				} else {
					fmt.Fprintf(os.Stderr, "Toolchain error: %v\n", err)
				}
				os.Exit(1)
			}
			devices := listDevices(context.Background(), env)
			if devicesJSON {
				writeJSON(struct {
					Devices []programmer.ConnectedDevice `json:"devices"`
				}{devices})
				return
			}
			if len(devices) == 0 {
				fmt.Println("No devices found.")
				return
			}
			w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "KIND\tID\tPORT\tUSB\tPRODUCT\tPROGRAMMERS\tDEBUG")
			for _, d := range devices {
				usb := d.VID
				if d.VID != "" && d.PID != "" {
					usb = d.VID + ":" + d.PID
				}
				fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", d.Kind, d.ID, d.Port, usb, d.Product,
					dashIfEmpty(strings.Join(d.Programmers, ",")), dashIfEmpty(strings.Join(d.DebugBackends, ",")))
			}
			_ = w.Flush()
		},
	}
)

func init() {
	devicesCmd.Flags().BoolVar(&devicesJSON, "json", false, "print the devices as JSON")
	sigoCmd.AddCommand(devicesCmd)
}

// listDevices lists the attached devices, adding the CMSIS-DAP probes the
// programmer package can't see.
func listDevices(ctx context.Context, env builder.Env) []programmer.ConnectedDevice {
	devices := programmer.ListConnectedDevices(ctx, env)
	probes, _ := cmsisdap.ListProbes()
	for _, p := range probes {
		d := programmer.ConnectedDevice{
			ID:      p.ID,
			Port:    p.ID,
			VID:     fmt.Sprintf("%04x", p.VID),
			PID:     fmt.Sprintf("%04x", p.PID),
			Serial:  p.Serial,
			Product: p.Product,
			Kind:    "probe",
		}
		d.Programmers, d.DebugBackends = programmer.DeviceUsers(programmer.CandidateDevice{Kind: "probe", VID: d.VID, PID: d.PID})
		if p.VID == 0x1366 {
			// A J-Link in CMSIS-DAP mode.
			d.DebugBackends = []string{"cmsis-dap", "probe-rs", "openocd"}
		}

		merged := false
		for i := range devices {
			other := &devices[i]
			if p.Serial == "" || !strings.EqualFold(other.Serial, p.Serial) {
				continue
			}
			switch other.Kind {
			case "probe":
				// Already listed (a J-Link or ST-LINK): it speaks CMSIS-DAP too.
				if !containsString(other.DebugBackends, "cmsis-dap") {
					other.DebugBackends = append(other.DebugBackends, "cmsis-dap")
				}
				merged = true
			case "serial":
				// The probe's own serial port (VCP), not a board: a console only.
				other.Programmers, other.DebugBackends = nil, nil
				if other.Product == "" {
					other.Product = p.Product + " (serial port)"
				}
			}
		}
		if !merged {
			devices = append(devices, d)
		}
	}
	for i := range devices {
		if devices[i].Programmers == nil {
			devices[i].Programmers = []string{}
		}
		if devices[i].DebugBackends == nil {
			devices[i].DebugBackends = []string{}
		}
	}
	return devices
}

func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func dashIfEmpty(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
