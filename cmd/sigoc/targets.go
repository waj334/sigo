package main

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

var (
	targetsJSON bool

	targetsCmd = &cobra.Command{
		Use:   "targets [filter]",
		Short: "List supported target CPUs, architectures, memory sizes, and packages",
		Long: `Discover and list supported target CPUs defined in chip/project TableGen files.

Pass an optional substring filter (e.g. 'sigoc targets stm32' or 'sigoc targets qemu')
to narrow the list.`,
		Args: cobra.MaximumNArgs(1),
		Run: func(cmd *cobra.Command, args []string) {
			env, err := builder.Environment()
			if err != nil {
				fmt.Fprintf(os.Stderr, "Toolchain error: %v\n", err)
				os.Exit(1)
			}
			var modDir string
			if cwd, cErr := os.Getwd(); cErr == nil {
				if found, mErr := findModuleRoot(cwd); mErr == nil {
					modDir = found
				}
			}
			filter := ""
			if len(args) == 1 {
				filter = args[0]
			}
			targets, err := builder.DiscoverTargets(modDir, env, filter)
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error discovering targets: %v\n", err)
				os.Exit(1)
			}

			if targetsJSON {
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(targets)
				return
			}

			if tuiEnabled() {
				fmt.Println(tui.RenderTargetsTable(toTargetItems(targets), filter, tui.TerminalWidth()))
				return
			}

			if len(targets) == 0 {
				if filter != "" {
					fmt.Printf("No targets matched filter %q.\n", filter)
				} else {
					fmt.Println("No target definitions found (import pkg.si-go.dev/chip or set SIGO_CHIP_DIR).")
				}
				return
			}

			fmt.Printf("%-14s %-11s %-16s %-14s %9s %9s  %s\n",
				"CPU", "SERIES", "CORE", "FPU", "FLASH", "RAM", "PACKAGE")
			for _, t := range targets {
				flashStr := "-"
				if t.FlashBytes > 0 {
					flashStr = elfimg.FormatBytes(t.FlashBytes)
				}
				ramStr := "-"
				if t.RAMBytes > 0 {
					ramStr = elfimg.FormatBytes(t.RAMBytes)
				}
				coreStr := t.Core
				if t.NumCores > 1 {
					coreStr = fmt.Sprintf("%dx %s", t.NumCores, t.Core)
				}
				fmt.Printf("%-14s %-11s %-16s %-14s %9s %9s  %s\n",
					t.CPU, t.Series, coreStr, t.FPU, flashStr, ramStr, t.Package)
			}
		},
	}
)

func init() {
	targetsCmd.Flags().BoolVar(&targetsJSON, "json", false, "output discovered targets as JSON")
}
