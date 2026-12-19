package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/version"
)

var sigoCmd = &cobra.Command{
	Use:     "sigoc",
	Version: version.Full(),
	Short:   "SiGo is a Go compiler and runtime for ARM Cortex-M embedded systems",
	Long:    "SiGo is a Go language compiler and runtime for bare-metal ARM Cortex-M microcontrollers (ARMv6-M, ARMv7-M, ARMv7E-M, and ARMv8-M).",
	RunE: func(cmd *cobra.Command, args []string) error {
		if tuiEnabled() {
			if err := runInteractiveTUI("."); err != nil {
				fmt.Fprintf(os.Stderr, "TUI error: %v\n", err)
				os.Exit(1)
			}
			return nil
		}
		return cmd.Help()
	},
}

func init() {
	sigoCmd.PersistentFlags().BoolVar(&noTUIFlag, "no-tui", false, "disable animated/interactive terminal UI")

	sigoCmd.AddCommand(tuiCmd)
	sigoCmd.AddCommand(buildCmd)
	sigoCmd.AddCommand(combineCmd)
	sigoCmd.AddCommand(flashCmd)
	sigoCmd.AddCommand(testCmd)
	sigoCmd.AddCommand(sizeCmd)
	sigoCmd.AddCommand(targetsCmd)
	sigoCmd.AddCommand(boardsCmd)
	sigoCmd.AddCommand(gdbCmd)
	sigoCmd.AddCommand(envCmd)
	sigoCmd.AddCommand(doctorCmd)
	sigoCmd.AddCommand(cleanCmd)
	sigoCmd.AddCommand(rootCmd)
	sigoCmd.AddCommand(versionCmd)
}

func main() {
	if err := sigoCmd.Execute(); err != nil {
		os.Exit(1)
	}
}
