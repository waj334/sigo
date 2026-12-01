package main

import (
	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/version"
)

var sigoCmd = &cobra.Command{
	Use:     "sigoc",
	Version: version.Full(),
	Short:   "SiGo is a Go compiler and runtime for ARM Cortex-M embedded systems",
	Long:    "SiGo is a Go language compiler and runtime for bare-metal ARM Cortex-M microcontrollers (ARMv6-M, ARMv7-M, ARMv7E-M, and ARMv8-M).",
}

func init() {
	sigoCmd.AddCommand(buildCmd)
	sigoCmd.AddCommand(flashCmd)
	sigoCmd.AddCommand(testCmd)
	sigoCmd.AddCommand(sizeCmd)
	sigoCmd.AddCommand(targetsCmd)
	sigoCmd.AddCommand(gdbCmd)
	sigoCmd.AddCommand(envCmd)
	sigoCmd.AddCommand(doctorCmd)
	sigoCmd.AddCommand(cleanCmd)
	sigoCmd.AddCommand(rootCmd)
	sigoCmd.AddCommand(versionCmd)
}

func main() {
	sigoCmd.Execute()
}
