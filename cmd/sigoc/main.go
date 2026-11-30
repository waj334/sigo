package main

import (
	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/version"
)

var sigoCmd = &cobra.Command{
	Use:     "sigoc",
	Version: version.Full(),
	Short:   "Sigo is an implementation of the Go language compiler for embedded systems!",
	Long: `Sigo is an implementation of the Go language compiler and Go runtime for embedded systems based on the AVR, 
				ARM Cortex-M, Xtensa or RISCV MCU architectures!`,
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
