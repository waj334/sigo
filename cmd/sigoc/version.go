package main

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/version"
)

var (
	versionShort bool
	versionJSON  bool

	versionCmd = &cobra.Command{
		Use:   "version",
		Short: "Print the SiGo compiler version",
		Long:  "Print the SiGo compiler version, commit revision, maximum supported Go language version, build timestamp, and host platform.",
		Run: func(cmd *cobra.Command, args []string) {
			if versionJSON {
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(version.Resolve())
				return
			}
			if versionShort {
				fmt.Println(version.Short())
				return
			}
			fmt.Printf("sigoc version %s\n", version.Full())
		},
	}
)

func init() {
	versionCmd.Flags().BoolVar(&versionShort, "short", false, "print compact version string only")
	versionCmd.Flags().BoolVar(&versionJSON, "json", false, "print version metadata as JSON")
}
