package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/programmer"
)

var (
	schemaCmd = &cobra.Command{
		Use:   "schema",
		Short: "Print JSON Schemas for SiGo's configuration files",
	}

	schemaTargetCmd = &cobra.Command{
		Use:   "target",
		Short: "Print the JSON Schema for target.yaml",
		Long: `Print a JSON Schema (draft-07) for target.yaml, for editor completion and
validation. The CPUs visible from the current module are offered as examples
for 'cpu'.`,
		Args: cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			runJSON(func() (any, error) {
				env, err := builder.Environment()
				if err != nil {
					return nil, fmt.Errorf("toolchain error: %w", err)
				}
				var modDir string
				if cwd, cErr := os.Getwd(); cErr == nil {
					modDir, _ = findModuleRoot(cwd)
				}
				var cpus []string
				if targets, dErr := builder.DiscoverTargets(modDir, env, ""); dErr == nil {
					seen := map[string]bool{}
					for _, t := range targets {
						if !seen[t.CPU] {
							seen[t.CPU] = true
							cpus = append(cpus, t.CPU)
						}
					}
				}
				return programmer.TargetSchema(cpus), nil
			})
		},
	}
)

func init() {
	schemaTargetCmd.Flags().Bool("json", true, "print JSON (always on)")
	schemaCmd.AddCommand(schemaTargetCmd)
	sigoCmd.AddCommand(schemaCmd)
}
