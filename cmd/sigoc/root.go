package main

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/goroot"
	"pkg.si-go.dev/sigo/internal/version"
)

var (
	sigoRoot    string
	goRoot      string
	rootDir     string
	rootIfStale bool
	rootJSON    bool

	rootCmd = &cobra.Command{
		Use:   "root",
		Short: "Create a root runtime directory",
		Long: `Create a directory containing the SiGo runtime, merged over the host Go
standard library, for language support in IDEs: point the IDE's Go SDK (GOROOT)
at it.

The directory records what it was built from in ` + goroot.StampFile + `. With --if-stale,
an up-to-date directory is left alone.`,
		Run: func(cmd *cobra.Command, args []string) {
			fail := func(err error) {
				if rootJSON {
					writeJSONError(err)
				} else {
					fmt.Fprintf(os.Stderr, "Error: %v\n", err)
				}
				os.Exit(1)
			}

			env, err := builder.Environment()
			if err != nil {
				fail(fmt.Errorf("toolchain error: %w", err))
			}
			sRoot, gRoot, dir := resolveRootPaths(env)

			status := ""
			if rootIfStale {
				s, _, cErr := goroot.CheckStamp(dir, sRoot, gRoot, version.Short())
				if cErr != nil {
					fail(cErr)
				}
				status = s
			}
			result := rootResult{Root: dir, SigoRoot: sRoot, GoRoot: gRoot}
			if status == goroot.StatusOK {
				result.Action = "unchanged"
				if st, rErr := goroot.ReadStamp(dir); rErr == nil {
					result.Stamp = &st
				}
			} else {
				st, sErr := goroot.StageStamped(dir, sRoot, gRoot, version.Short())
				if sErr != nil {
					fail(fmt.Errorf("staging %s: %w", dir, sErr))
				}
				result.Action = "staged"
				result.Stamp = &st
			}

			if rootJSON {
				writeJSON(result)
				return
			}
			fmt.Printf("SIGOROOT: %s\nGOROOT:   %s\n", sRoot, gRoot)
			if result.Action == "unchanged" {
				fmt.Printf("%s is up to date\n", dir)
				return
			}
			fmt.Printf("Staged %s (%s)\n", dir, result.Stamp.Mode)
			if result.Stamp.Mode != goroot.ModeSymlink {
				fmt.Fprintf(os.Stderr, "note: symlinks are not available, so files were %s; run 'sigoc root' again after editing SIGOROOT/src\n",
					map[string]string{goroot.ModeHardlink: "hardlinked", goroot.ModeCopy: "copied"}[result.Stamp.Mode])
			}
		},
	}
)

// rootResult is what 'sigoc root --json' prints.
type rootResult struct {
	Root     string `json:"root"`
	SigoRoot string `json:"sigoRoot"`
	GoRoot   string `json:"goRoot"`
	// Action is staged or unchanged (--if-stale, up to date).
	Action string        `json:"action"`
	Stamp  *goroot.Stamp `json:"stamp,omitempty"`
}

func init() {
	rootCmd.Flags().StringVarP(&sigoRoot, "sigoRoot", "s", "", "SiGo root directory to merge (default: $SIGOROOT)")
	rootCmd.Flags().StringVarP(&goRoot, "goRoot", "g", "", "Go root directory to merge (default: $GOROOT)")
	rootCmd.Flags().StringVarP(&rootDir, "dir", "o", "", "Resulting directory (default: $SIGOROOT/root)")
	rootCmd.Flags().BoolVar(&rootIfStale, "if-stale", false, "stage only when the directory is missing or out of date")
	rootCmd.Flags().BoolVar(&rootJSON, "json", false, "print the result as JSON")
}

// resolveRootPaths returns the SiGo root, host GOROOT and staged directory
// for 'sigoc root', from its flags or the environment.
func resolveRootPaths(env builder.Env) (sRoot, gRoot, dir string) {
	sRoot, gRoot, dir = sigoRoot, goRoot, rootDir
	if sRoot == "" {
		sRoot = env.Value("SIGOROOT")
	}
	if gRoot == "" {
		gRoot = env.Value("GOROOT")
	}
	if dir == "" {
		dir = defaultSDKRoot(sRoot)
	}
	if abs, err := filepath.Abs(dir); err == nil {
		dir = abs
	}
	return sRoot, gRoot, dir
}

// defaultSDKRoot is where 'sigoc root' stages the IDE's Go SDK by default.
func defaultSDKRoot(sigoRoot string) string {
	return filepath.Join(sigoRoot, "root")
}
