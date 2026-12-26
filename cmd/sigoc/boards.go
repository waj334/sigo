package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
)

var (
	boardsJSON    bool
	boardsOffline bool
	boardsCmd     = &cobra.Command{
		Use:   "boards [filter]",
		Short: "List the boards with a board support package, and their CPUs",
		Long: `List the board support packages of pkg.si-go.dev/board: each board's
package, name, the target CPUs it builds for (the usual one first), its
user LED and its usual programmer.

The board module is found as the chip module is: the current module's
requirements, replacements and workspace, SIGO_BOARD_DIR, a checkout
beside SIGOROOT, or the module cache (automatically downloading the
compatible pinned version into GOMODCACHE unless --offline or
SIGO_OFFLINE=1 is set). Pass an optional substring filter (e.g.
'sigoc boards pico' or 'sigoc boards rp2350') to narrow the list.`,
		Args: cobra.MaximumNArgs(1),
		Run: func(cmd *cobra.Command, args []string) {
			env, err := builder.Environment()
			if err != nil {
				fmt.Fprintf(os.Stderr, "Toolchain error: %v\n", err)
				os.Exit(1)
			}
			if boardsOffline {
				env["SIGO_OFFLINE"] = "1"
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
			boards, err := builder.DiscoverBoards(modDir, env, filter)
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error discovering boards: %v\n", err)
				os.Exit(1)
			}
			if boardsJSON {
				if boards == nil {
					boards = []builder.BoardSummary{}
				}
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(boards)
				return
			}
			if len(boards) == 0 {
				if filter != "" {
					fmt.Printf("No boards matched filter %q.\n", filter)
				} else {
					fmt.Println("No board packages found (require pkg.si-go.dev/board or set SIGO_BOARD_DIR).")
				}
				return
			}
			nameW, pkgW := len("BOARD"), len("PACKAGE")
			for _, b := range boards {
				nameW = max(nameW, len(b.Name))
				pkgW = max(pkgW, len(b.Package))
			}
			fmt.Printf("%-*s  %-*s  %s\n", nameW, "BOARD", pkgW, "PACKAGE", "CPUS")
			for _, b := range boards {
				fmt.Printf("%-*s  %-*s  %s\n", nameW, b.Name, pkgW, b.Package, strings.Join(b.CPUs, ", "))
			}
		},
	}
)

func init() {
	boardsCmd.Flags().BoolVar(&boardsJSON, "json", false, "output the boards as JSON")
	boardsCmd.Flags().BoolVar(&boardsOffline, "offline", false, "do not download missing modules into GOMODCACHE")
}
