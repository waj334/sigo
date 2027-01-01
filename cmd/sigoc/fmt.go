package main

import (
	"os"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/sigofmt"
)

var fmtOpts sigofmt.Options

var fmtCmd = &cobra.Command{
	Use:   "fmt [flags] [path ...]",
	Short: "Format SiGo source files",
	Long: `Format SiGo source files using SiGo's version-locked Go frontend
(including support for SiGo C-interop keyword accessors such as pkt.type
and C.select(...)).

Without an explicit path, sigoc fmt reads standard input and writes the
formatted source to standard output.`,
	RunE: func(cmd *cobra.Command, args []string) error {
		return sigofmt.Run(args, fmtOpts, os.Stdin, os.Stdout, os.Stderr)
	},
}

func init() {
	f := fmtCmd.Flags()
	f.BoolVarP(&fmtOpts.Write, "write", "w", false, "write result to (source) file instead of stdout")
	f.BoolVarP(&fmtOpts.List, "list", "l", false, "list files whose formatting differs from sigoc fmt's")
	f.BoolVarP(&fmtOpts.Diff, "diff", "d", false, "display diffs instead of rewriting files")
	f.BoolVarP(&fmtOpts.AllErrors, "all-errors", "e", false, "report all errors (not just the first 10 on different lines)")
	sigoCmd.AddCommand(fmtCmd)
}
