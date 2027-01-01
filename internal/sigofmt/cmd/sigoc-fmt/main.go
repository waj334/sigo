package main

import (
	"flag"
	"os"

	"pkg.si-go.dev/sigo/internal/sigofmt"
)

func main() {
	var opts sigofmt.Options
	flag.BoolVar(&opts.Write, "w", false, "write result to (source) file instead of stdout")
	flag.BoolVar(&opts.List, "l", false, "list files whose formatting differs from sigoc fmt's")
	flag.BoolVar(&opts.Diff, "d", false, "display diffs instead of rewriting files")
	flag.BoolVar(&opts.AllErrors, "e", false, "report all errors (not just the first 10 on different lines)")
	flag.Parse()

	if err := sigofmt.Run(flag.Args(), opts, os.Stdin, os.Stdout, os.Stderr); err != nil {
		os.Exit(1)
	}
}
