package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	sigoformat "pkg.si-go.dev/sigo/internal/go/format"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/scanner"
	"pkg.si-go.dev/sigo/internal/go/token"
)

type fmtOptions struct {
	write     bool
	list      bool
	diff      bool
	allErrors bool
}

var fmtOpts fmtOptions

var fmtCmd = &cobra.Command{
	Use:   "fmt [flags] [path ...]",
	Short: "Format SiGo source files",
	Long: `Format SiGo source files using SiGo's version-locked Go frontend
(including support for SiGo C-interop keyword accessors such as pkt.type
and C.select(...)).

Without an explicit path, sigoc fmt reads standard input and writes the
formatted source to standard output.`,
	RunE: func(cmd *cobra.Command, args []string) error {
		return runFmt(args, fmtOpts, os.Stdin, os.Stdout, os.Stderr)
	},
}

func init() {
	f := fmtCmd.Flags()
	f.BoolVarP(&fmtOpts.write, "write", "w", false, "write result to (source) file instead of stdout")
	f.BoolVarP(&fmtOpts.list, "list", "l", false, "list files whose formatting differs from sigoc fmt's")
	f.BoolVarP(&fmtOpts.diff, "diff", "d", false, "display diffs instead of rewriting files")
	f.BoolVarP(&fmtOpts.allErrors, "all-errors", "e", false, "report all errors (not just the first 10 on different lines)")
	sigoCmd.AddCommand(fmtCmd)
}

func runFmt(args []string, opts fmtOptions, stdin io.Reader, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		if opts.write {
			return errors.New("cannot use -w with standard input")
		}
		src, err := io.ReadAll(stdin)
		if err != nil {
			return err
		}
		return formatBytes("<standard input>", src, 0, opts, stdout, stderr)
	}

	var hadErr bool
	for _, arg := range args {
		path := arg
		if path == "./..." {
			path = "."
		} else if strings.HasSuffix(path, "/...") || strings.HasSuffix(path, string(filepath.Separator)+"...") {
			path = strings.TrimSuffix(strings.TrimSuffix(path, "/..."), string(filepath.Separator)+"...")
			if path == "" {
				path = "."
			}
		}

		info, err := os.Stat(path)
		if err != nil {
			fmt.Fprintf(stderr, "%v\n", err)
			hadErr = true
			continue
		}
		if !info.IsDir() {
			if err := formatFile(path, info.Mode().Perm(), opts, stdout, stderr); err != nil {
				hadErr = true
			}
			continue
		}

		err = filepath.WalkDir(path, func(p string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				fmt.Fprintf(stderr, "%v\n", walkErr)
				hadErr = true
				return nil
			}
			name := d.Name()
			if d.IsDir() {
				if p != path && (strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")) {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasPrefix(name, ".") || !strings.HasSuffix(name, ".go") {
				return nil
			}
			fi, err := d.Info()
			if err != nil {
				fmt.Fprintf(stderr, "%v\n", err)
				hadErr = true
				return nil
			}
			if err := formatFile(p, fi.Mode().Perm(), opts, stdout, stderr); err != nil {
				hadErr = true
			}
			return nil
		})
		if err != nil {
			fmt.Fprintf(stderr, "%v\n", err)
			hadErr = true
		}
	}

	if hadErr {
		return errors.New("formatting failed")
	}
	return nil
}

func formatFile(filename string, perm fs.FileMode, opts fmtOptions, stdout, stderr io.Writer) error {
	src, err := os.ReadFile(filename)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return err
	}
	return formatBytes(filename, src, perm, opts, stdout, stderr)
}

func formatBytes(filename string, src []byte, perm fs.FileMode, opts fmtOptions, stdout, stderr io.Writer) error {
	// Parse with our version-locked parser first so we can report accurate
	// filename + line diagnostics (and honor -e / AllErrors).
	fset := token.NewFileSet()
	mode := parser.ParseComments | parser.SkipObjectResolution
	if opts.allErrors {
		mode |= parser.AllErrors
	}
	if _, err := parser.ParseFile(fset, filename, src, mode); err != nil {
		var list scanner.ErrorList
		if errors.As(err, &list) {
			if !opts.allErrors {
				list.RemoveMultiples()
				if len(list) > 10 {
					list = list[:10]
				}
			}
			for _, e := range list {
				fmt.Fprintf(stderr, "%v\n", e)
			}
		} else {
			fmt.Fprintf(stderr, "%s: %v\n", filename, err)
		}
		return err
	}

	res, err := sigoformat.Source(src)
	if err != nil {
		fmt.Fprintf(stderr, "%s: %v\n", filename, err)
		return err
	}

	if !bytes.Equal(src, res) {
		if opts.list {
			fmt.Fprintln(stdout, filename)
		}
		if opts.write {
			if perm == 0 {
				perm = 0o644
			}
			if err := os.WriteFile(filename, res, perm); err != nil {
				fmt.Fprintf(stderr, "%v\n", err)
				return err
			}
		}
		if opts.diff {
			fmt.Fprint(stdout, simpleUnifiedDiff(filename, src, res))
		}
	}

	if !opts.list && !opts.write && !opts.diff {
		_, err = stdout.Write(res)
		return err
	}
	return nil
}

// simpleUnifiedDiff produces a compact unified diff between orig and formatted
// bytes without depending on an external diff executable.
func simpleUnifiedDiff(filename string, orig, formatted []byte) string {
	a := strings.Split(string(orig), "\n")
	b := strings.Split(string(formatted), "\n")

	var buf strings.Builder
	fmt.Fprintf(&buf, "--- %s.orig\n+++ %s\n", filename, filename)

	// Find common prefix and suffix to keep the diff focused.
	prefix := 0
	for prefix < len(a) && prefix < len(b) && a[prefix] == b[prefix] {
		prefix++
	}
	suffix := 0
	for suffix < len(a)-prefix && suffix < len(b)-prefix && a[len(a)-1-suffix] == b[len(b)-1-suffix] {
		suffix++
	}

	aEnd := len(a) - suffix
	bEnd := len(b) - suffix
	ctxStart := max(0, prefix-3)
	aCtxEnd := min(len(a), aEnd+3)
	bCtxEnd := min(len(b), bEnd+3)

	fmt.Fprintf(&buf, "@@ -%d,%d +%d,%d @@\n", ctxStart+1, aCtxEnd-ctxStart, ctxStart+1, bCtxEnd-ctxStart)
	for i := ctxStart; i < prefix; i++ {
		fmt.Fprintf(&buf, " %s\n", a[i])
	}
	for i := prefix; i < aEnd; i++ {
		fmt.Fprintf(&buf, "-%s\n", a[i])
	}
	for i := prefix; i < bEnd; i++ {
		fmt.Fprintf(&buf, "+%s\n", b[i])
	}
	for i := aEnd; i < aCtxEnd; i++ {
		fmt.Fprintf(&buf, " %s\n", a[i])
	}
	return buf.String()
}
