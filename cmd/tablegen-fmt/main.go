// Command tablegen-fmt formats TableGen (.td) files, as gofmt does for Go. It
// parses each file by the grammar of the TableGen Programmer's Reference
// (https://llvm.org/docs/TableGen/ProgRef.html) and prints the syntax tree in
// one style, so the result depends on the source's tokens, its comments and a
// few line breaks the author chose, not on its spacing:
//
//   - one space around = and : and after commas, none inside < >, ( ) and
//     { } bit ranges, and lists written [ a, b ] (an empty one []);
//   - two spaces of indentation per block; { on the line of its statement;
//     preprocessor lines in column 0;
//   - a list of records (Enum<>, Field<>, Register<> ...), or one the source
//     spread over lines, gets one element per line, each ending with a comma,
//     with ] on a line of its own;
//   - a line break the source has between the arguments of a template, class
//     reference, bang operator or dag, or before a parent class list, is kept,
//     and the continuation line indented two levels;
//   - comments stay where they are: on their own line, trailing a line (the
//     trailing comments of adjacent lines aligned), or inline before a token;
//   - single blank lines between statements, body items and list elements
//     are kept; LF line endings, no trailing whitespace.
//
// A file that does not parse is reported and left alone, and so, as a safety
// net, is one whose formatted tokens would differ from the source's.
//
// Usage:
//
//	tablegen-fmt [-l] [-w] [-d] [path ...]
//
// With no paths it formats standard input to standard output. A directory
// path is walked for .td files.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"

	"pkg.si-go.dev/sigo/internal/tdfmt"
)

var (
	list    = flag.Bool("l", false, "list files whose formatting differs from tablegen-fmt's")
	write   = flag.Bool("w", false, "write the result to (source) file instead of standard output")
	doDiff  = flag.Bool("d", false, "display diffs instead of rewriting files")
	exitErr = 0
)

func main() {
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: tablegen-fmt [flags] [path ...]\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	if flag.NArg() == 0 {
		if *write || *list {
			fmt.Fprintln(os.Stderr, "tablegen-fmt: -l and -w need paths")
			os.Exit(2)
		}
		src, err := io.ReadAll(os.Stdin)
		if err != nil {
			fatal(err)
		}
		out, err := tdfmt.Format(src)
		if err != nil {
			fatal(fmt.Errorf("<standard input>: %w", err))
		}
		os.Stdout.Write(out)
		return
	}

	for _, path := range flag.Args() {
		info, err := os.Stat(path)
		if err != nil {
			report(err)
			continue
		}
		if !info.IsDir() {
			processFile(path)
			continue
		}
		err = filepath.WalkDir(path, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				report(err)
				return nil
			}
			if d.IsDir() {
				if name := d.Name(); p != path && (name == ".git" || name[0] == '.') {
					return filepath.SkipDir
				}
				return nil
			}
			if filepath.Ext(p) == ".td" {
				processFile(p)
			}
			return nil
		})
		if err != nil {
			report(err)
		}
	}
	os.Exit(exitErr)
}

func processFile(path string) {
	src, err := os.ReadFile(path)
	if err != nil {
		report(err)
		return
	}
	out, err := tdfmt.Format(src)
	if err != nil {
		report(fmt.Errorf("%s: %w", path, err))
		return
	}
	changed := !bytes.Equal(src, out)
	if *list && changed {
		fmt.Println(path)
	}
	if *write && changed {
		info, err := os.Stat(path)
		if err != nil {
			report(err)
			return
		}
		if err := os.WriteFile(path, out, info.Mode().Perm()); err != nil {
			report(err)
			return
		}
	}
	if *doDiff && changed {
		d, err := diff(path, src, out)
		if err != nil {
			report(fmt.Errorf("computing diff: %w", err))
			return
		}
		os.Stdout.Write(d)
	}
	if !*list && !*write && !*doDiff {
		os.Stdout.Write(out)
	}
}

// diff runs diff -u on the original and formatted contents of path.
func diff(path string, before, after []byte) ([]byte, error) {
	dir, err := os.MkdirTemp("", "tablegen-fmt")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	a, b := filepath.Join(dir, "orig"), filepath.Join(dir, "formatted")
	if err := os.WriteFile(a, before, 0o600); err != nil {
		return nil, err
	}
	if err := os.WriteFile(b, after, 0o600); err != nil {
		return nil, err
	}
	out, err := exec.Command("diff", "-u", "--label", path+".orig", "--label", path, a, b).Output()
	if len(out) > 0 {
		// diff exits 1 when the files differ.
		return out, nil
	}
	return out, err
}

func report(err error) {
	fmt.Fprintf(os.Stderr, "tablegen-fmt: %v\n", err)
	exitErr = 2
}

func fatal(err error) {
	report(err)
	os.Exit(exitErr)
}
