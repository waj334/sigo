package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

var (
	combineOutput string

	combineCmd = &cobra.Command{
		Use:   "combine -o output.elf [name=]image.elf...",
		Short: "Merge per-core ELF images into one flashable ELF",
		Long: `Merge the loadable contents of several ELF images (for example the
per-core images of a multi-core target.yaml) into one ELF that programs all of
them at once. The first image is the primary core: its entry point and target
metadata are kept. The command fails if two images load data into
overlapping addresses.

Each image may be prefixed with a name ("cm7=bin/cm7.elf") used in section
names and error messages; by default the file name without its extension is
used.

'sigoc build' does this automatically when it builds every core of a
multi-core target.yaml that has a top-level 'output:'.`,
		Args: cobra.MinimumNArgs(1),
		Run: func(cmd *cobra.Command, args []string) {
			if combineOutput == "" {
				fmt.Fprintln(os.Stderr, "combine: -o is required")
				os.Exit(1)
			}
			inputs := make([]elfimg.CombineInput, 0, len(args))
			for _, arg := range args {
				inputs = append(inputs, parseCombineInput(arg))
			}
			if err := elfimg.CombineELF(combineOutput, inputs); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			fmt.Printf("Combined %s -> %s\n", combineInputNames(inputs), combineOutput)
		},
	}
)

func init() {
	combineCmd.Flags().StringVarP(&combineOutput, "output", "o", "", "combined output ELF")
}

// parseCombineInput parses "name=path" or "path".
func parseCombineInput(arg string) elfimg.CombineInput {
	if name, path, ok := strings.Cut(arg, "="); ok && name != "" && !strings.ContainsAny(name, `/\`) {
		return elfimg.CombineInput{Name: name, Path: path}
	}
	base := filepath.Base(arg)
	return elfimg.CombineInput{Name: strings.TrimSuffix(base, filepath.Ext(base)), Path: arg}
}

func combineInputNames(inputs []elfimg.CombineInput) string {
	names := make([]string, len(inputs))
	for i, in := range inputs {
		names[i] = in.Name
	}
	return strings.Join(names, " + ")
}
