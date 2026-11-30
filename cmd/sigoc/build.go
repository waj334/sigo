package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
)

var (
	buildOpts = struct {
		output        string
		verbose       string
		debug         bool
		dumpIR        bool
		cpu           string
		float         string
		tags          string
		ctypes        bool
		jobs          int
		optimize      string
		stackSize     int
		coroStackSize int
		keepWorkDir   bool
		debugLowering bool
	}{}

	buildCmd = &cobra.Command{
		Use:   "build",
		Short: "Build a package or .go file",
		Long:  "Build a package or .go file and output a flashable image for a target system",
		Run: func(cmd *cobra.Command, args []string) {
			// Get the current working directory
			cwd, err := os.Getwd()
			if err != nil {
				panic(err)
			}

			// Check the target CPU string
			if len(buildOpts.cpu) == 0 {
				fmt.Fprintln(os.Stderr, "no target CPU specified.")
				fmt.Fprintln(os.Stderr, "Example:")
				fmt.Fprintln(os.Stderr, "-cpu=\"atsamd21g18a\"")
				fmt.Fprintln(os.Stderr, `--cpu=samd21 --tags=atsamd21g18a,other,tags,...`)
				cmd.Help()
				return
			}

			// Check the float string
			if buildOpts.float != "softfp" && buildOpts.float != "hardfp" {
				fmt.Fprintln(os.Stderr, "invalid floating-point mode\"", buildOpts.float, "\" specified")
				cmd.Help()
				return
			}

			env, err := builder.Environment()
			if err != nil {
				fmt.Fprintf(os.Stderr, "Toolchain error: %v\n", err)
				return
			}

			builderOptions := builder.BuildOptions{
				Output:      buildOpts.output,
				DumpIR:      buildOpts.dumpIR,
				Environment: env,
				//CompilerVerbosity: compiler.Debug,
				GenerateDebugInfo: buildOpts.debug,
				Cpu:               strings.ToLower(buildOpts.cpu),
				Float:             buildOpts.float,
				CTypeNames:        buildOpts.ctypes,
				NumJobs:           buildOpts.jobs,
				Optimization:      buildOpts.optimize,
				StackSize:         buildOpts.stackSize,
				CoroStackSize:     buildOpts.coroStackSize,
				KeepWorkDir:       buildOpts.keepWorkDir,
				Packages:          map[string]string{},
				DebugLowering:     buildOpts.debugLowering,
			}

			if len(buildOpts.tags) > 0 {
				for _, tag := range strings.Split(buildOpts.tags, ",") {
					builderOptions.BuildTags = append(builderOptions.BuildTags, strings.ToLower(tag))
				}
			}

			if len(cmd.Flags().Args()) == 0 {
				// Build the current directory by default
				builderOptions.Packages[cwd] = "."
			} else {
				// Convert the paths to relative paths
				for _, arg := range cmd.Flags().Args() {
					modulePath, err := findModuleRoot(arg)
					if err != nil {
						fmt.Fprintf(os.Stderr, "Build error: %v\n", err)
					}
					builderOptions.Packages[modulePath] = arg
				}
			}

			// Determine output verbosity
			/*switch strings.ToLower(buildOpts.verbose) {
			case "", "verbose":
				builderOptions.CompilerVerbosity = compiler.Verbose
			case "quiet":
				builderOptions.CompilerVerbosity = compiler.Quiet
			case "info":
				builderOptions.CompilerVerbosity = compiler.Info
			case "warning":
				builderOptions.CompilerVerbosity = compiler.Warning
			case "debug":
				builderOptions.CompilerVerbosity = compiler.Debug
			default:
				println("Unknown output verbosity mode. Defaulting to \"quiet\"")
				builderOptions.CompilerVerbosity = compiler.Quiet
			}*/

			// Begin building the packages
			if err = builder.BuildPackages(context.Background(), builderOptions); err != nil {
				if errors.Is(err, builder.ErrParserError) {
					fmt.Fprintf(os.Stderr, "Build error: %v\n", err)
				} else {
					fmt.Fprintf(os.Stderr, "Compiler error: %v\n", err)
				}
				os.Exit(1)
			}
		},
	}
)

func init() {
	buildCmd.Flags().StringVarP(&buildOpts.output, "output", "o", ".", "output file")
	buildCmd.Flags().StringVarP(&buildOpts.verbose, "verbose", "v", "", "verbosity level")
	buildCmd.Flags().StringVar(&buildOpts.cpu, "cpu", "", "target cpu")
	buildCmd.Flags().StringVar(&buildOpts.float, "float", "softfp", "floating-point mode (softfp, hardfp)")
	buildCmd.Flags().BoolVarP(&buildOpts.debug, "debug", "g", false, "generate debug information")
	buildCmd.Flags().BoolVar(&buildOpts.dumpIR, "dump-ir", false, "dump the IR")
	buildCmd.Flags().StringVarP(&buildOpts.tags, "tags", "t", "", "build tags")
	buildCmd.Flags().BoolVar(&buildOpts.ctypes, "ctypenames", false, "use C type names for primitives in debug information")
	buildCmd.Flags().IntVarP(&buildOpts.jobs, "jobs", "j", runtime.NumCPU(), "number of concurrent builds")
	buildCmd.Flags().StringVarP(&buildOpts.optimize, "opt", "O", "0", "optimization level")
	// fmt formats numbers through picolibc's snprintf, which needs about 3KB of
	// goroutine stack at -O0; 2KB overflowed into a HardFault.
	buildCmd.Flags().IntVarP(&buildOpts.stackSize, "stack-size", "s", 4096, "stack size of each goroutine")
	buildCmd.Flags().IntVar(&buildOpts.coroStackSize, "coro-stack-size", 512, "default stack size of each coroutine (iter.Pull)")
	buildCmd.Flags().BoolVar(&buildOpts.keepWorkDir, "work", false, "do not delete the work directory upon build")
	buildCmd.Flags().BoolVar(&buildOpts.debugLowering, "debug-lowering", false, "output the IR before and after each lowering pass")
}

func findModuleRoot(start string) (string, error) {
	dir := filepath.Clean(start)
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found starting from %s", start)
		}
		dir = parent
	}
}
