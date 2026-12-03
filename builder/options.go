package builder

import "pkg.si-go.dev/sigo/programmer/elfimg"

type BuildOptions struct {
	Packages          map[string]string
	Output            string
	BuildDir          string
	DumpOnVerifyError bool
	DumpIR            bool
	Environment       Env
	//CompilerVerbosity compiler.Verbosity
	GenerateDebugInfo bool
	BuildTags         []string
	Cpu               string
	Float             string
	CTypeNames        bool
	NumJobs           int
	Optimization      string
	StackSize         int
	CoroStackSize     int
	KeepWorkDir       bool
	DebugLowering     bool
	PrintSize         bool
	ExtraRegions      []elfimg.MemoryRegion
	LinkerDefines     map[string]string
}
