package builder

import (
	"io"
	"os"
	"time"

	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type PhaseStatus string

const (
	PhaseStarted PhaseStatus = "started"
	PhaseDone    PhaseStatus = "done"
	PhaseFailed  PhaseStatus = "failed"
)

// BuildEvent reports compiler progress, timings, and size results to callers
// (such as the CLI inline progress view or the interactive TUI dashboard).
type BuildEvent struct {
	Phase      string
	Status     PhaseStatus
	Duration   time.Duration
	Detail     string
	SizeReport *elfimg.SizeReport
}

type BuildOptions struct {
	Packages          map[string]string
	Output            string
	BuildDir          string
	DumpOnVerifyError bool
	DumpIR            bool
	Environment       Env
	GenerateDebugInfo bool
	BuildTags         []string
	Cpu               string
	Float             string
	NumJobs           int
	Optimization      string
	SafetyMode        string
	StackSize         int
	CoroStackSize     int
	NoBootloader      bool
	KeepWorkDir       bool
	DebugLowering     bool
	VerifyIR          bool
	Incremental       bool
	NoCache           bool
	PrintSize         bool
	ExtraRegions      []elfimg.MemoryRegion
	LinkerDefines     map[string]string
	CModules          []cimport.CModuleConfig

	// Quiet suppresses direct stdout progress printing in Build so a TUI can
	// render progress from OnEvent without interleaved output.
	Quiet        bool
	LogWriter    io.Writer
	OnEvent      func(BuildEvent)
	OnDiagnostic func(goir.Diagnostic)
}

func (o BuildOptions) stderr() io.Writer {
	if o.LogWriter != nil {
		return o.LogWriter
	}
	return os.Stderr
}

func (o BuildOptions) emit(ev BuildEvent) {
	if o.OnEvent != nil {
		o.OnEvent(ev)
	}
}
