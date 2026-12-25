package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// Default timeouts, each capped by Options.MaxTimeout.
const (
	infoTimeout  = 2 * time.Minute
	buildTimeout = 10 * time.Minute
	flashTimeout = 10 * time.Minute
	testTimeout  = 20 * time.Minute
)

// errFlashDisabled is returned by tools that program a board when the
// server was started with --allow-flash=false.
var errFlashDisabled = errors.New("programming boards is disabled for agents (sigoc mcp --allow-flash=false, or the IDE's SiGo settings): ask the user")

func (s *Server) addTools(server *mcp.Server) {
	readOnly := &mcp.ToolAnnotations{ReadOnlyHint: true, OpenWorldHint: ptr(false)}

	mcp.AddTool(server, &mcp.Tool{
		Name:  "project_info",
		Title: "Project and target",
		Description: `Describe the project's SiGo target: the target.yaml in effect, each core's CPU, float mode, build tags, output ELF, programmer and debug backends, and the SDK. Run this first in a SiGo project.
targetError says why no target resolved (no target.yaml and no CPU).`,
		Annotations: readOnly,
	}, s.projectInfo)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "targets_list",
		Title:       "Supported CPUs and boards",
		Description: `List the CPUs SiGo supports (architecture, memory, programmers, chip package) and the boards with a board support package. filter matches names case-insensitively.`,
		Annotations: readOnly,
	}, s.targetsList)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "devices_list",
		Title:       "Attached devices",
		Description: `List the boards, serial ports, bootloaders and debug probes attached to this computer, with the programmers and debug backends each supports. Use a device's id as flash's probe argument when several are attached.`,
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, s.devicesList)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "build",
		Title: "Build firmware",
		Description: `Build the project's firmware for its target (target.yaml), or the given packages. Returns ok, compiler diagnostics (file, line, column, message), the images written, memory use per region, and the end of the build log.
A multi-core target builds every core and the combined image unless core names one.`,
		Annotations: &mcp.ToolAnnotations{IdempotentHint: true, OpenWorldHint: ptr(false)},
	}, s.build)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "size",
		Title:       "Memory use",
		Description: `Report the flash and RAM use of the project's firmware (building it if needed) or of an ELF image: text, data and bss, and use of each memory region, optionally per section.`,
		Annotations: &mcp.ToolAnnotations{IdempotentHint: true, OpenWorldHint: ptr(false)},
	}, s.size)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "flash",
		Title: "Program a board",
		Description: `Build the firmware (unless image is given) and program it to the attached board with the target's programmer, then reset it to run. Returns ok, diagnostics if the build failed, and the end of the programmer's log.
To program again without compiling, pass build: false: it programs the image the target's last build or flash wrote. To build without programming, use build. output names the image file (build and flash), to keep earlier builds or variants side by side; image then programs any of them.
If several devices match, the result has ambiguousDevice with the candidates: retry with probe set to one of them (see devices_list).
With a debug session open, flash ends it, programs the board and starts it again attached to the new firmware, with the same breakpoints, reset so they catch from the start (under QEMU: rebuilds and restarts the session); session is the restarted session. The serial monitor is closed while programming and reopened after.`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.flash)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "test",
		Title: "Run Go tests",
		Description: `Build and run the Go tests of the given packages (default: the current package) in QEMU, or on the attached board with on_hardware. Returns each package's result and counts, failed tests with their output, and diagnostics if a test binary didn't build.
QEMU runs need a CPU with a QEMU machine (mps2an500 is the default without target.yaml); for a board's CPU without one, set on_hardware to run on the board, which programs it.`,
		Annotations: &mcp.ToolAnnotations{OpenWorldHint: ptr(false)},
	}, s.test)
}

func ptr[T any](v T) *T { return &v }

// --- project_info ---

type projectInfoIn struct {
	Dir    string `json:"dir,omitempty" jsonschema:"directory to run in, relative to the project (default: the project)"`
	Target string `json:"target,omitempty" jsonschema:"target.yaml to use (default: found as sigoc build finds it)"`
	Core   string `json:"core,omitempty" jsonschema:"core of a multi-core target whose tags are reported at the top level"`
}

func (s *Server) projectInfo(ctx context.Context, _ *mcp.CallToolRequest, in projectInfoIn) (*mcp.CallToolResult, map[string]any, error) {
	dir, err := s.project.dir(in.Dir)
	if err != nil {
		return nil, nil, err
	}
	args := []string{"ide", "info"}
	if in.Core != "" {
		args = append(args, "--core", in.Core)
	}
	target, err := s.project.file(dir, in.Target)
	if err != nil {
		return nil, nil, err
	}
	if target != "" {
		args = append(args, target)
	}
	ctx, cancel := s.timeout(ctx, 0, infoTimeout)
	defer cancel()
	var out map[string]any
	if err := s.run.runJSON(ctx, dir, args, &out); err != nil {
		return nil, nil, err
	}
	return nil, out, nil
}

// --- targets_list ---

type targetsListIn struct {
	Filter string `json:"filter,omitempty" jsonschema:"only names containing this, case-insensitively"`
	Kind   string `json:"kind,omitempty" jsonschema:"cpus, boards, or empty for both"`
	Max    int    `json:"max,omitempty" jsonschema:"most entries of each kind to return (default 50)"`
}

type targetsListOut struct {
	CPUs          []map[string]any `json:"cpus,omitempty"`
	CPUsOmitted   int              `json:"cpusOmitted,omitempty"`
	Boards        []map[string]any `json:"boards,omitempty"`
	BoardsOmitted int              `json:"boardsOmitted,omitempty"`
}

// cpuFields are the fields of 'sigoc targets --json' worth an agent's
// context; the rest (metadata) is for tools.
var cpuFields = []string{"cpu", "series", "arch", "core", "fpu", "numCores", "flashBytes", "ramBytes", "package", "programmer"}

func (s *Server) targetsList(ctx context.Context, _ *mcp.CallToolRequest, in targetsListIn) (*mcp.CallToolResult, targetsListOut, error) {
	var out targetsListOut
	if in.Kind != "" && in.Kind != "cpus" && in.Kind != "boards" {
		return nil, out, fmt.Errorf("kind %q: want cpus, boards or empty", in.Kind)
	}
	max := in.Max
	if max <= 0 {
		max = 50
	}
	ctx, cancel := s.timeout(ctx, 0, infoTimeout)
	defer cancel()
	list := func(command string) ([]map[string]any, error) {
		args := []string{command, "--json"}
		if in.Filter != "" {
			args = append(args, in.Filter)
		}
		var v []map[string]any
		if err := s.run.runJSON(ctx, s.project.root, args, &v); err != nil {
			return nil, err
		}
		return v, nil
	}
	if in.Kind != "boards" {
		cpus, err := list("targets")
		if err != nil {
			return nil, out, err
		}
		for i, c := range cpus {
			if i == max {
				out.CPUsOmitted = len(cpus) - max
				break
			}
			trimmed := map[string]any{}
			for _, k := range cpuFields {
				if v, ok := c[k]; ok {
					trimmed[k] = v
				}
			}
			out.CPUs = append(out.CPUs, trimmed)
		}
	}
	if in.Kind != "cpus" {
		boards, err := list("boards")
		if err != nil {
			return nil, out, err
		}
		if len(boards) > max {
			out.BoardsOmitted = len(boards) - max
			boards = boards[:max]
		}
		out.Boards = boards
	}
	return nil, out, nil
}

// --- devices_list ---

type devicesListIn struct{}

func (s *Server) devicesList(ctx context.Context, _ *mcp.CallToolRequest, _ devicesListIn) (*mcp.CallToolResult, map[string]any, error) {
	ctx, cancel := s.timeout(ctx, 0, infoTimeout)
	defer cancel()
	var out map[string]any
	if err := s.run.runJSON(ctx, s.project.root, []string{"devices", "--json"}, &out); err != nil {
		return nil, nil, err
	}
	return nil, out, nil
}

// --- build, flash, test ---

// opArgs are the arguments build, flash and test share.
type opArgs struct {
	Dir            string `json:"dir,omitempty" jsonschema:"directory to run in, relative to the project (default: the project)"`
	Target         string `json:"target,omitempty" jsonschema:"target.yaml to use (default: found in dir or its module)"`
	TimeoutSeconds int    `json:"timeout_seconds,omitempty" jsonschema:"stop the command after this long (default: build 600, flash 600, test 1200)"`
	MaxDiagnostics int    `json:"max_diagnostics,omitempty" jsonschema:"most diagnostics to return (default 50)"`
	LogLines       int    `json:"log_lines,omitempty" jsonschema:"lines of the log's end to return (default 40)"`
}

// runOp runs an event-streaming sigoc command and folds its events.
func (s *Server) runOp(ctx context.Context, a opArgs, def time.Duration, dir string, args []string) OpResult {
	ctx, cancel := s.timeout(ctx, a.TimeoutSeconds, def)
	defer cancel()
	start := time.Now()
	f := newEventFolder(a.MaxDiagnostics, a.LogLines)
	f.onLog = func(l string) { s.logs.line(sourceSigoc, l) }
	s.logs.line(sourceSigoc, "$ sigoc "+strings.Join(args, " "))
	stderr, err := s.run.run(ctx, dir, args, f.add)
	r := f.result(err, stderr)
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		r.OK = false
		r.Error = fmt.Sprintf("timed out after %v: sigoc was stopped; raise timeout_seconds if the command needs longer", time.Since(start).Round(time.Second))
	case errors.Is(ctx.Err(), context.Canceled):
		r.OK = false
		r.Error = "cancelled"
	}
	r.DurationMs = time.Since(start).Milliseconds()
	return r
}

// opDirAndTarget resolves dir and target.yaml, and starts args with the
// target.
func (s *Server) opDirAndTarget(a opArgs) (dir string, args []string, err error) {
	dir, err = s.project.dir(a.Dir)
	if err != nil {
		return "", nil, err
	}
	target, err := s.project.file(dir, a.Target)
	if err != nil {
		return "", nil, err
	}
	if target != "" {
		args = append(args, "--config", target)
	}
	return dir, args, nil
}

type buildIn struct {
	opArgs
	Packages []string `json:"packages,omitempty" jsonschema:"package directories to build, relative to dir (default: target.yaml's package, else dir)"`
	Core     string   `json:"core,omitempty" jsonschema:"build only this core of a multi-core target"`
	Opt      string   `json:"opt,omitempty" jsonschema:"optimization level: 0, 1, 2, 3, s or z (default: target.yaml's, else 0)"`
	Debug    *bool    `json:"debug,omitempty" jsonschema:"generate debug information (default: target.yaml's, else false)"`
	Output   string   `json:"output,omitempty" jsonschema:"file to write the built image to, relative to dir (default: target.yaml's output): a name per build keeps earlier builds or variants side by side"`
}

func (s *Server) build(ctx context.Context, _ *mcp.CallToolRequest, in buildIn) (*mcp.CallToolResult, OpResult, error) {
	dir, targetArgs, err := s.opDirAndTarget(in.opArgs)
	if err != nil {
		return nil, OpResult{}, err
	}
	args := append([]string{"build", "--json"}, targetArgs...)
	if in.Core != "" {
		args = append(args, "--core", in.Core)
	}
	if in.Opt != "" {
		args = append(args, "--opt", in.Opt)
	}
	if in.Debug != nil {
		args = append(args, "--debug="+strconv.FormatBool(*in.Debug))
	}
	if args, err = s.outputArg(dir, in.Output, args); err != nil {
		return nil, OpResult{}, err
	}
	pkgs, err := s.packages(dir, in.Packages)
	if err != nil {
		return nil, OpResult{}, err
	}
	args = append(args, pkgs...)
	res := s.runOp(ctx, in.opArgs, buildTimeout, dir, args)
	if res.OK && len(pkgs) == 0 {
		s.built.remember(builtKey(dir, targetArgs, in.Core), builtImage(res, in.Core))
	}
	return nil, res, nil
}

// outputArg adds --output to args for output, a file in the project,
// creating its directory.
func (s *Server) outputArg(dir, output string, args []string) ([]string, error) {
	if output == "" {
		return args, nil
	}
	path, err := s.project.resolve(dir, output)
	if err != nil {
		return nil, err
	}
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		return nil, fmt.Errorf("output %q is a directory: name the image file", output)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	return append(args, "--output", path), nil
}

func (s *Server) packages(dir string, pkgs []string) ([]string, error) {
	out := make([]string, 0, len(pkgs))
	for _, p := range pkgs {
		checked, err := s.project.pkg(dir, p)
		if err != nil {
			return nil, err
		}
		out = append(out, checked)
	}
	return out, nil
}

type flashIn struct {
	opArgs
	sessionArg
	Image    string `json:"image,omitempty" jsonschema:"prebuilt image (.elf, .bin, .hex, .uf2) to program instead of building"`
	Output   string `json:"output,omitempty" jsonschema:"file to write the built image to, relative to dir (default: target.yaml's output): a name per build keeps earlier builds or variants side by side"`
	Build    *bool  `json:"build,omitempty" jsonschema:"false: program the image the target's last build (or flash) wrote, without compiling again (default true: build first)"`
	Core     string `json:"core,omitempty" jsonschema:"program only this core of a multi-core target"`
	Probe    string `json:"probe,omitempty" jsonschema:"probe or device to use: serial number, VID:PID, serial port or UF2 mount (see devices_list)"`
	DeviceID string `json:"device_id,omitempty" jsonschema:"target device identifier when several are connected (serial port, USB serial number)"`
	Verify   *bool  `json:"verify,omitempty" jsonschema:"verify after programming (default: target.yaml's, else true)"`
	Reset    *bool  `json:"reset,omitempty" jsonschema:"reset the board to run after programming (default: target.yaml's, else true)"`
}

func (s *Server) flash(ctx context.Context, _ *mcp.CallToolRequest, in flashIn) (*mcp.CallToolResult, flashOut, error) {
	if !s.allowFlash() {
		return nil, flashOut{}, errFlashDisabled
	}
	dir, targetArgs, err := s.opDirAndTarget(in.opArgs)
	if err != nil {
		return nil, flashOut{}, err
	}
	args := append([]string{"flash", "--json"}, targetArgs...)
	key := builtKey(dir, targetArgs, in.Core)
	if in.Build != nil && !*in.Build && in.Image == "" {
		if in.Image = s.built.last(key); in.Image == "" {
			return nil, flashOut{}, errors.New("build: false needs an image this target's last build or flash wrote, and none is known (or it's gone): build first, or flash with build")
		}
	}
	if in.Image != "" {
		image, err := s.project.file(dir, in.Image)
		if err != nil {
			return nil, flashOut{}, err
		}
		args = append(args, "--image", image)
	}
	for _, f := range []struct{ name, value string }{
		{"--core", in.Core}, {"--probe", in.Probe}, {"--device-id", in.DeviceID},
	} {
		if f.value != "" {
			args = append(args, f.name, f.value)
		}
	}
	if in.Image == "" {
		if args, err = s.outputArg(dir, in.Output, args); err != nil {
			return nil, flashOut{}, err
		}
	}
	if in.Verify != nil {
		args = append(args, "--verify="+strconv.FormatBool(*in.Verify))
	}
	if in.Reset != nil {
		args = append(args, "--reset="+strconv.FormatBool(*in.Reset))
	}
	sess, err := s.flashSession(in)
	if err != nil {
		return nil, flashOut{}, err
	}
	if sess != nil {
		out := s.sessionFlash(ctx, sess, in, dir, args)
		if out.OK && in.Image == "" {
			s.built.remember(key, builtImage(out.OpResult, in.Core))
		}
		return nil, out, nil
	}
	resume := s.pauseSerial()
	defer resume()
	res := s.runOp(ctx, in.opArgs, flashTimeout, dir, args)
	if res.OK && in.Image == "" {
		s.built.remember(key, builtImage(res, in.Core))
	}
	return nil, flashOut{OpResult: res}, nil
}

type testIn struct {
	opArgs
	Packages              []string `json:"packages,omitempty" jsonschema:"packages to test, relative to dir; ./... for all below it (default: dir)"`
	Run                   string   `json:"run,omitempty" jsonschema:"run only tests matching this regular expression"`
	Short                 bool     `json:"short,omitempty" jsonschema:"tell long-running tests to shorten their run time"`
	OnHardware            bool     `json:"on_hardware,omitempty" jsonschema:"run on the attached board with the target's programmer instead of QEMU; this programs the board"`
	Probe                 string   `json:"probe,omitempty" jsonschema:"probe to use with on_hardware (see devices_list)"`
	PackageTimeoutSeconds int      `json:"package_timeout_seconds,omitempty" jsonschema:"stop each package's test run after this long (default 120)"`
}

func (s *Server) test(ctx context.Context, _ *mcp.CallToolRequest, in testIn) (*mcp.CallToolResult, OpResult, error) {
	if in.OnHardware && !s.allowFlash() {
		return nil, OpResult{}, errFlashDisabled
	}
	if in.OnHardware {
		for _, sess := range s.mgr.Live() {
			if p := sess.Info().Probe; p == "" || in.Probe == "" || strings.EqualFold(p, in.Probe) {
				return nil, OpResult{}, fmt.Errorf("%s may hold the board: end it with debug_stop before testing on hardware, or name another board's probe", sess.label())
			}
		}
	}
	if !in.OnHardware && in.Probe != "" {
		return nil, OpResult{}, errors.New("probe applies only with on_hardware")
	}
	dir, targetArgs, err := s.opDirAndTarget(in.opArgs)
	if err != nil {
		return nil, OpResult{}, err
	}
	args := append([]string{"test", "--json"}, targetArgs...)
	if !in.OnHardware {
		args = append(args, "--programmer", "qemu")
	}
	if in.Probe != "" {
		args = append(args, "--probe", in.Probe)
	}
	if in.Run != "" {
		args = append(args, "--run", in.Run)
	}
	if in.Short {
		args = append(args, "--short")
	}
	if in.PackageTimeoutSeconds > 0 {
		args = append(args, "--timeout", (time.Duration(in.PackageTimeoutSeconds) * time.Second).String())
	}
	pkgs, err := s.packages(dir, in.Packages)
	if err != nil {
		return nil, OpResult{}, err
	}
	args = append(args, pkgs...)
	if in.OnHardware {
		resume := s.pauseSerial()
		defer resume()
	}
	return nil, s.runOp(ctx, in.opArgs, testTimeout, dir, args), nil
}

// --- size ---

type sizeIn struct {
	Dir      string `json:"dir,omitempty" jsonschema:"directory to run in, relative to the project (default: the project)"`
	Target   string `json:"target,omitempty" jsonschema:"target.yaml to use (default: found in dir or its module)"`
	ELF      string `json:"elf,omitempty" jsonschema:"ELF image to report on, instead of building the project"`
	Sections bool   `json:"sections,omitempty" jsonschema:"include each section's addresses and size"`
}

type sizeOut struct {
	Reports []elfimg.SizeReport `json:"reports" jsonschema:"one per image: per core for a multi-core target"`
}

func (s *Server) size(ctx context.Context, _ *mcp.CallToolRequest, in sizeIn) (*mcp.CallToolResult, sizeOut, error) {
	dir, err := s.project.dir(in.Dir)
	if err != nil {
		return nil, sizeOut{}, err
	}
	args := []string{"size", "--json"}
	target, err := s.project.file(dir, in.Target)
	if err != nil {
		return nil, sizeOut{}, err
	}
	if target != "" {
		args = append(args, "--config", target)
	}
	if in.ELF != "" {
		elf, err := s.project.file(dir, in.ELF)
		if err != nil {
			return nil, sizeOut{}, err
		}
		args = append(args, elf)
	}
	ctx, cancel := s.timeout(ctx, 0, buildTimeout)
	defer cancel()
	var raw json.RawMessage
	if err := s.run.runJSON(ctx, dir, args, &raw); err != nil {
		return nil, sizeOut{}, err
	}
	var out sizeOut
	if strings.HasPrefix(strings.TrimSpace(string(raw)), "[") {
		err = json.Unmarshal(raw, &out.Reports)
	} else {
		var one elfimg.SizeReport
		err = json.Unmarshal(raw, &one)
		out.Reports = []elfimg.SizeReport{one}
	}
	if err != nil {
		return nil, sizeOut{}, fmt.Errorf("sigoc size: unreadable output: %w", err)
	}
	if !in.Sections {
		// sigoc size --json always lists sections; --sections is for text.
		for i := range out.Reports {
			out.Reports[i].Sections = nil
		}
	}
	return nil, out, nil
}
