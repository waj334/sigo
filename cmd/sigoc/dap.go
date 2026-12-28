package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/debugger/dap"
	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/middleware"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

var dapCmd = &cobra.Command{
	Use:   "dap",
	Short: "Debug Adapter Protocol server on stdin/stdout, for IDEs",
	Long: `Serve the Debug Adapter Protocol on stdin and stdout, as an IDE's debug
adapter. A launch or attach request's "args" are 'sigoc gdb' arguments
([flags] [target.yaml] [package | image.elf]); sigoc builds with debug
information, flashes (launch only, unless --flash=false), starts the GDB
server with the goroutine middleware, and relays DAP to 'gdb -i=dap',
rendering variables as Go values. With --remote (a GDB server already
running), a launch programs the target through that server with GDB's load
(OpenOCD and J-Link; not an ESP32 or a multi-core target).

Launch and attach arguments:
  args         'sigoc gdb' arguments
  cwd          the directory to run in
  stopOnEntry  stay halted after attaching (otherwise the target runs)

Beyond GDB's own DAP support: main.<name> in function breakpoints and
expressions names the main package's symbols, steps stay on their goroutine,
and exception breakpoints stop on runtime panics and hard faults. Output of
the build and flash goes to the debug console. Requires GDB 14 or later with
Python.

With --connect, the session is the project's 'sigoc daemon''s (started if
none runs), shared with AI agents connected to it: launch or attach joins
it when one is open for the same board (probe, or directory and target).
--allow-flash and --allow-writes, when given, set the agents' write gates
on the daemon, running or started: the IDE's settings. --keep-servers has
the daemon keep each board's GDB server (OpenOCD, J-Link) between debug
sessions: a debug start then programs through it, without starting the
server or a programmer. See 'sigoc daemon'.`,
	Args: cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		if err := runDAP(cmd); err != nil {
			fmt.Fprintf(os.Stderr, "sigoc dap: %v\n", err)
			os.Exit(1)
		}
	},
}

var dapOpts struct {
	connect     bool
	project     string
	allowFlash  bool
	allowWrites bool
	keepServers bool
}

func init() {
	dapCmd.Flags().BoolVar(&dapOpts.connect, "connect", false, "debug through the project's sigoc daemon (started if none runs), sharing the session with AI agents")
	dapCmd.Flags().StringVar(&dapOpts.project, "project", ".", "the daemon's project, with --connect")
	dapCmd.Flags().BoolVar(&dapOpts.allowFlash, "allow-flash", true, "with --connect: let agents program boards (set on the daemon when given)")
	dapCmd.Flags().BoolVar(&dapOpts.allowWrites, "allow-writes", false, "with --connect: let agents write target memory (set on the daemon when given)")
	dapCmd.Flags().BoolVar(&dapOpts.keepServers, "keep-servers", false, "with --connect: keep each board's GDB server (OpenOCD, J-Link) between debug sessions, programming through it (set on the daemon when given)")
	sigoCmd.AddCommand(dapCmd)
}

func runDAP(cmd *cobra.Command) error {
	if dapOpts.connect {
		var gates []string
		f := cmd.Flags()
		if f.Changed("allow-flash") || f.Changed("allow-writes") {
			gates = []string{fmt.Sprintf("--allow-flash=%t", dapOpts.allowFlash), fmt.Sprintf("--allow-writes=%t", dapOpts.allowWrites)}
		}
		var keep *bool
		if f.Changed("keep-servers") {
			keep = &dapOpts.keepServers
		}
		return connectDaemonGates(dapOpts.project, gates, dapOpts.allowFlash, dapOpts.allowWrites, keep)
	}
	noTUIFlag = true
	// The protocol owns stdout. Whatever else is printed there (build
	// progress, programmer output) goes to the IDE's debug console.
	protocol := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		return err
	}
	os.Stdout = w
	defer func() { os.Stdout = protocol }()

	var proxy *dap.Proxy
	proxy = dap.NewProxy(os.Stdin, protocol, dapLaunch)
	go func() {
		s := bufio.NewScanner(r)
		s.Buffer(make([]byte, 64*1024), 1024*1024)
		for s.Scan() {
			proxy.Output("console", s.Text()+"\n")
		}
	}()
	return proxy.Run(context.Background())
}

// dapLaunch prepares a debug session the way 'sigoc gdb' does, from the
// request's 'sigoc gdb' arguments, and starts its RSP server.
func dapLaunch(ctx context.Context, command string, args dap.LaunchArguments, output func(string)) (*dap.Backend, error) {
	if args.Cwd != "" {
		if err := os.Chdir(args.Cwd); err != nil {
			return nil, err
		}
	}
	o := &gdbFlagValues{}
	c := &cobra.Command{Use: "gdb"}
	bindGDBFlags(c, o)
	if err := c.Flags().Parse(args.Args); err != nil {
		return nil, fmt.Errorf("launch arguments: %w", err)
	}
	if o.serverOnly || o.dryRun {
		return nil, errors.New("launch arguments: --server-only and --dry-run don't apply to sigoc dap")
	}
	// Launching programs the target; attaching debugs what it runs.
	if command == "launch" && !c.Flags().Changed("flash") {
		o.flashBefore = true
	}
	// Several sessions may debug the same firmware on several boards.
	o.privateImages = true

	sess, err := prepareGDBSession(ctx, c, c.Flags().Args(), o)
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			sess.cleanup()
		}
	}()

	gdbBin, err := findGDBClient(o.gdbBin, sess.targetMeta)
	if err != nil {
		return nil, err
	}

	targetLost := make(chan string, 1)
	var handlerFactory func() forward.SessionHandler
	if o.noGoroutines {
		handlerFactory = func() forward.SessionHandler { return forward.PassthroughHandler{} }
	} else {
		syms, sErr := middleware.LoadSymbols(sess.elfPath)
		if sErr != nil {
			return nil, sErr
		}
		resume := resumesOnDetach(sess.backend)
		handlerFactory = func() forward.SessionHandler {
			h := middleware.NewHandler(syms)
			h.ResumeOnDetach = resume
			h.OnTargetLost = func(reason string) {
				select {
				case targetLost <- reason:
				default:
				}
			}
			return h
		}
	}

	listen := "127.0.0.1:0"
	if c.Flags().Changed("listen") || c.Flags().Changed("port") {
		listen = sess.listenAddr
	}
	startupTimeout := 10 * time.Second
	if sess.backend == "usb-stub" {
		startupTimeout = 15 * time.Second
	}
	srvCtx, srvCancel := context.WithCancel(context.Background())
	srv, err := forward.Start(srvCtx, forward.Config{
		ListenAddr:     listen,
		RemoteAddr:     sess.remoteAddr,
		Spawner:        sess.spawner,
		StartupTimeout: startupTimeout,
		HandlerFactory: handlerFactory,
	})
	if err != nil {
		srvCancel()
		return nil, err
	}
	go func() { _ = srv.Serve(srvCtx) }()
	output(fmt.Sprintf("Debugging %s with %s on %s\n", filepath.Base(sess.elfPath), sess.backend, srv.ClientConnectAddr()))

	// The proxy renders Go values itself (debugger/dap/values.go): GDB
	// loads no pretty-printers (gdb.py), which would render them first.
	var gdbArgs []string

	// SIGO_DAP_LOG names a file for GDB's DAP log, for debugging the adapter.
	if logFile := os.Getenv("SIGO_DAP_LOG"); logFile != "" {
		gdbArgs = append(gdbArgs, "-iex", "set debug dap-log-file "+logFile)
	}

	ok = true
	return &dap.Backend{
		GDB:        gdbBin,
		GDBArgs:    gdbArgs,
		ELF:        sess.elfPath,
		Target:     srv.ClientConnectAddr(),
		ServerDone: srv.ChildDone(),
		ServerLogs: srv.ChildLogs,
		// QEMU ends with a semihosting program.
		ServerEndsWithProgram: normalizeGDBBackendName(sess.backend) == "qemu",
		TargetLost:            targetLost,
		MainPrefix:            dap.MainPrefix(sess.elfPath),
		ResetCommand:          gdbResetCommand(sess.backend),
		Load:                  sess.load,
		Loaded:                func() { rememberProgrammed(sess.cfg, sess.elfPath) },
		HardwareBreakpoints:   hardwareBreakpointLimit(sess.backend, sess.targetMeta, sess.env),
		Peripherals: sync.OnceValues(func() (any, error) {
			if sess.cpu == "" {
				return nil, errors.New("the target CPU is unknown")
			}
			moduleDir, _ := findModuleRoot(sess.packageDir)
			tdPath, includes, err := builder.FindPlatformTD(context.Background(), moduleDir, sess.packageDir, sess.cpu, sess.tags, sess.env)
			if err != nil {
				return nil, err
			}
			return builder.LoadPeripherals(tdPath, includes, sess.cpu)
		}),
		Sizes: func() dap.Sizes { return sessionSizes(sess.images) },
		Close: func() {
			srvCancel()
			_ = srv.Close()
			sess.cleanup()
		},
	}, nil
}

// resumesOnDetach reports whether the middleware has to resume the target
// when GDB detaches: OpenOCD (upstream) answers a detach without resuming.
func resumesOnDetach(backend string) bool {
	switch normalizeGDBBackendName(backend) {
	case "openocd", "cmsis-dap", "esp-usb-jtag":
		return true
	}
	return false
}

// hardwareBreakpointLimit is how many breakpoints a debug session can have
// when every one is a hardware breakpoint, or 0 for no fixed limit: an
// ESP32, -S2 or -S3 (Xtensa: two instruction breakpoints per core) under an
// upstream OpenOCD, which forces hardware breakpoints because it can't
// write software ones into flash. Espressif's OpenOCD can.
func hardwareBreakpointLimit(backend string, meta *elfimg.TargetMetadata, env map[string]string) int {
	switch normalizeGDBBackendName(backend) {
	case "openocd", "cmsis-dap", "esp-usb-jtag":
	default:
		return 0
	}
	if !isXtensaTarget(meta) {
		return 0
	}
	if bin, ok := programmer.OpenOCDForTarget(meta, env); ok && programmer.IsEspressifOpenOCD(bin) {
		return 0
	}
	return 2
}

// gdbResetCommand is the GDB command that resets the target through the
// backend's server and leaves it halted, or "" if there's none: a
// usb-stub target reboots out of the stub.
func gdbResetCommand(backend string) string {
	switch normalizeGDBBackendName(backend) {
	case "jlink", "probe-rs":
		// Both reset and halt.
		return "monitor reset"
	case "openocd", "cmsis-dap", "esp-usb-jtag":
		return "monitor reset halt"
	case "qemu":
		// QEMU's monitor; the machine stays stopped under GDB.
		return "monitor system_reset"
	}
	return ""
}

// sessionSizes is each of the firmware's images' region and section use,
// as 'sigoc size' reports it, and with several images, their combined use
// of each memory region.
func sessionSizes(images []sessionImage) dap.Sizes {
	var out dap.Sizes
	var reports []*elfimg.SizeReport
	for i, img := range images {
		si := dap.SizeImage{Name: img.name, Path: img.path, Primary: i == 0, Built: img.built}
		meta, err := elfimg.ReadTargetMetadata(img.path)
		var rep *elfimg.SizeReport
		if err == nil {
			rep, err = elfimg.AnalyzeSize(img.path, meta, extraRegionsFromConfig(img.cfg, nil))
		}
		if err != nil {
			si.Error = err.Error()
		} else {
			si.CPU = rep.CPU
			si.Report = rep
			named := *rep
			named.Path = img.name
			if named.Path == "" {
				named.Path = filepath.Base(img.path)
			}
			reports = append(reports, &named)
		}
		out.Images = append(out.Images, si)
	}
	if len(reports) > 0 {
		out.Combined = elfimg.MergeSizeReports(reports)
	}
	return out
}
