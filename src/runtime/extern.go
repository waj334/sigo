package runtime

// Compiler is the name of the compiler toolchain that built the running
// binary.
const Compiler = "sigo"

// GOOS is the running program's operating system target. SiGo programs run
// on bare metal.
const GOOS = "none"

// Version returns the SiGo version string.
func Version() string { return "sigo" }

// GOROOT returns the root of the Go tree used to build the program; it is not
// available on the target.
func GOROOT() string { return "" }

// GOMAXPROCS sets the maximum number of CPUs that can be executing
// simultaneously and returns the previous setting. SiGo targets run
// goroutines on a single CPU, so the setting is always 1.
func GOMAXPROCS(n int) int { return 1 }

// NumCPU returns the number of logical CPUs usable by the current process.
func NumCPU() int { return 1 }

// SetFinalizer sets the finalizer associated with obj. The Go runtime does
// not guarantee that finalizers run; the SiGo runtime does not run them.
func SetFinalizer(obj any, finalizer any) {}

// Breakpoint executes a breakpoint trap. It is not supported on SiGo
// targets and does nothing.
func Breakpoint() {}

// Caller, Callers, CallersFrames, FuncForPC and Stack report information
// about the call stack. SiGo binaries carry no symbol or unwind tables, so
// no information is available: Caller reports ok == false, Callers and Stack
// record nothing, and FuncForPC returns nil.

func Caller(skip int) (pc uintptr, file string, line int, ok bool) {
	return 0, "", 0, false
}

func Callers(skip int, pc []uintptr) int { return 0 }

// Stack formats a stack trace of the calling goroutine into buf and returns
// the number of bytes written. No trace is available on SiGo targets.
func Stack(buf []byte, all bool) int { return 0 }

// Frames may be used to get function/file/line information for a slice of
// PC values returned by Callers.
type Frames struct{}

// Frame is the information returned by Frames for each call frame.
type Frame struct {
	PC       uintptr
	Func     *Func
	Function string
	File     string
	Line     int
	Entry    uintptr
}

// CallersFrames takes a slice of PCs returned by Callers and prepares to
// return function/file/line information.
func CallersFrames(callers []uintptr) *Frames { return &Frames{} }

// Next returns a Frame representing the next call frame in the slice of PC
// values. No frames are available on SiGo targets.
func (ci *Frames) Next() (frame Frame, more bool) { return Frame{}, false }

// A Func represents a Go function in the running binary.
type Func struct{ _ [0]byte }

// FuncForPC returns a *Func describing the function that contains the given
// program counter address, or else nil. It always returns nil on SiGo
// targets.
func FuncForPC(pc uintptr) *Func { return nil }

// Name returns the name of the function. It returns "" for a nil *Func.
func (f *Func) Name() string { return "" }

// Entry returns the entry address of the function.
func (f *Func) Entry() uintptr { return 0 }

// FileLine returns the file name and line number of the source code
// corresponding to the program counter pc.
func (f *Func) FileLine(pc uintptr) (file string, line int) { return "", 0 }

// MemStats records statistics about the memory allocator. Fields SiGo does
// not track are zero.
type MemStats struct {
	Alloc         uint64
	TotalAlloc    uint64
	Sys           uint64
	Lookups       uint64
	Mallocs       uint64
	Frees         uint64
	HeapAlloc     uint64
	HeapSys       uint64
	HeapIdle      uint64
	HeapInuse     uint64
	HeapReleased  uint64
	HeapObjects   uint64
	StackInuse    uint64
	StackSys      uint64
	MSpanInuse    uint64
	MSpanSys      uint64
	MCacheInuse   uint64
	MCacheSys     uint64
	BuckHashSys   uint64
	GCSys         uint64
	OtherSys      uint64
	NextGC        uint64
	LastGC        uint64
	PauseTotalNs  uint64
	PauseNs       [256]uint64
	PauseEnd      [256]uint64
	NumGC         uint32
	NumForcedGC   uint32
	GCCPUFraction float64
	EnableGC      bool
	DebugGC       bool
	BySize        [61]struct {
		Size    uint32
		Mallocs uint64
		Frees   uint64
	}
}

// ReadMemStats populates m with memory allocator statistics.
func ReadMemStats(m *MemStats) {
	*m = MemStats{}
	heapSize := uint64(gc.heapEnd - gc.heapBase)
	allocated := uint64(gc.bytesAllocated)
	m.Sys = heapSize
	m.HeapSys = heapSize
	m.Alloc = allocated
	m.HeapAlloc = allocated
	m.HeapInuse = allocated
	m.TotalAlloc = allocated
	if heapSize > allocated {
		m.HeapIdle = heapSize - allocated
	}
	m.EnableGC = true
}

// MemProfileRate controls the fraction of memory allocations that are
// recorded in the memory profile. SiGo does not profile allocations.
var MemProfileRate int = 0

// A MemProfileRecord describes the live objects allocated by a particular
// call sequence (stack trace).
type MemProfileRecord struct {
	AllocBytes, FreeBytes     int64
	AllocObjects, FreeObjects int64
	Stack0                    [32]uintptr
}

// InUseBytes returns the number of bytes in use (AllocBytes - FreeBytes).
func (r *MemProfileRecord) InUseBytes() int64 { return r.AllocBytes - r.FreeBytes }

// InUseObjects returns the number of objects in use (AllocObjects - FreeObjects).
func (r *MemProfileRecord) InUseObjects() int64 { return r.AllocObjects - r.FreeObjects }

// Stack returns the stack trace associated with the record.
func (r *MemProfileRecord) Stack() []uintptr {
	for i, v := range r.Stack0 {
		if v == 0 {
			return r.Stack0[0:i]
		}
	}
	return r.Stack0[0:]
}

// MemProfile returns a profile of memory allocated and freed per allocation
// site. SiGo records no profile: it returns n == 0, ok == true.
func MemProfile(p []MemProfileRecord, inuseZero bool) (n int, ok bool) { return 0, true }

// NumGoroutine returns the number of goroutines that currently exist,
// including the runtime's garbage collector goroutine.
func NumGoroutine() int {
	state := DisableInterrupts()
	n := 0
	if g := headGoroutine; g != nil {
		for {
			n++
			g = g.next
			if g == headGoroutine {
				break
			}
		}
	}
	EnableInterrupts(state)
	return n
}
