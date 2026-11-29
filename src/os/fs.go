package os

import "errors"

// SiGo targets have no file system. The types and functions below exist so
// that portable code compiles; operations on paths fail with ErrNotExist
// (or ErrUnsupported for operations that would create files).

// Portable analogs of some common system call errors.
var (
	ErrInvalid     = errors.New("invalid argument")
	ErrPermission  = errors.New("permission denied")
	ErrExist       = errors.New("file already exists")
	ErrNotExist    = errors.New("file does not exist")
	ErrClosed      = errors.New("file already closed")
	ErrUnsupported = errors.New("operation not supported")
)

// DevNull is the name of the operating system's "null device".
const DevNull = "/dev/null"

// Flags to OpenFile.
const (
	O_RDONLY int = 0x0
	O_WRONLY int = 0x1
	O_RDWR   int = 0x2
	O_APPEND int = 0x400
	O_CREATE int = 0x40
	O_EXCL   int = 0x80
	O_SYNC   int = 0x101000
	O_TRUNC  int = 0x200
)

// A FileMode represents a file's mode and permission bits.
type FileMode uint32

// The defined file mode bits.
const (
	ModeDir  FileMode = 1 << (32 - 1 - 0)
	ModePerm FileMode = 0777
)

// IsDir reports whether m describes a directory.
func (m FileMode) IsDir() bool { return m&ModeDir != 0 }

// IsRegular reports whether m describes a regular file.
func (m FileMode) IsRegular() bool { return m&ModeDir == 0 }

// Perm returns the Unix permission bits in m.
func (m FileMode) Perm() FileMode { return m & ModePerm }

// A FileInfo describes a file. Unlike Go's, it has no ModTime method: the
// os package cannot depend on time (time depends on runtime, which depends
// on os), and there are no files to report times for.
type FileInfo interface {
	Name() string
	Size() int64
	Mode() FileMode
	IsDir() bool
	Sys() any
}

// A DirEntry is an entry read from a directory.
type DirEntry interface {
	Name() string
	IsDir() bool
	Type() FileMode
	Info() (FileInfo, error)
}

// PathError records an error and the operation and file path that caused it.
type PathError struct {
	Op   string
	Path string
	Err  error
}

func (e *PathError) Error() string { return e.Op + " " + e.Path + ": " + e.Err.Error() }
func (e *PathError) Unwrap() error { return e.Err }

// SyscallError records an error from a specific system call.
type SyscallError struct {
	Syscall string
	Err     error
}

func (e *SyscallError) Error() string { return e.Syscall + ": " + e.Err.Error() }
func (e *SyscallError) Unwrap() error { return e.Err }

// IsExist reports whether err indicates that a file already exists.
func IsExist(err error) bool { return errors.Is(err, ErrExist) }

// IsNotExist reports whether err indicates that a file does not exist.
func IsNotExist(err error) bool { return errors.Is(err, ErrNotExist) }

// IsPermission reports whether err indicates that permission is denied.
func IsPermission(err error) bool { return errors.Is(err, ErrPermission) }

// File represents an open file. No files can be opened on SiGo targets.
type File struct {
	name string
}

// Name returns the name of the file as presented to Open.
func (f *File) Name() string { return f.name }

func (f *File) Read(b []byte) (int, error) {
	return 0, &PathError{Op: "read", Path: f.name, Err: ErrClosed}
}

func (f *File) Write(b []byte) (int, error) {
	return 0, &PathError{Op: "write", Path: f.name, Err: ErrClosed}
}

func (f *File) WriteString(s string) (int, error) {
	return 0, &PathError{Op: "write", Path: f.name, Err: ErrClosed}
}

func (f *File) Close() error {
	return &PathError{Op: "close", Path: f.name, Err: ErrClosed}
}

func (f *File) Stat() (FileInfo, error) {
	return nil, &PathError{Op: "stat", Path: f.name, Err: ErrClosed}
}

// Open opens the named file for reading.
func Open(name string) (*File, error) { return OpenFile(name, O_RDONLY, 0) }

// Create creates or truncates the named file.
func Create(name string) (*File, error) { return OpenFile(name, O_RDWR|O_CREATE|O_TRUNC, 0666) }

// OpenFile is the generalized open call.
func OpenFile(name string, flag int, perm FileMode) (*File, error) {
	return nil, &PathError{Op: "open", Path: name, Err: ErrNotExist}
}

// ReadFile reads the named file and returns the contents.
func ReadFile(name string) ([]byte, error) {
	return nil, &PathError{Op: "open", Path: name, Err: ErrNotExist}
}

// WriteFile writes data to the named file, creating it if necessary.
func WriteFile(name string, data []byte, perm FileMode) error {
	return &PathError{Op: "open", Path: name, Err: ErrUnsupported}
}

// Stat returns a FileInfo describing the named file.
func Stat(name string) (FileInfo, error) {
	return nil, &PathError{Op: "stat", Path: name, Err: ErrNotExist}
}

// Lstat is Stat; there are no symbolic links.
func Lstat(name string) (FileInfo, error) { return Stat(name) }

// ReadDir reads the named directory.
func ReadDir(name string) ([]DirEntry, error) {
	return nil, &PathError{Op: "open", Path: name, Err: ErrNotExist}
}

// Remove removes the named file or directory.
func Remove(name string) error {
	return &PathError{Op: "remove", Path: name, Err: ErrNotExist}
}

// RemoveAll removes path and any children it contains. It returns nil if the
// path does not exist, which on SiGo targets is always.
func RemoveAll(path string) error { return nil }

// Mkdir creates a new directory.
func Mkdir(name string, perm FileMode) error {
	return &PathError{Op: "mkdir", Path: name, Err: ErrUnsupported}
}

// MkdirAll creates a directory named path, along with any necessary parents.
func MkdirAll(path string, perm FileMode) error {
	return &PathError{Op: "mkdir", Path: path, Err: ErrUnsupported}
}

// MkdirTemp creates a new temporary directory.
func MkdirTemp(dir, pattern string) (string, error) {
	return "", &PathError{Op: "mkdirtemp", Path: dir, Err: ErrUnsupported}
}

// CreateTemp creates a new temporary file.
func CreateTemp(dir, pattern string) (*File, error) {
	return nil, &PathError{Op: "createtemp", Path: dir, Err: ErrUnsupported}
}

// TempDir returns the default directory to use for temporary files.
func TempDir() string { return "/tmp" }

// Getwd returns a rooted path name corresponding to the current directory.
func Getwd() (dir string, err error) { return "/", nil }

// Chdir changes the current working directory to the named directory.
func Chdir(dir string) error {
	return &PathError{Op: "chdir", Path: dir, Err: ErrNotExist}
}

// Hostname returns the host name reported by the kernel.
func Hostname() (name string, err error) { return "sigo", nil }
