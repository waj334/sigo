package os

// Args hold the command-line arguments, starting with the program name.
// Bare-metal programs have no command line, so Args is empty.
var Args []string

// The environment. Bare-metal programs start with an empty environment; it
// can be populated with Setenv. It is a small slice of "key=value" pairs
// rather than a map to keep it allocation-free when unused.
var environ []string

// Getenv retrieves the value of the environment variable named by the key.
// It returns the value, which will be empty if the variable is not present.
func Getenv(key string) string {
	v, _ := LookupEnv(key)
	return v
}

// LookupEnv retrieves the value of the environment variable named by the
// key. If the variable is present the value is returned and the boolean is
// true. Otherwise the returned value is empty and the boolean is false.
func LookupEnv(key string) (string, bool) {
	if i := envIndex(key); i >= 0 {
		return environ[i][len(key)+1:], true
	}
	return "", false
}

// Setenv sets the value of the environment variable named by the key.
func Setenv(key, value string) error {
	if len(key) == 0 {
		return &SyscallError{Syscall: "setenv", Err: ErrInvalid}
	}
	for i := 0; i < len(key); i++ {
		if key[i] == '=' || key[i] == 0 {
			return &SyscallError{Syscall: "setenv", Err: ErrInvalid}
		}
	}
	kv := key + "=" + value
	if i := envIndex(key); i >= 0 {
		environ[i] = kv
	} else {
		environ = append(environ, kv)
	}
	return nil
}

// Unsetenv unsets a single environment variable.
func Unsetenv(key string) error {
	if i := envIndex(key); i >= 0 {
		environ = append(environ[:i], environ[i+1:]...)
	}
	return nil
}

// Clearenv deletes all environment variables.
func Clearenv() { environ = environ[:0] }

// Environ returns a copy of strings representing the environment, in the
// form "key=value".
func Environ() []string {
	return append([]string(nil), environ...)
}

func envIndex(key string) int {
	for i, kv := range environ {
		if len(kv) > len(key) && kv[len(key)] == '=' && kv[:len(key)] == key {
			return i
		}
	}
	return -1
}

// Getpid returns the process id of the caller. Bare-metal programs are a
// single process.
func Getpid() int { return 1 }
