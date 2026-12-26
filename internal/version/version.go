package version

import (
	"fmt"
	goversion "go/version"
	"runtime"
	"runtime/debug"
	"strings"
)

// Variables populated via -ldflags "-X pkg.si-go.dev/sigo/internal/version.Version=..."
var (
	Version   = "dev"
	Commit    = ""
	BuildDate = ""
	// BuildMode is "release" or "debug", set by the Makefile; empty for a
	// plain go build.
	BuildMode = ""
)

type Info struct {
	Version       string `json:"version"`
	Commit        string `json:"commit,omitempty"`
	BuildDate     string `json:"buildDate,omitempty"`
	BuildMode     string `json:"buildMode,omitempty"`
	GoVersion     string `json:"goVersion"`
	GoLangVersion string `json:"goLangVersion,omitempty"`
	Platform      string `json:"platform"`
}

func Resolve() Info {
	ver := strings.TrimSpace(Version)
	commit := strings.TrimSpace(Commit)
	date := strings.TrimSpace(BuildDate)
	dirty := false

	if bi, ok := debug.ReadBuildInfo(); ok {
		if (ver == "" || ver == "dev") && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
			ver = bi.Main.Version
		}
		for _, s := range bi.Settings {
			switch s.Key {
			case "vcs.revision":
				if commit == "" && s.Value != "" {
					commit = s.Value
					if len(commit) > 12 {
						commit = commit[:12]
					}
				}
			case "vcs.time":
				if date == "" {
					date = s.Value
				}
			case "vcs.modified":
				if s.Value == "true" {
					dirty = true
				}
			}
		}
	}
	if ver == "" {
		ver = "dev"
	}
	if dirty && commit != "" && !strings.HasSuffix(commit, "-dirty") && !strings.HasSuffix(ver, "-dirty") {
		commit += "-dirty"
	}

	goVer := runtime.Version()
	return Info{
		Version:       ver,
		Commit:        commit,
		BuildDate:     date,
		BuildMode:     strings.TrimSpace(BuildMode),
		GoVersion:     goVer,
		GoLangVersion: langVersion(goVer),
		Platform:      runtime.GOOS + "/" + runtime.GOARCH,
	}
}

// langVersion returns the maximum Go language syntax version (e.g. "go1.27")
// supported by a compiler built with the given Go toolchain version string.
func langVersion(goVer string) string {
	v := strings.TrimSpace(goVer)
	if rest, ok := strings.CutPrefix(v, "devel "); ok {
		v = strings.TrimSpace(rest)
	}
	if i := strings.IndexAny(v, " -"); i >= 0 {
		v = v[:i]
	}
	return goversion.Lang(v)
}

func hasCommitInVersion(ver, commit string) bool {
	if commit == "" {
		return true
	}
	baseCommit := strings.TrimSuffix(commit, "-dirty")
	return baseCommit != "" && strings.Contains(ver, baseCommit)
}

// Short returns a compact version stamp suitable for embedding in .sigo.target.
func Short() string {
	info := Resolve()
	if !hasCommitInVersion(info.Version, info.Commit) {
		return fmt.Sprintf("%s (%s)", info.Version, info.Commit)
	}
	return info.Version
}

// Full returns a human-readable multi-field version string for CLI display.
func Full() string {
	info := Resolve()
	var parts []string
	parts = append(parts, info.Version)
	if !hasCommitInVersion(info.Version, info.Commit) {
		parts = append(parts, "("+info.Commit+")")
	}
	if info.GoLangVersion != "" {
		parts = append(parts, info.GoLangVersion)
	}
	if info.BuildDate != "" {
		parts = append(parts, "built "+info.BuildDate)
	}
	parts = append(parts, info.Platform)
	if info.BuildMode == "debug" {
		parts = append(parts, "(debug build)")
	}
	return strings.Join(parts, " ")
}
