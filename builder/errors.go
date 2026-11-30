package builder

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var (
	ErrParserError          = errors.New("parser error occurred")
	ErrMultiplePackages     = errors.New("directory contained multiple packages")
	ErrUnexpectedOutputPath = errors.New("unexpected output path provided")
	ErrLinknameAlreadyUsed  = errors.New("encountered duplicate linkname")
	ErrCodeGeneratorError   = errors.New("failed to generate object code")
	ErrCompilerFailed       = errors.New("compiler exited with an error")
)

type rewrittenError struct {
	msg   string
	cause error
}

func (e *rewrittenError) Error() string { return e.msg }
func (e *rewrittenError) Unwrap() error { return e.cause }

// rewriteStagedGoRootError replaces any staged virtual GOROOT file paths in err
// with the underlying real paths under sigoRoot or goRoot (preserving Unwrap).
func rewriteStagedGoRootError(err error, stageDir, sigoRoot, goRoot string) error {
	if err == nil || stageDir == "" {
		return err
	}
	raw := err.Error()
	if !strings.Contains(raw, stageDir) {
		return err
	}

	var out strings.Builder
	rest := raw
	for {
		idx := strings.Index(rest, stageDir)
		if idx < 0 {
			out.WriteString(rest)
			break
		}
		out.WriteString(rest[:idx])
		rest = rest[idx:]

		// Consume path characters up to ':line:col' or whitespace/quotes.
		end := len(stageDir)
		for end < len(rest) {
			ch := rest[end]
			if ch == ':' || ch == '\n' || ch == '\r' || ch == '\t' || ch == ' ' || ch == '"' || ch == '\'' || ch == ')' || ch == ']' {
				// On Windows, allow drive-letter colon right after a single letter, though stageDir is already past drive letter.
				break
			}
			end++
		}
		stagedPath := rest[:end]
		rest = rest[end:]

		realPath := resolveStagedPath(stagedPath, stageDir, sigoRoot, goRoot)
		out.WriteString(realPath)
	}

	rewritten := out.String()
	if rewritten == raw {
		return err
	}
	return &rewrittenError{msg: rewritten, cause: err}
}

func resolveStagedPath(stagedPath, stageDir, sigoRoot, goRoot string) string {
	if resolved, err := filepath.EvalSymlinks(stagedPath); err == nil {
		return resolved
	}
	rel, err := filepath.Rel(stageDir, stagedPath)
	if err != nil || strings.HasPrefix(rel, "..") {
		return stagedPath
	}
	if sigoRoot != "" {
		cand := filepath.Join(sigoRoot, rel)
		if _, statErr := os.Stat(cand); statErr == nil {
			return cand
		}
	}
	if goRoot != "" {
		cand := filepath.Join(goRoot, rel)
		if _, statErr := os.Stat(cand); statErr == nil {
			return cand
		}
	}
	if sigoRoot != "" {
		return filepath.Join(sigoRoot, rel)
	}
	return stagedPath
}
