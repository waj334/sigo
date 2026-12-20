package main

import (
	"fmt"
	"io"
	"regexp"
	"strings"

	"pkg.si-go.dev/sigo/internal/tdfmt"
)

func sanitizeName(display, fallback string) string {
	r := regexp.MustCompile("[\\n\\s]+")
	name := display
	if name == "" {
		name = fallback
	}

	name = r.ReplaceAllString(name, "")
	name = strings.ReplaceAll(name, "%s", "")
	name = strings.ReplaceAll(name, "[%s]", "")
	name = strings.ReplaceAll(name, "[", "")
	name = strings.ReplaceAll(name, "]", "")
	name = strings.ReplaceAll(name, " ", "")
	name = strings.ReplaceAll(name, "-", "_")
	name = strings.ReplaceAll(name, ":", "_")
	name = strings.ReplaceAll(name, ",", "_")
	name = strings.ReplaceAll(name, ".", "_")

	// Clean up trailing separators.
	for strings.HasSuffix(name, "_") {
		name = strings.TrimSuffix(name, "_")
	}

	return name
}

func sanitizeDescription(description string) string {
	r := regexp.MustCompile("[\\n\\s]+")
	// Replace newlines with spaces
	description = r.ReplaceAllString(description, " ")
	description = strings.TrimSpace(description)
	// Descriptions become TableGen string literals.
	description = strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(description)
	return description
}

// writeFormatted writes the .td source src to out in tablegen-fmt's style.
func writeFormatted(out io.Writer, src string) (int, error) {
	formatted, err := tdfmt.Format([]byte(src))
	if err != nil {
		return 0, fmt.Errorf("formatting generated TableGen: %w", err)
	}
	return out.Write(formatted)
}
