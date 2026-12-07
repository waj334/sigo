package main

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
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
	return description
}

func formatGoIdentifier(identifier string, exported bool) string {
	if len(identifier) == 0 {
		return ""
	}
	if identifier[0] >= '0' && identifier[0] <= '9' {
		if exported {
			return "N" + identifier
		}
		return "n" + identifier
	}
	if exported {
		return strings.ToUpper(identifier[:1]) + identifier[1:]
	}
	return strings.ToLower(identifier[:1]) + identifier[1:]
}

func formatCamelCase(s ...string) string {
	var builder strings.Builder
	first := true
	for _, term := range s {
		if len(term) == 0 {
			continue
		}
		term = strings.ToLower(term)
		if !first {
			// Upper case the following terms.
			term = strings.ToUpper(term[:1]) + term[1:]
		}
		first = false
		builder.WriteString(term)
	}
	return builder.String()
}

func typeForWidth(width int64) (string, error) {
	switch {
	case width <= 8:
		return "uint8", nil
	case width <= 16:
		return "uint16", nil
	case width <= 32:
		return "uint32", nil
	case width <= 64:
		return "uint64", nil
	default:
		return "", errors.New("invalid width")
	}
}

func tagsString(required []string, optional []string) string {
	if len(required) > 0 && len(optional) == 0 {
		return fmt.Sprintf("(%s)", strings.Join(required, " && "))
	}

	if len(required) > 0 && len(optional) > 0 {
		return fmt.Sprintf("(%s) && (%s)", strings.Join(required, " && "), strings.Join(optional, " || "))
	}

	if len(required) == 0 && len(optional) > 0 {
		return fmt.Sprintf("(%s)", strings.Join(optional, " || "))
	}

	return ""
}
