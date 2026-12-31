package cimport

import (
	"fmt"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/internal/go/types"
)

// RecordLayout holds exact target byte size, alignment, and per-field byte/bit
// offsets parsed from `clang -Xclang -fdump-record-layouts`.
type RecordLayout struct {
	Tag       string // "struct" or "union"
	Name      string // record name (e.g. "pkt")
	ByteSize  int64
	ByteAlign int64
	Fields    map[string]FieldLayout
}

// FieldLayout records the exact target byte offset and optional bitfield bit
// range for a struct or union field.
type FieldLayout struct {
	ByteOffset int64
	BitOffset  int
	BitWidth   int
}

// parseRecordLayouts parses the stdout of `clang -Xclang -fdump-record-layouts`.
//
// Example Clang 23 output:
//
//	*** Dumping AST Record Layout
//	         0 | struct pkt
//	         0 |   uint8_t type
//	     1:0-2 |   uint8_t flags
//	     1:3-7 |   uint8_t prio
//	         2 |   volatile uint32_t reg
//	         6 |   union pkt::(anonymous at /tmp/test.c:10:5)
//	         6 |     uint32_t u32
//	         6 |     uint8_t[4] bytes
//	        10 |   cb_t func
//	           | [sizeof=14, align=1]
func parseRecordLayouts(dump string) map[string]RecordLayout {
	layouts := make(map[string]RecordLayout)

	var cur *RecordLayout
	var allowedIndents []int
	flush := func() {
		if cur != nil && cur.Name != "" {
			if cur.Tag != "" {
				layouts[cur.Tag+" "+cur.Name] = *cur
			}
			if _, exists := layouts[cur.Name]; !exists {
				layouts[cur.Name] = *cur
			}
		}
		cur = nil
		allowedIndents = nil
	}

	for _, line := range strings.Split(dump, "\n") {
		if strings.HasPrefix(line, "*** Dumping AST Record Layout") {
			flush()
			cur = &RecordLayout{
				ByteSize:  -1,
				ByteAlign: -1,
				Fields:    make(map[string]FieldLayout),
			}
			continue
		}
		if cur == nil {
			continue
		}
		bar := strings.IndexByte(line, '|')
		if bar < 0 {
			continue
		}
		left := strings.TrimSpace(line[:bar])
		rightRaw := line[bar+1:]
		indent := len(rightRaw) - len(strings.TrimLeft(rightRaw, " "))
		right := strings.TrimSpace(rightRaw)

		// Footer: `[sizeof=14, align=1]`
		if strings.HasPrefix(right, "[sizeof=") {
			parseLayoutFooter(right, cur)
			flush()
			continue
		}

		// Record header: `0 | struct pkt`, `0 | union foo`, or (for anonymous
		// typedef structs/unions in Clang 20+) `0 | typedef_name`.
		if cur.Name == "" {
			if strings.HasPrefix(right, "struct ") || strings.HasPrefix(right, "union ") {
				parts := strings.SplitN(right, " ", 2)
				tag := parts[0]
				name := strings.TrimSpace(parts[1])
				// Ignore top-level anonymous record dumps (their fields are also
				// dumped nested inside their enclosing named record with final offsets).
				if strings.Contains(name, "(anonymous") || strings.Contains(name, "(unnamed") {
					cur = nil
					continue
				}
				cur.Tag = tag
				cur.Name = name
				allowedIndents = []int{indent + 2}
			} else if left == "0" && right != "" && !strings.ContainsAny(right, " ()[]*") {
				// Anonymous typedef record (e.g. `typedef struct { ... } Foo;`).
				cur.Tag = ""
				cur.Name = right
				allowedIndents = []int{indent + 2}
			}
			continue
		}

		if left == "" || len(allowedIndents) == 0 {
			continue
		}

		// Pop finished anonymous nested record scopes.
		for len(allowedIndents) > 1 && allowedIndents[len(allowedIndents)-1] > indent {
			allowedIndents = allowedIndents[:len(allowedIndents)-1]
		}
		if indent != allowedIndents[len(allowedIndents)-1] {
			// Skip fields inside named nested structs/unions (they have their
			// own top-level record layout dump and must not shadow outer fields).
			continue
		}

		// Anonymous nested struct/union header: flatten its children into cur.
		if (strings.HasPrefix(right, "struct ") || strings.HasPrefix(right, "union ")) &&
			(strings.Contains(right, "(anonymous") || strings.Contains(right, "(unnamed")) &&
			extractLayoutFieldName(right) == "" {
			allowedIndents = append(allowedIndents, indent+2)
			continue
		}

		fl, ok := parseOffsetSpec(left)
		if !ok {
			continue
		}
		// Extract the field identifier (the last whitespace-separated token on the line).
		fieldName := extractLayoutFieldName(right)
		if fieldName == "" {
			continue
		}
		// Keep the first occurrence if a nested field has the same name as an outer field.
		if _, exists := cur.Fields[fieldName]; !exists {
			cur.Fields[fieldName] = fl
		}
	}
	flush()
	return layouts
}

func parseLayoutFooter(footer string, cur *RecordLayout) {
	footer = strings.TrimPrefix(footer, "[")
	footer = strings.TrimSuffix(footer, "]")
	for _, part := range strings.Split(footer, ",") {
		part = strings.TrimSpace(part)
		if v, ok := strings.CutPrefix(part, "sizeof="); ok {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil {
				cur.ByteSize = n
			}
		} else if v, ok := strings.CutPrefix(part, "align="); ok {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil {
				cur.ByteAlign = n
			}
		}
	}
}

func parseOffsetSpec(s string) (FieldLayout, bool) {
	if colon := strings.IndexByte(s, ':'); colon >= 0 {
		byteOff, err := strconv.ParseInt(strings.TrimSpace(s[:colon]), 10, 64)
		if err != nil {
			return FieldLayout{}, false
		}
		bitSpec := strings.TrimSpace(s[colon+1:])
		dash := strings.IndexByte(bitSpec, '-')
		if dash < 0 {
			b, err := strconv.Atoi(bitSpec)
			if err != nil {
				return FieldLayout{}, false
			}
			return FieldLayout{ByteOffset: byteOff, BitOffset: b, BitWidth: 1}, true
		}
		startBit, err1 := strconv.Atoi(bitSpec[:dash])
		endBit, err2 := strconv.Atoi(bitSpec[dash+1:])
		if err1 != nil || err2 != nil || endBit < startBit {
			return FieldLayout{}, false
		}
		return FieldLayout{
			ByteOffset: byteOff,
			BitOffset:  startBit,
			BitWidth:   endBit - startBit + 1,
		}, true
	}
	byteOff, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return FieldLayout{}, false
	}
	return FieldLayout{ByteOffset: byteOff}, true
}

func extractLayoutFieldName(right string) string {
	fields := strings.Fields(right)
	if len(fields) < 2 {
		return ""
	}
	last := fields[len(fields)-1]
	// Anonymous nested record header lines end with `)` rather than a field name.
	if strings.HasSuffix(last, ")") || strings.ContainsAny(last, "()[]*") {
		return ""
	}
	return last
}

// buildLayoutProbeSource builds a tiny C snippet that forces Clang to lay out
// every complete struct/union in decls so `-fdump-record-layouts` emits their
// exact byte size, alignment, and field/bitfield offsets.
func buildLayoutProbeSource(baseHeader string, decls []CTypeDecl) (string, bool) {
	var b strings.Builder
	b.WriteString(baseHeader)
	b.WriteString("\n")
	count := 0
	seen := make(map[string]bool)
	for _, d := range decls {
		if d.IsOpaque || d.IsTypedef || d.Name == "" {
			continue
		}
		var typeExpr string
		switch d.TagKind {
		case types.CTagStruct:
			typeExpr = "struct " + d.Name
		case types.CTagUnion:
			typeExpr = "union " + d.Name
		case types.CTagNone:
			if len(d.Fields) > 0 {
				typeExpr = d.Name
			} else {
				continue
			}
		default:
			continue
		}
		if seen[typeExpr] {
			continue
		}
		seen[typeExpr] = true
		fmt.Fprintf(&b, "typedef char __sigo_layout_probe_%d[sizeof(%s) + 1];\n", count, typeExpr)
		count++
	}
	return b.String(), count > 0
}
