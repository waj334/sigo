package programmer

import (
	"fmt"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// ByteSize is a size in bytes. target.yaml writes it as a plain integer
// (16384, 0x4000) or with a binary unit: 16K, 16KB and 16KiB all mean
// 16384, and M and G scale by 1024 again, as linker scripts do.
type ByteSize int

// byteSizePattern matches the strings ParseByteSize accepts, for the schema.
const byteSizePattern = `^\s*(0[xX][0-9a-fA-F]+|[0-9]+)\s*([kKmMgG]([iI]?[bB])?|[bB])?\s*$`

var byteUnits = map[string]uint{"": 0, "b": 0, "k": 10, "m": 20, "g": 30}

// ParseByteSize parses an integer with an optional binary unit suffix.
func ParseByteSize(s string) (ByteSize, error) {
	t := strings.TrimSpace(s)
	digits := len(t) - len(strings.TrimLeft(t, "0123456789"))
	if strings.HasPrefix(t, "0x") || strings.HasPrefix(t, "0X") {
		digits = 2 + len(t[2:]) - len(strings.TrimLeft(t[2:], "0123456789abcdefABCDEF"))
	}
	if digits == 0 {
		return 0, fmt.Errorf("invalid size %q: want a number such as 16384 or 16K", s)
	}
	n, err := strconv.ParseUint(t[:digits], 0, 63)
	if err != nil {
		return 0, fmt.Errorf("invalid size %q: %w", s, err)
	}
	unit := strings.ToLower(strings.TrimSpace(t[digits:]))
	if unit != "b" {
		unit = strings.TrimSuffix(strings.TrimSuffix(unit, "b"), "i")
	}
	shift, ok := byteUnits[unit]
	if !ok {
		return 0, fmt.Errorf("invalid size %q: unknown unit %q (use K, M or G)", s, t[digits:])
	}
	if n > uint64(int(^uint(0)>>1))>>shift {
		return 0, fmt.Errorf("invalid size %q: too large", s)
	}
	return ByteSize(n << shift), nil
}

// UnmarshalYAML accepts an integer or a string with a unit.
func (b *ByteSize) UnmarshalYAML(node *yaml.Node) error {
	if node.Kind != yaml.ScalarNode {
		return fmt.Errorf("line %d: a size must be a number such as 16384 or 16K", node.Line)
	}
	v, err := ParseByteSize(node.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", node.Line, err)
	}
	*b = v
	return nil
}
