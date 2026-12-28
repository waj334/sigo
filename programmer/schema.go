package programmer

import (
	"reflect"
	"strings"
)

// TargetSchema returns a JSON Schema (draft-07) for target.yaml, generated
// from TargetConfigFile's yaml and desc tags so it can't drift from the
// loader. cpus, if given, are offered as examples for the cpu fields (not an
// enum: a project can import targets the caller doesn't know about).
func TargetSchema(cpus []string) map[string]any {
	g := schemaGen{cpus: cpus}
	root := g.object(reflect.TypeOf(TargetConfigFile{}), "")
	root["$schema"] = "http://json-schema.org/draft-07/schema#"
	root["$id"] = "https://pkg.si-go.dev/sigo/schema/target.json"
	root["title"] = "SiGo target.yaml"
	root["description"] = "Build and device programming settings for sigoc build, flash and gdb."
	return root
}

type schemaGen struct {
	cpus []string
}

// fieldEnums are the closed value sets of string fields, by YAML key path
// (core fields share the top-level paths). The loader rejects anything else.
var fieldEnums = map[string][]any{
	"float":  {"softfp", "hardfp"},
	"gc":     {"default", "none"},
	"safety": {"off", "check", "strict"},
}

// fieldExamples are the usual values of string fields that also take other
// spellings (aliases, any case): offered for completion, not enforced.
var fieldExamples = map[string][]string{
	"opt":             {"0", "1", "2", "3", "s", "z"},
	"flash.erase":     {"sector", "chip", "none"},
	"flash.interface": {"swd", "jtag"},
}

// sizeExamples are the usual values of ByteSize fields.
var sizeExamples = map[string][]string{
	"stackSize":     {"4K", "8K", "16K", "32K"},
	"coroStackSize": {"512", "1K", "2K"},
}

// programmerExamples are the flash drivers plus the debug backends 'sigoc
// gdb' also accepts in flash.programmer.
func programmerExamples() []string {
	out := append([]string{"auto"}, DriverNames()...)
	return append(out, "usb-stub", "esp-usb-jtag", "cmsis-dap")
}

func (g schemaGen) object(t reflect.Type, path string) map[string]any {
	props := map[string]any{}
	var required []string
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		tag := f.Tag.Get("yaml")
		if tag == "-" || tag == "" || !f.IsExported() {
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		key := name
		if path != "" {
			key = path + "." + name
		}
		// Cores repeat the top-level settings: share their enums.
		key = strings.TrimPrefix(key, "cores.")
		prop := g.value(f.Type, key)
		if d := f.Tag.Get("desc"); d != "" {
			prop["description"] = d
		}
		props[name] = prop
		if !strings.Contains(opts, "omitempty") {
			required = append(required, name)
		}
	}
	out := map[string]any{
		"type":                 "object",
		"properties":           props,
		"additionalProperties": false,
	}
	if len(required) > 0 {
		out["required"] = required
	}
	return out
}

func (g schemaGen) value(t reflect.Type, key string) map[string]any {
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t == reflect.TypeFor[ByteSize]() {
		s := map[string]any{
			"type":    []string{"integer", "string"},
			"minimum": 0,
			"pattern": byteSizePattern,
		}
		if examples, ok := sizeExamples[key]; ok {
			s["examples"] = examples
		}
		return s
	}
	switch t.Kind() {
	case reflect.Struct:
		return g.object(t, key)
	case reflect.Slice:
		return map[string]any{"type": "array", "items": g.value(t.Elem(), key)}
	case reflect.Map:
		m := map[string]any{"type": "object", "additionalProperties": g.value(t.Elem(), key)}
		if k := t.Key().Kind(); k >= reflect.Int && k <= reflect.Uint64 {
			// An integer key: decimal or 0x-prefixed hex.
			m["propertyNames"] = map[string]any{"pattern": "^(0[xX][0-9a-fA-F]+|[0-9]+)$"}
		}
		return m
	case reflect.Bool:
		return map[string]any{"type": "boolean"}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return map[string]any{"type": "integer", "minimum": 0}
	case reflect.String:
		s := map[string]any{"type": "string"}
		if enum, ok := fieldEnums[key]; ok {
			s["enum"] = enum
		}
		examples := fieldExamples[key]
		switch key {
		case "opt":
			// YAML reads an unquoted opt: 0 as an integer; the loader takes it.
			s["type"] = []string{"string", "integer"}
		case "cpu":
			examples = g.cpus
		case "flash.programmer":
			examples = programmerExamples()
		}
		if len(examples) > 0 {
			s["examples"] = examples
		}
		return s
	}
	return map[string]any{}
}
