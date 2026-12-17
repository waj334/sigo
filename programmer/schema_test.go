package programmer

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// TestTargetSchemaCoversConfig checks that every target.yaml field the loader
// knows is in the schema, with a description, at the same place.
func TestTargetSchemaCoversConfig(t *testing.T) {
	schema := roundTrip(t, TargetSchema([]string{"rp2040"}))

	var walk func(rt reflect.Type, node map[string]any, path string)
	walk = func(rt reflect.Type, node map[string]any, path string) {
		for rt.Kind() == reflect.Pointer || rt.Kind() == reflect.Slice || rt.Kind() == reflect.Map {
			rt = rt.Elem()
			if items, ok := node["items"].(map[string]any); ok {
				node = items
			} else if ap, ok := node["additionalProperties"].(map[string]any); ok {
				node = ap
			}
		}
		if rt.Kind() != reflect.Struct {
			return
		}
		props, _ := node["properties"].(map[string]any)
		for i := 0; i < rt.NumField(); i++ {
			f := rt.Field(i)
			name, _, _ := strings.Cut(f.Tag.Get("yaml"), ",")
			if name == "" || name == "-" {
				continue
			}
			p := path + "." + name
			prop, ok := props[name].(map[string]any)
			if !ok {
				t.Errorf("schema lacks %s", p)
				continue
			}
			if prop["description"] == nil {
				t.Errorf("%s has no description (desc tag)", p)
			}
			walk(f.Type, prop, p)
		}
	}
	walk(reflect.TypeOf(TargetConfigFile{}), schema, "")

	props := schema["properties"].(map[string]any)
	core := props["cores"].(map[string]any)["items"].(map[string]any)
	if req, _ := core["required"].([]any); !slices.Contains(req, any("name")) {
		t.Errorf("cores[].name should be required, got %v", core["required"])
	}
	if ex := props["cpu"].(map[string]any)["examples"]; !reflect.DeepEqual(ex, []any{"rp2040"}) {
		t.Errorf("cpu examples = %v", ex)
	}
}

// TestTargetSchemaAcceptsExamples validates every target.yaml under the
// repository's examples against the schema.
func TestTargetSchemaAcceptsExamples(t *testing.T) {
	schema := roundTrip(t, TargetSchema(nil))
	var files []string
	_ = filepath.WalkDir("../examples", func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && (d.Name() == "target.yaml" || d.Name() == "target.yml") {
			files = append(files, path)
		}
		return nil
	})
	if len(files) == 0 {
		t.Skip("no example target.yaml files")
	}
	for _, path := range files {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var doc any
		if err := yaml.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if doc == nil {
			continue
		}
		for _, e := range validate(schema, doc, "") {
			t.Errorf("%s: %s", path, e)
		}
	}

	// And a document the loader would reject.
	bad := map[string]any{"cpu": "rp2040", "float": "fast", "flash": map[string]any{"programer": "uf2"}}
	if errs := validate(schema, bad, ""); len(errs) != 2 {
		t.Errorf("invalid document: got errors %v, want 2 (float enum, unknown flash.programer)", errs)
	}
}

func roundTrip(t *testing.T, v any) map[string]any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// validate checks doc against the subset of JSON Schema TargetSchema emits:
// type, enum, properties, additionalProperties, required and items.
func validate(s map[string]any, doc any, path string) []string {
	var errs []string
	if types, ok := s["type"]; ok && !typeMatches(types, doc) {
		return []string{fmt.Sprintf("%s: %v is not %v", path, doc, types)}
	}
	if enum, ok := s["enum"].([]any); ok && !slices.ContainsFunc(enum, func(e any) bool { return fmt.Sprint(e) == fmt.Sprint(doc) }) {
		errs = append(errs, fmt.Sprintf("%s: %v not in %v", path, doc, enum))
	}
	switch v := doc.(type) {
	case map[string]any:
		props, _ := s["properties"].(map[string]any)
		for k, child := range v {
			if ps, ok := props[k].(map[string]any); ok {
				errs = append(errs, validate(ps, child, path+"."+k)...)
			} else if ap, ok := s["additionalProperties"].(map[string]any); ok {
				errs = append(errs, validate(ap, child, path+"."+k)...)
			} else if s["additionalProperties"] == false {
				errs = append(errs, fmt.Sprintf("%s: unknown key %q", path, k))
			}
		}
		req, _ := s["required"].([]any)
		for _, r := range req {
			if _, ok := v[r.(string)]; !ok {
				errs = append(errs, fmt.Sprintf("%s: missing %q", path, r))
			}
		}
	case map[any]any:
		// yaml.v3 decodes integer keys (dfu.altSettings) this way.
		if ap, ok := s["additionalProperties"].(map[string]any); ok {
			for k, child := range v {
				errs = append(errs, validate(ap, child, fmt.Sprintf("%s.%v", path, k))...)
			}
		}
	case []any:
		if items, ok := s["items"].(map[string]any); ok {
			for i, child := range v {
				errs = append(errs, validate(items, child, fmt.Sprintf("%s[%d]", path, i))...)
			}
		}
	}
	return errs
}

func typeMatches(types any, doc any) bool {
	var list []string
	switch v := types.(type) {
	case string:
		list = []string{v}
	case []any:
		for _, x := range v {
			list = append(list, x.(string))
		}
	}
	for _, typ := range list {
		switch doc.(type) {
		case string:
			if typ == "string" {
				return true
			}
		case int, int64, uint64:
			if typ == "integer" {
				return true
			}
		case float64:
			if typ == "integer" || typ == "number" {
				return true
			}
		case bool:
			if typ == "boolean" {
				return true
			}
		case map[string]any, map[any]any:
			if typ == "object" {
				return true
			}
		case []any:
			if typ == "array" {
				return true
			}
		}
	}
	return false
}
