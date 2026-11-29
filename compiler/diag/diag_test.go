package diag

import (
	"strings"
	"testing"
)

func TestTranslate(t *testing.T) {
	tests := []struct {
		name, msg, src, at, want string
	}{
		{
			name: "unexpected comma at end of statement",
			msg:  "expected ';', found ','",
			src:  "package p\nimport \"a\", \"b\"\n",
			at:   ",",
			want: "syntax error: unexpected comma at end of statement",
		},
		{
			name: "missing brace after if clause",
			msg:  "expected '{', found newline",
			src:  "package p\nfunc f() {\n\tif x\n\t{\n\t}\n}\n",
			at:   "\n\t{",
			want: "syntax error: unexpected newline, expected { after if clause",
		},
		{
			name: "missing brace after switch clause",
			msg:  "expected '{', found newline",
			src:  "package p\nfunc f() {\n\tswitch x\n\t{\n\t}\n}\n",
			at:   "\n\t{",
			want: "syntax error: missing { after switch clause",
		},
		{
			name: "missing comma in argument list",
			msg:  "missing ',' before newline in argument list",
			want: "syntax error: unexpected newline in argument list; possibly missing comma or )",
		},
		{
			name: "invalid character in identifier",
			msg:  "illegal character U+229B '⊛'",
			src:  "package p\nvar x⊛y int\n",
			at:   "⊛",
			want: "invalid character U+229B '⊛' in identifier",
		},
		{
			name: "newline in string",
			msg:  "string literal not terminated",
			src:  "package p\nvar s = \"abc\nvar t int\n",
			at:   "\"abc",
			want: "newline in string",
		},
		{
			name: "empty rune literal",
			msg:  "illegal rune literal",
			src:  "package p\nvar r = ''\n",
			at:   "''",
			want: "empty rune literal or unescaped '",
		},
		{
			name: "cannot use assignment as value",
			msg:  "expected boolean expression, found assignment (missing parentheses around composite literal?)",
			src:  "package p\nfunc f() {\n\tif a := 10 {\n\t}\n}\n",
			at:   "a := 10",
			want: "syntax error: cannot use a := 10 as value",
		},
		{
			name: "unused label",
			msg:  "label L1 declared and not used",
			want: "label L1 defined and not used",
		},
		{
			name: "continue outside loop",
			msg:  "continue not in for statement",
			want: "continue is not in a loop",
		},
		{
			name: "method hint",
			msg:  "y.do undefined (type *T has no field or method do, but does have method Do)",
			want: "y.do undefined (type *T has no field or method do, but does have Do)",
		},
		{
			name: "field hint unchanged",
			msg:  "y.f undefined (type T has no field or method f, but does have field F)",
			want: "y.f undefined (type T has no field or method f, but does have field F)",
		},
		{
			name: "goto into case clause",
			msg:  "goto L jumps into block",
			src:  "package p\nfunc f(i int) {\n\tgoto L\n\tswitch i {\n\tcase 0:\n\tL:\n\t}\n}\n",
			at:   "goto",
			want: "goto L jumps into block starting at x.go:5",
		},
		{
			name: "untouched",
			msg:  "undefined: x",
			want: "undefined: x",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			off := -1
			var src []byte
			if tc.src != "" {
				src = []byte(tc.src)
				off = strings.Index(tc.src, tc.at)
				if off < 0 {
					t.Fatalf("marker %q not in source", tc.at)
				}
			}
			if got := Translate(tc.msg, "dir/x.go", src, off); got != tc.want {
				t.Errorf("Translate(%q) = %q, want %q", tc.msg, got, tc.want)
			}
		})
	}
}

func TestHelpers(t *testing.T) {
	if !IsCascade("expected '}', found 'EOF'") || IsCascade("expected '}', found ')'") {
		t.Error("IsCascade")
	}
	if !IsRecoverableParseError("expected at most 2 expressions") || IsRecoverableParseError("expected operand, found '}'") {
		t.Error("IsRecoverableParseError")
	}
	all := []string{"invalid break label L", "label L declared and not used", "label M declared and not used"}
	if !RedundantLabelError(all[1], all) || RedundantLabelError(all[2], all) {
		t.Error("RedundantLabelError")
	}
	if file, line, col := splitPos("/a/b.go:12:3"); file != "/a/b.go" || line != 12 || col != 3 {
		t.Errorf("splitPos = %q %d %d", file, line, col)
	}
}
