package tdfmt

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFormat(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "records in a list go one per line",
			in: `def P : PeripheralType<"P"> {
  let registers = [
    Register<"CTRL", 0x0, 32, [
      Field<"MODE", 0, 2, ReadWrite, "Mode, [selected]", [ Enum<"A", 0, "a, b">, Enum<"B", 1> ]>,
      Field<"EN", 2, 1, ReadWrite>
    ], "Control">,
    Register<"NONE", 0x4, 32, [
    ], "No fields">,
  ];
}
`,
			want: `def P : PeripheralType<"P"> {
  let registers = [
    Register<"CTRL", 0x0, 32, [
      Field<"MODE", 0, 2, ReadWrite, "Mode, [selected]", [
        Enum<"A", 0, "a, b">,
        Enum<"B", 1>,
      ]>,
      Field<"EN", 2, 1, ReadWrite>,
    ], "Control">,
    Register<"NONE", 0x4, 32, [], "No fields">,
  ];
}
`,
		},
		{
			name: "spacing, indentation and blank lines",
			in:   "\n\n#ifndef X\r\n  #define X\n\nclass   C<int V,string  S=\"s\">:Base<V>{\n    int v=V;   \n\n\n    list<int> l=[1,2,3];\n  bits<4> b = {0,1,0,1};\n}\n\n\n\ndefvar l = [\n      \"a\",\n      \"b\"\n  ];\ndefvar e = [ ];\n#endif\n\n",
			want: `#ifndef X
#define X

class C<int V, string S = "s"> : Base<V> {
  int v = V;

  list<int> l = [ 1, 2, 3 ];
  bits<4> b = {0, 1, 0, 1};
}

defvar l = [
  "a",
  "b",
];
defvar e = [];
#endif
`,
		},
		{
			name: "argument line breaks are kept as continuation lines",
			in: `class Register<string Name, int Offset,
  Bit Alignment = Bit<32>>
        : Object<Name>, ByteRange<Offset, 0>
{
    int count = 1;
}
def V : Variant<"v", Arch,
      "desc", 2> {
  let x = 1;
}
def W : Variant<"w", Arch, "desc", 2>;
`,
			want: `class Register<string Name, int Offset,
    Bit Alignment = Bit<32>>
    : Object<Name>, ByteRange<Offset, 0> {
  int count = 1;
}
def V : Variant<"v", Arch,
    "desc", 2> {
  let x = 1;
}
def W : Variant<"w", Arch, "desc", 2>;
`,
		},
		{
			name: "comments",
			in: `// File header.

def P : T { // Trailing the brace.
      // Leading an item.
  let x = [ // Trailing the bracket.
    A<1> /* after A */
    // Before the closer.
  ];

  /* block
       [ kept as is
  */
}
// At the end.
`,
			want: `// File header.

def P : T { // Trailing the brace.
  // Leading an item.
  let x = [ // Trailing the bracket.
    A<1>, /* after A */
    // Before the closer.
  ];

  /* block
       [ kept as is
  */
}
// At the end.
`,
		},
		{
			name: "statements",
			in: `deftype MyInt=int;
defset list<Rec> All={
def a : Rec;
}
multiclass M<int n>:Base<n>{
def _x : Rec<n>;
defm NAME#_y : Other<n>;
}
defm Foo : M<1>;
let append Tags = ["x"], Y{3...0} = 5 in {
def b : Rec;
}
let Z = 1 in def c : Rec;
foreach i = 0...3 in {
def d#i : Rec<i>;
}
foreach i = {0-1, 5} in def e#i : Rec;
foreach s = ["a","b"] in
def f#s : Rec;
if !eq(X,1) then {
def g : Rec;
} else {
def h : Rec;
}
if !eq(X,1) then def i : Rec;
else def j : Rec;
assert !gt(N, 0), "N must be positive";
dump "value: " # !repr(N);
class Q<int a> {
field bits<8> Inst;
let prepend L = [ 1 ];
defvar t = !add(a,1);
assert !ge(a,0), "a";
code c = [{ return x; }];
dag d = (ops GPR:$rd,   $rs, (sub 1, 2):$x);
int s = L[0];
list<int> sl = L[0...2, 4];
bits<4> r = Inst{7...4};
int f = Rec<1>.Value;
string p = "a" # NAME # "b";
int c2 = !cond(!eq(a,0) : 1, true : 2);
list<int> tl = []<int>;
string ss = "a" "b";
int u = ?;
}
`,
			want: `deftype MyInt = int;
defset list<Rec> All = {
  def a : Rec;
}
multiclass M<int n> : Base<n> {
  def _x : Rec<n>;
  defm NAME # _y : Other<n>;
}
defm Foo : M<1>;
let append Tags = [ "x" ], Y{3...0} = 5 in {
  def b : Rec;
}
let Z = 1 in def c : Rec;
foreach i = 0...3 in {
  def d # i : Rec<i>;
}
foreach i = {0-1, 5} in def e # i : Rec;
foreach s = [ "a", "b" ] in def f # s : Rec;
if !eq(X, 1) then {
  def g : Rec;
} else {
  def h : Rec;
}
if !eq(X, 1) then def i : Rec;
else def j : Rec;
assert !gt(N, 0), "N must be positive";
dump "value: " # !repr(N);
class Q<int a> {
  field bits<8> Inst;
  let prepend L = [ 1 ];
  defvar t = !add(a, 1);
  assert !ge(a, 0), "a";
  code c = [{ return x; }];
  dag d = (ops GPR:$rd, $rs, (sub 1, 2):$x);
  int s = L[0];
  list<int> sl = L[0...2, 4];
  bits<4> r = Inst{7...4};
  int f = Rec<1>.Value;
  string p = "a" # NAME # "b";
  int c2 = !cond(!eq(a, 0) : 1, true : 2);
  list<int> tl = []<int>;
  string ss = "a" "b";
  int u = ?;
}
`,
		},
		{
			name: "trailing comments of adjacent lines align",
			in: `def A : M<"RW1C">;  // one
def LongerName : M<"W1C">;   // two

def B : M<1>;     // alone
`,
			want: `def A : M<"RW1C">;         // one
def LongerName : M<"W1C">; // two

def B : M<1>; // alone
`,
		},
		{
			name: "named arguments and numbers",
			in: `def X : C<1, -2, 0x1F, 0b101, B=3, Name="n">;
def 2X : C<1>;
`,
			want: `def X : C<1, -2, 0x1F, 0b101, B = 3, Name = "n">;
def 2X : C<1>;
`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Format([]byte(tt.in))
			if err != nil {
				t.Fatalf("Format: %v", err)
			}
			if string(got) != tt.want {
				t.Errorf("Format:\n%s\nwant:\n%s", got, tt.want)
			}
			again, err := Format(got)
			if err != nil {
				t.Fatalf("Format (second pass): %v", err)
			}
			if string(again) != string(got) {
				t.Errorf("Format is not idempotent:\n%s\nthen:\n%s", got, again)
			}
		})
	}
}

func TestFormatErrors(t *testing.T) {
	for _, in := range []string{
		"def A : B<1;\n",
		"def A : B<1]>;\n",
		"def A : B<\"x>;\n",
		"/* open\n",
		"/* /* nested */\n",
		"class C { int x = 1 }\n",
		"def A : B<1> {\n",
		"let x = 1 def A;\n",
		"def A : B<[{ x }>;\n",
		"def A : B<\"\x00\">;\n",
	} {
		if _, err := Format([]byte(in)); err == nil {
			t.Errorf("Format(%q) succeeded, want an error", strings.TrimSpace(in))
		}
	}
}

// TestCorpus formats every .td file under $TDFMT_CORPUS (the chip
// repository, say): each must format without error, and formatting must be
// idempotent.
func TestCorpus(t *testing.T) {
	root := os.Getenv("TDFMT_CORPUS")
	if root == "" {
		t.Skip("TDFMT_CORPUS not set")
	}
	n := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || filepath.Ext(path) != ".td" {
			return err
		}
		n++
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		out, err := Format(src)
		if err != nil {
			t.Errorf("%s: %v", path, err)
			return nil
		}
		again, err := Format(out)
		if err != nil {
			t.Errorf("%s (second pass): %v", path, err)
			return nil
		}
		if string(again) != string(out) {
			t.Errorf("%s: formatting is not idempotent", path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d files", n)
}
