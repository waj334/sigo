package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestDebugInfoGoTypeNames checks that DWARF types are named as Go spells
// them and that strings and slices point at their element type, so a
// debugger can show their contents.
func TestDebugInfoGoTypeNames(t *testing.T) {
	const src = `package main

type node struct {
	name string
	kids []*node
	tags map[string]int
	next *node
}

type Celsius float32

var (
	gS    string
	gB    []byte
	gN    *node
	gErr  error
	gAny  any
	gCh   chan int
	gRecv <-chan string
	gM    map[string][]int
	gInts []int
	gC    Celsius
	gI8   int8
	gU    uint
	gU64  uint64
	gF64  float64
	gOK   bool
	gUP   uintptr
	gAnon struct{ x, y int }
	gArr  [4]uint16
)

func main() {
	gS = "s"
	gB = []byte(gS)
	gN = &node{name: gS, tags: map[string]int{}}
	gN.kids = append(gN.kids, gN)
	gErr = nil
	gAny = gN
	gCh = make(chan int)
	gRecv = make(chan string)
	gM = map[string][]int{}
	gInts = append(gInts, 8)
	gC = 1
	gI8 = -1
	gU = 2
	gU64 = 3
	gF64 = 4
	gOK = true
	gUP = 5
	gAnon.x = 6
	gArr[1] = 7
}
`
	md := parseDIMetadata(compileToLLVMIR(t, "gotypes_debuginfo.go", src))

	// Each global's type, as a C declaration of it reads.
	for global, want := range map[string]string{
		"gS":    "string",
		"gB":    "[]uint8",
		"gN":    "main.node*",
		"gErr":  "error",
		"gAny":  "interface {}",
		"gCh":   "chan int",
		"gRecv": "<-chan string",
		"gM":    "map[string][]int",
		"gInts": "[]int",
		"gC":    "main.Celsius",
		"gI8":   "int8",
		"gU":    "uint",
		"gU64":  "uint64",
		"gF64":  "float64",
		"gOK":   "bool",
		"gUP":   "uintptr",
		"gAnon": "struct { x int; y int }",
	} {
		if got := md.globalType(t, global); got != want {
			t.Errorf("type of %s = %q, want %q", global, got, want)
		}
	}

	// Strings and slices: array points at the elements.
	for typ, want := range map[string]string{
		"string":       "uint8*",
		"[]uint8":      "uint8*",
		"[]*main.node": "main.node**",
		"[]int":        "int*",
	} {
		if got := md.memberType(t, typ, "array"); got != want {
			t.Errorf("%s.array is %q, want %q", typ, got, want)
		}
	}
	// A *node inside node is a pointer to node, not to void.
	if got := md.memberType(t, "main.node", "next"); got != "main.node*" {
		t.Errorf("main.node.next is %q, want main.node*", got)
	}
	// Interfaces, maps and channels have the runtime's layout.
	for typ, member := range map[string]string{
		"interface { Error() string }": "valueT",
		"map[string]int":               "keyType",
		"chan int":                     "capacity",
		"interface {}":                 "value",
		"map[string][]int":             "valueType",
	} {
		if md.memberType(t, typ, member) == "" {
			t.Errorf("%s has no member %s", typ, member)
		}
	}
	// bool is a byte wide.
	if !regexp.MustCompile(`!DIBasicType\(name: "bool", size: 8,`).MatchString(md.src) {
		t.Errorf("bool is not 8 bits wide")
	}
}

// diMetadata indexes the debug-info metadata of an LLVM IR module.
type diMetadata struct {
	src   string
	nodes map[string]string // "!12" -> its definition
}

var diNodeRE = regexp.MustCompile(`(?m)^(![0-9]+) = (?:distinct )?(.*)$`)

func parseDIMetadata(ir string) *diMetadata {
	md := &diMetadata{src: ir, nodes: map[string]string{}}
	for _, m := range diNodeRE.FindAllStringSubmatch(ir, -1) {
		md.nodes[m[1]] = m[2]
	}
	return md
}

func diField(node, field string) string {
	m := regexp.MustCompile(`\b` + field + `: ("[^"]*"|![0-9]+|![{][^}]*[}]|[A-Za-z_0-9]+)`).FindStringSubmatch(node)
	if m == nil {
		return ""
	}
	return strings.Trim(m[1], `"`)
}

// typeString renders a type node as a C declaration names it: typedefs,
// structs and base types by name, pointers with a trailing '*'.
func (md *diMetadata) typeString(ref string) string {
	if ref == "" || ref == "null" {
		return "void"
	}
	node := md.nodes[ref]
	switch {
	case strings.HasPrefix(node, "!DIDerivedType(tag: DW_TAG_pointer_type"):
		return md.typeString(diField(node, "baseType")) + "*"
	case strings.HasPrefix(node, "!DIDerivedType(tag: DW_TAG_member"):
		return md.typeString(diField(node, "baseType"))
	}
	return diField(node, "name")
}

// globalType is the type of the global variable named name.
func (md *diMetadata) globalType(t *testing.T, name string) string {
	t.Helper()
	for _, node := range md.nodes {
		if strings.HasPrefix(node, "!DIGlobalVariable(") && diField(node, "name") == name {
			return md.typeString(diField(node, "type"))
		}
	}
	t.Errorf("no global variable %s", name)
	return ""
}

// memberType is the type of member of the struct named typ, or "" if it has
// none.
func (md *diMetadata) memberType(t *testing.T, typ, member string) string {
	t.Helper()
	for _, node := range md.nodes {
		if !strings.HasPrefix(node, "!DICompositeType(tag: DW_TAG_structure_type") || diField(node, "name") != typ {
			continue
		}
		elements := md.nodes[diField(node, "elements")]
		if strings.HasPrefix(diField(node, "elements"), "!{") {
			elements = diField(node, "elements")
		}
		for _, ref := range regexp.MustCompile(`![0-9]+`).FindAllString(elements, -1) {
			if diField(md.nodes[ref], "name") == member {
				return md.typeString(ref)
			}
		}
		return ""
	}
	t.Errorf("no struct type %s", typ)
	return ""
}
