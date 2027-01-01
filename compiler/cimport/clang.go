package cimport

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/internal/go/types"
)

type clangLoc struct {
	File         string    `json:"file"`
	Line         int       `json:"line"`
	Col          int       `json:"col"`
	IncludedFrom *clangLoc `json:"includedFrom"`
	ExpansionLoc *clangLoc `json:"expansionLoc"`
	SpellingLoc  *clangLoc `json:"spellingLoc"`
}

type clangQualType struct {
	QualType          string `json:"qualType"`
	DesugaredQualType string `json:"desugaredQualType"`
	TypeAliasDeclID   string `json:"typeAliasDeclId"`
}

type clangNode struct {
	ID                 string          `json:"id"`
	Kind               string          `json:"kind"`
	Name               string          `json:"name"`
	MangledName        string          `json:"mangledName"`
	StorageClass       string          `json:"storageClass"`
	TagUsed            string          `json:"tagUsed"`
	CompleteDefinition bool            `json:"completeDefinition"`
	IsImplicit         bool            `json:"isImplicit"`
	IsBitfield         bool            `json:"isBitfield"`
	IsTagOwned         bool            `json:"isTagOwned"`
	Inline             bool            `json:"inline"`
	Variadic           bool            `json:"variadic"`
	Value              json.RawMessage `json:"value"`
	Loc                *clangLoc       `json:"loc"`
	Type               *clangQualType  `json:"type"`
	Decl               *clangNode      `json:"decl"`
	Inner              []clangNode     `json:"inner"`
}

type locTracker struct {
	file string
	line int
}

func (lt *locTracker) update(loc *clangLoc) (string, int) {
	if loc == nil {
		return lt.file, lt.line
	}
	if loc.SpellingLoc != nil {
		if loc.SpellingLoc.File != "" {
			lt.file = loc.SpellingLoc.File
		}
		if loc.SpellingLoc.Line > 0 {
			lt.line = loc.SpellingLoc.Line
		}
		return lt.file, lt.line
	}
	if loc.ExpansionLoc != nil {
		if loc.ExpansionLoc.File != "" {
			lt.file = loc.ExpansionLoc.File
		}
		if loc.ExpansionLoc.Line > 0 {
			lt.line = loc.ExpansionLoc.Line
		}
		return lt.file, lt.line
	}
	if loc.File != "" {
		lt.file = loc.File
	}
	if loc.Line > 0 {
		lt.line = loc.Line
	}
	return lt.file, lt.line
}

// parseClangAST extracts types, structs, unions, enums, functions, and global
// variables from the JSON output of `clang -Xclang -ast-dump=json`.
func parseClangAST(jsonData []byte, ptrSize int64) (*ImportedPackage, error) {
	var root clangNode
	if err := json.Unmarshal(jsonData, &root); err != nil {
		return nil, fmt.Errorf("parsing clang JSON AST: %w", err)
	}
	if ptrSize <= 0 {
		ptrSize = 4
	}

	out := &ImportedPackage{
		PointerSize: ptrSize,
	}
	lt := &locTracker{}

	// Track named records/typedefs/funcs/vars/consts by index so later complete
	// definitions supersede earlier forward declarations.
	recordIdx := make(map[string]int) // key: "struct name" or "union name"
	typedefIdx := make(map[string]int)
	funcIdx := make(map[string]int)
	varIdx := make(map[string]int)
	constSeen := make(map[string]bool)

	// Collect anonymous records defined just before a TypedefDecl
	// (e.g. `typedef struct { int x; } foo_t;`).
	anonRecords := make(map[string]*clangNode) // node.ID -> *clangNode
	anonRecordOrder := make([]*clangNode, 0)
	anonEnums := make(map[string]*clangNode)

	for i := range root.Inner {
		n := &root.Inner[i]
		file, line := lt.update(n.Loc)
		if n.IsImplicit {
			continue
		}

		switch n.Kind {
		case "RecordDecl":
			if n.Name == "" {
				anonRecords[n.ID] = n
				anonRecordOrder = append(anonRecordOrder, n)
				continue
			}
			decl := extractRecordDecl(n, file, line, ptrSize)
			key := n.TagUsed + " " + n.Name
			if prev, exists := recordIdx[key]; exists {
				// Replace forward declaration with complete definition.
				if !decl.IsOpaque {
					out.Types[prev] = decl
				}
			} else {
				recordIdx[key] = len(out.Types)
				out.Types = append(out.Types, decl)
			}

		case "EnumDecl":
			if n.Name == "" {
				anonEnums[n.ID] = n
			} else {
				// Register named enum as an int32-backed named type.
				enumDecl := CTypeDecl{
					Name:       n.Name,
					TagKind:    types.CTagEnum,
					ByteSize:   4,
					ByteAlign:  4,
					Underlying: &CTypeRef{Kind: KindInt32, CQualType: "int"},
					HeaderFile: file,
					HeaderLine: line,
				}
				key := "enum " + n.Name
				if _, exists := recordIdx[key]; !exists {
					recordIdx[key] = len(out.Types)
					out.Types = append(out.Types, enumDecl)
				}
			}
			extractEnumConstants(n, file, line, n.Name, constSeen, &out.Consts)

		case "TypedefDecl":
			if n.Name == "" || n.Type == nil {
				continue
			}
			// Check if this typedef names an immediately preceding anonymous struct/union:
			// `typedef struct { ... } foo_t;`
			if handled := tryHandleAnonRecordTypedef(n, file, line, ptrSize, anonRecords, anonRecordOrder, typedefIdx, out); handled {
				continue
			}
			// Check if this typedef is `typedef struct foo foo;` (same-name typedef of a tag).
			qt := strings.TrimSpace(n.Type.QualType)
			if qt == "struct "+n.Name || qt == "union "+n.Name || qt == "enum "+n.Name {
				// Tag already carries the name; nothing extra needed unless tag isn't present yet.
				if _, exists := recordIdx[qt]; exists {
					continue
				}
			}

			ref := parseQualType(n.Type.QualType, n.Type.DesugaredQualType, ptrSize)
			decl := CTypeDecl{
				Name:       n.Name,
				IsTypedef:  true,
				ByteSize:   -1,
				ByteAlign:  -1,
				Underlying: &ref,
				HeaderFile: file,
				HeaderLine: line,
			}
			if prev, exists := typedefIdx[n.Name]; exists {
				out.Types[prev] = decl
			} else {
				typedefIdx[n.Name] = len(out.Types)
				out.Types = append(out.Types, decl)
			}

		case "FunctionDecl":
			if n.Name == "" || n.Type == nil {
				continue
			}
			fn := extractFuncDecl(n, file, line, ptrSize)
			if prev, exists := funcIdx[fn.Name]; exists {
				// Merge inline/definition attributes if a later redecl adds body/inline.
				if fn.IsInline {
					out.Funcs[prev].IsInline = true
				}
				if fn.IsStatic {
					out.Funcs[prev].IsStatic = true
				}
				if fn.HasBody {
					out.Funcs[prev].HasBody = true
					out.Funcs[prev].HeaderFile = fn.HeaderFile
					out.Funcs[prev].HeaderLine = fn.HeaderLine
				}
				if len(fn.Params) > 0 && len(out.Funcs[prev].Params) == 0 {
					mergedInline := out.Funcs[prev].IsInline
					mergedStatic := out.Funcs[prev].IsStatic
					mergedBody := out.Funcs[prev].HasBody
					out.Funcs[prev] = fn
					out.Funcs[prev].IsInline = out.Funcs[prev].IsInline || mergedInline
					out.Funcs[prev].IsStatic = out.Funcs[prev].IsStatic || mergedStatic
					out.Funcs[prev].HasBody = out.Funcs[prev].HasBody || mergedBody
				}
			} else {
				funcIdx[fn.Name] = len(out.Funcs)
				out.Funcs = append(out.Funcs, fn)
			}

		case "VarDecl":
			if n.Name == "" || n.Type == nil {
				continue
			}
			// Only expose extern or file-scope non-static variables (mark static as Hidden).
			vd := extractVarDecl(n, file, line, ptrSize)
			if prev, exists := varIdx[vd.Name]; exists {
				if vd.HasDefinition || !out.Vars[prev].HasDefinition {
					out.Vars[prev] = vd
				}
			} else {
				varIdx[vd.Name] = len(out.Vars)
				out.Vars = append(out.Vars, vd)
			}
		}
	}

	return out, nil
}

func tryHandleAnonRecordTypedef(
	td *clangNode,
	file string,
	line int,
	ptrSize int64,
	anonRecords map[string]*clangNode,
	anonRecordOrder []*clangNode,
	typedefIdx map[string]int,
	out *ImportedPackage,
) bool {
	qt := strings.TrimSpace(td.Type.QualType)
	if strings.HasPrefix(qt, "enum ") {
		return false
	}
	// Find referenced anonymous RecordDecl via inner RecordType->decl.id (Clang 20
	// emits `qualType: "struct <TypedefName>"` with `isTagOwned: true` and `decl.id`
	// pointing to the preceding anonymous RecordDecl) or older `(unnamed ...)` form.
	var rec *clangNode
	var findRef func(nodes []clangNode)
	findRef = func(nodes []clangNode) {
		for i := range nodes {
			if rec != nil {
				return
			}
			if nodes[i].Decl != nil && nodes[i].Decl.ID != "" {
				if r, ok := anonRecords[nodes[i].Decl.ID]; ok {
					rec = r
					return
				}
			}
			if nodes[i].ID != "" {
				if r, ok := anonRecords[nodes[i].ID]; ok {
					rec = r
					return
				}
			}
			findRef(nodes[i].Inner)
		}
	}
	findRef(td.Inner)
	if rec == nil && (strings.Contains(qt, "(unnamed ") || strings.Contains(qt, "(anonymous ")) && len(anonRecordOrder) > 0 {
		rec = anonRecordOrder[len(anonRecordOrder)-1]
	}
	if rec == nil {
		return false
	}
	decl := extractRecordDecl(rec, file, line, ptrSize)
	decl.Name = td.Name
	decl.IsTypedef = false
	decl.TagKind = types.CTagNone // typedef of anonymous struct/union: refer as `Name`, not `struct Name`
	if prev, exists := typedefIdx[td.Name]; exists {
		out.Types[prev] = decl
	} else {
		typedefIdx[td.Name] = len(out.Types)
		out.Types = append(out.Types, decl)
	}
	return true
}

func extractRecordDecl(n *clangNode, file string, line int, ptrSize int64) CTypeDecl {
	tagKind := types.CTagStruct
	isUnion := n.TagUsed == "union"
	if isUnion {
		tagKind = types.CTagUnion
	}
	decl := CTypeDecl{
		Name:       n.Name,
		TagKind:    tagKind,
		IsUnion:    isUnion,
		IsOpaque:   !n.CompleteDefinition,
		ByteSize:   -1,
		ByteAlign:  -1,
		HeaderFile: file,
		HeaderLine: line,
	}
	if !n.CompleteDefinition {
		return decl
	}

	// Collect nested anonymous records inside this RecordDecl so unnamed
	// fields (anonymous nested structs/unions) resolve cleanly.
	nestedAnon := make(map[string]*clangNode)
	var nestedOrder []*clangNode

	for i := range n.Inner {
		child := &n.Inner[i]
		switch child.Kind {
		case "PackedAttr":
			decl.Packed = true
		case "RecordDecl":
			if child.Name == "" && child.CompleteDefinition {
				nestedAnon[child.ID] = child
				nestedOrder = append(nestedOrder, child)
			}
		case "FieldDecl":
			// Clang marks the synthesized FieldDecl for an anonymous nested
			// struct/union (`union { ... };`) with isImplicit=true and name="".
			if child.IsImplicit && child.Name != "" {
				continue
			}
			fld := extractFieldDecl(child, file, line, ptrSize, nestedOrder)
			decl.Fields = append(decl.Fields, fld)
		}
	}
	return decl
}

func extractFieldDecl(n *clangNode, parentFile string, parentLine int, ptrSize int64, nestedAnon []*clangNode) CFieldDecl {
	fline := parentLine
	if n.Loc != nil && n.Loc.Line > 0 {
		fline = n.Loc.Line
	}
	var tref CTypeRef
	var isVolatile, isConstPtr bool
	if n.Type != nil {
		qt := strings.TrimSpace(n.Type.QualType)
		if (strings.Contains(qt, "(unnamed ") || strings.Contains(qt, "(anonymous ")) && len(nestedAnon) > 0 {
			// Match anonymous nested struct/union (most recent matching tag).
			var match *clangNode
			wantUnion := strings.Contains(qt, "union ")
			for i := len(nestedAnon) - 1; i >= 0; i-- {
				if (nestedAnon[i].TagUsed == "union") == wantUnion {
					match = nestedAnon[i]
					break
				}
			}
			if match != nil {
				sub := extractRecordDecl(match, parentFile, fline, ptrSize)
				kind := KindStruct
				if sub.IsUnion {
					kind = KindUnion
				}
				tref = CTypeRef{
					Kind:      kind,
					Fields:    sub.Fields,
					CQualType: qt,
				}
			} else {
				tref = parseQualType(n.Type.QualType, n.Type.DesugaredQualType, ptrSize)
			}
		} else {
			tref = parseQualType(n.Type.QualType, n.Type.DesugaredQualType, ptrSize)
		}
		isVolatile = tref.IsVolatile || hasQualifier(n.Type.QualType, "volatile")
		isConstPtr = tref.IsConst
	}

	fld := CFieldDecl{
		Name:       n.Name,
		Type:       tref,
		Anonymous:  n.Name == "",
		Volatile:   isVolatile,
		ConstPtr:   isConstPtr,
		ByteOffset: -1,
		HeaderFile: parentFile,
		HeaderLine: fline,
	}
	if n.IsBitfield {
		if bw, ok := extractConstInt(n.Inner); ok {
			fld.BitWidth = int(bw)
		}
	}
	return fld
}

func extractEnumConstants(n *clangNode, file string, line int, enumName string, seen map[string]bool, out *[]CConstDecl) {
	var nextVal int64
	for i := range n.Inner {
		child := &n.Inner[i]
		if child.Kind != "EnumConstantDecl" || child.Name == "" {
			continue
		}
		if v, ok := extractConstInt(child.Inner); ok {
			nextVal = v
		}
		if !seen[child.Name] {
			seen[child.Name] = true
			cline := line
			if child.Loc != nil && child.Loc.Line > 0 {
				cline = child.Loc.Line
			}
			*out = append(*out, CConstDecl{
				Name:       child.Name,
				Kind:       ConstInt,
				IntVal:     nextVal,
				TypeName:   enumName,
				HeaderFile: file,
				HeaderLine: cline,
			})
		}
		nextVal++
	}
}

func extractConstInt(nodes []clangNode) (int64, bool) {
	for i := range nodes {
		n := &nodes[i]
		if (n.Kind == "ConstantExpr" || n.Kind == "IntegerLiteral" || n.Kind == "CharacterLiteral") && len(n.Value) > 0 {
			if v, ok := parseJSONInt64(n.Value); ok {
				return v, true
			}
		}
		if v, ok := extractConstInt(n.Inner); ok {
			return v, true
		}
	}
	return 0, false
}

func parseJSONInt64(raw json.RawMessage) (int64, bool) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64); err == nil {
			return v, true
		}
		return 0, false
	}
	var n int64
	if err := json.Unmarshal(raw, &n); err == nil {
		return n, true
	}
	return 0, false
}

func extractFuncDecl(n *clangNode, file string, line int, ptrSize int64) CFuncDecl {
	retQual := extractFuncReturnQualType(n.Type.QualType)
	retDesug := extractFuncReturnQualType(n.Type.DesugaredQualType)
	var retRef *CTypeRef
	if retQual != "" && retQual != "void" && retDesug != "void" {
		r := parseQualType(retQual, retDesug, ptrSize)
		if r.Kind != KindVoid {
			retRef = &r
		}
	}

	var params []CParamDecl
	var fnNoEscape bool
	var hasBody bool
	var asmLabel string
	for i := range n.Inner {
		child := &n.Inner[i]
		switch child.Kind {
		case "CompoundStmt":
			hasBody = true
		case "ParmVarDecl":
			var pt CTypeRef
			var pConstPtr, pNoEscape bool
			if child.Type != nil {
				pt = parseQualType(child.Type.QualType, child.Type.DesugaredQualType, ptrSize)
				pConstPtr = pt.IsConst
			}
			for j := range child.Inner {
				if child.Inner[j].Kind == "NoEscapeAttr" {
					pNoEscape = true
				}
			}
			if isKnownNoEscapeLibcFunc(n.Name) && (pt.Kind == KindPointer || pt.Kind == KindVoidPtr) {
				pNoEscape = true
			}
			params = append(params, CParamDecl{
				Name:     child.Name,
				Type:     pt,
				ConstPtr: pConstPtr,
				NoEscape: pNoEscape,
			})
		case "NoEscapeAttr":
			fnNoEscape = true
		case "AsmLabelAttr":
			// Preserve explicit __asm__("sym") link names if present.
			if child.Name != "" {
				asmLabel = child.Name
			}
		}
	}

	linkName := n.Name
	if asmLabel != "" {
		linkName = asmLabel
	} else if n.MangledName != "" {
		linkName = n.MangledName
	}

	return CFuncDecl{
		Name:       n.Name,
		LinkName:   linkName,
		Params:     params,
		Result:     retRef,
		Variadic:   n.Variadic,
		IsStatic:   n.StorageClass == "static",
		IsInline:   n.Inline,
		HasBody:    hasBody,
		NoEscape:   fnNoEscape,
		HeaderFile: file,
		HeaderLine: line,
		CRetType:   retQual,
	}
}

func isKnownNoEscapeLibcFunc(name string) bool {
	switch name {
	case "snprintf", "vsnprintf", "sprintf", "vsprintf", "printf", "vprintf",
		"strlen", "strnlen", "strcmp", "strncmp", "strchr", "strrchr", "strstr",
		"memcpy", "memmove", "memset", "memcmp", "memchr", "bzero":
		return true
	}
	return false
}

func extractVarDecl(n *clangNode, file string, line int, ptrSize int64) CVarDecl {
	tref := parseQualType(n.Type.QualType, n.Type.DesugaredQualType, ptrSize)
	return CVarDecl{
		Name:          n.Name,
		LinkName:      n.Name,
		Type:          tref,
		Volatile:      tref.IsVolatile || hasQualifier(n.Type.QualType, "volatile"),
		Const:         tref.IsConst || hasQualifier(n.Type.QualType, "const"),
		IsStatic:      n.StorageClass == "static",
		HasDefinition: n.StorageClass != "extern",
		HeaderFile:    file,
		HeaderLine:    line,
	}
}

// stripAttributes removes balanced `__attribute__((...))` annotations anywhere
// in a Clang qualType without truncating surrounding parameter lists.
func stripAttributes(s string) string {
	for {
		idx := strings.Index(s, "__attribute__")
		if idx < 0 {
			return strings.TrimSpace(s)
		}
		j := idx + len("__attribute__")
		for j < len(s) && (s[j] == ' ' || s[j] == '\t') {
			j++
		}
		if j >= len(s) || s[j] != '(' {
			// Malformed/unparenthesized attribute; cut to end as fallback.
			return strings.TrimSpace(s[:idx])
		}
		depth := 0
		end := j
		for end < len(s) {
			if s[end] == '(' {
				depth++
			} else if s[end] == ')' {
				depth--
				if depth == 0 {
					end++
					break
				}
			}
			end++
		}
		s = strings.TrimSpace(s[:idx] + " " + s[end:])
	}
}

// extractFuncReturnQualType extracts the return type prefix from a Clang
// function qualType like `int (const char *, struct stat *)` or
// `void (*)(int) (int)` -> `int` / `void (*)(int)`.
func extractFuncReturnQualType(qt string) string {
	qt = stripAttributes(qt)
	if qt == "" {
		return ""
	}
	// Walk backward from the final ')' to locate the matching '(' of the
	// function parameter list.
	if !strings.HasSuffix(qt, ")") {
		return ""
	}
	depth := 0
	for i := len(qt) - 1; i >= 0; i-- {
		switch qt[i] {
		case ')':
			depth++
		case '(':
			depth--
			if depth == 0 {
				return strings.TrimSpace(qt[:i])
			}
		}
	}
	return ""
}

// parseQualType parses a Clang qualType (and optional desugaredQualType) into
// a structured CTypeRef.
func isVAListQualType(s string) bool {
	s = strings.TrimSpace(s)
	switch s {
	case "va_list", "__builtin_va_list", "__gnuc_va_list",
		"struct __va_list", "struct __va_list_tag",
		"struct __va_list_tag[1]", "struct __va_list_tag *":
		return true
	}
	return false
}

func parseQualType(qualType, desugared string, ptrSize int64) CTypeRef {
	raw := strings.TrimSpace(qualType)
	des := strings.TrimSpace(desugared)
	if raw == "" {
		raw = des
	}
	if isVAListQualType(raw) || isVAListQualType(des) {
		return CTypeRef{
			Kind:      KindVAList,
			CQualType: raw,
		}
	}
	ref := parseSingleQualType(raw, ptrSize)
	ref.CQualType = raw
	if ref.Kind == KindNamed && des != "" && des != raw {
		dref := parseSingleQualType(des, ptrSize)
		// If the raw type string did not parse as a clean identifier (e.g. it
		// contained Clang nullability/address-space/attribute annotations),
		// fall back to the desugared type directly.
		if strings.ContainsAny(ref.Name, " *()[]") {
			dref.CQualType = raw
			return dref
		}
		// Check if the underlying desugared type is a primitive scalar, void*,
		// char*, or function pointer so callers/metadata know the exact C kind,
		// while preserving named struct/union/enum/typedef names.
		if dref.IsCharPtr {
			ref.IsCharPtr = true
		}
		if dref.IsVolatile {
			ref.IsVolatile = true
		}
		if dref.IsConst {
			ref.IsConst = true
		}
	}
	return ref
}

func parseSingleQualType(qt string, ptrSize int64) CTypeRef {
	s := stripAttributes(qt)

	// Peel trailing qualifiers first so pointer types like `const T *` preserve
	// leading `const`/`volatile` on the pointee instead of stripping it as a
	// top-level pointer qualifier.
	s, _, ptrVolatile := peelTrailingQualifiers(s)

	// Pointer type: `T *` (or `T *restrict`, `T *const`, `const T *`).
	if strings.HasSuffix(s, "*") && !strings.Contains(s, "(*") {
		baseStr := strings.TrimSpace(s[:len(s)-1])
		base, baseConst, baseVol := peelQualifiers(baseStr)
		if base == "void" {
			return CTypeRef{
				Kind:       KindVoidPtr,
				IsConst:    baseConst,
				IsVolatile: ptrVolatile || baseVol,
			}
		}
		elem := parseSingleQualType(baseStr, ptrSize)
		return CTypeRef{
			Kind:       KindPointer,
			Elem:       &elem,
			IsConst:    baseConst || elem.IsConst,
			IsVolatile: ptrVolatile || baseVol,
			IsCharPtr:  isCharElem(base, elem),
		}
	}

	isVolatile := ptrVolatile
	isConst := false
	// Peel remaining leading/trailing qualifiers for non-pointer types.
	var leadVol bool
	s, isConst, leadVol = peelQualifiers(s)
	isVolatile = isVolatile || leadVol

	// Function pointer: `ret (*)(args...)` or `ret (* const)(args...)`.
	if fnRef, ok := tryParseFuncPtrQualType(s, ptrSize); ok {
		fnRef.IsConst = isConst
		fnRef.IsVolatile = isVolatile
		return fnRef
	}

	// Array type: `T[N]` or `T[]`.
	if strings.HasSuffix(s, "]") {
		if lb := findMatchingBracket(s); lb >= 0 {
			elemStr := strings.TrimSpace(s[:lb])
			lenStr := strings.TrimSpace(s[lb+1 : len(s)-1])
			elem := parseSingleQualType(elemStr, ptrSize)
			if lenStr == "" {
				// Incomplete array parameter `T[]` decays to pointer `T *`.
				return CTypeRef{
					Kind:       KindPointer,
					Elem:       &elem,
					IsConst:    isConst || elem.IsConst,
					IsVolatile: isVolatile,
					IsCharPtr:  isCharElem(elemStr, elem),
				}
			}
			if n, err := strconv.ParseInt(lenStr, 10, 64); err == nil && n >= 0 {
				return CTypeRef{
					Kind:       KindArray,
					Elem:       &elem,
					ArrayLen:   n,
					IsConst:    isConst,
					IsVolatile: isVolatile,
				}
			}
		}
	}

	// Tagged types: `struct foo`, `union bar`, `enum baz`.
	if name, ok := strings.CutPrefix(s, "struct "); ok {
		return CTypeRef{
			Kind:       KindNamed,
			Name:       strings.TrimSpace(name),
			TagKind:    types.CTagStruct,
			IsConst:    isConst,
			IsVolatile: isVolatile,
		}
	}
	if name, ok := strings.CutPrefix(s, "union "); ok {
		return CTypeRef{
			Kind:       KindNamed,
			Name:       strings.TrimSpace(name),
			TagKind:    types.CTagUnion,
			IsConst:    isConst,
			IsVolatile: isVolatile,
		}
	}
	if name, ok := strings.CutPrefix(s, "enum "); ok {
		name = strings.TrimSpace(name)
		if strings.Contains(name, "(unnamed ") || strings.Contains(name, "(anonymous ") {
			return CTypeRef{
				Kind:       KindInt32,
				IsConst:    isConst,
				IsVolatile: isVolatile,
			}
		}
		return CTypeRef{
			Kind:       KindNamed,
			Name:       name,
			TagKind:    types.CTagEnum,
			IsConst:    isConst,
			IsVolatile: isVolatile,
		}
	}

	// Primitive C types.
	if kind, ok := primitiveCKind(s, ptrSize); ok {
		return CTypeRef{
			Kind:       kind,
			IsConst:    isConst,
			IsVolatile: isVolatile,
		}
	}

	// Plain named typedef (e.g. `uint32_t`, `size_t`, `cb_t`, `pbuf_type`).
	return CTypeRef{
		Kind:       KindNamed,
		Name:       s,
		IsConst:    isConst,
		IsVolatile: isVolatile,
	}
}

func tryParseFuncPtrQualType(s string, ptrSize int64) (CTypeRef, bool) {
	// Match `ret (*)(params...)` or `ret (*const)(params...)`.
	starIdx := strings.Index(s, "(*")
	if starIdx < 0 {
		return CTypeRef{}, false
	}
	closeStar := strings.IndexByte(s[starIdx:], ')')
	if closeStar < 0 {
		return CTypeRef{}, false
	}
	closeStar += starIdx
	rest := strings.TrimSpace(s[closeStar+1:])
	if !strings.HasPrefix(rest, "(") || !strings.HasSuffix(rest, ")") {
		return CTypeRef{}, false
	}

	retStr := strings.TrimSpace(s[:starIdx])
	paramsStr := strings.TrimSpace(rest[1 : len(rest)-1])

	var res *CTypeRef
	if retStr != "" && retStr != "void" {
		r := parseSingleQualType(retStr, ptrSize)
		if r.Kind != KindVoid {
			res = &r
		}
	}

	var params []CParamDecl
	variadic := false
	if paramsStr != "" && paramsStr != "void" {
		for _, part := range splitTopLevelComma(paramsStr) {
			part = strings.TrimSpace(part)
			if part == "..." {
				variadic = true
				continue
			}
			pt := parseSingleQualType(part, ptrSize)
			params = append(params, CParamDecl{
				Type:     pt,
				ConstPtr: pt.IsConst,
			})
		}
	}

	return CTypeRef{
		Kind:     KindFunc,
		Params:   params,
		Result:   res,
		Variadic: variadic,
	}, true
}

func splitTopLevelComma(s string) []string {
	var out []string
	depth := 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(', '[', '<':
			depth++
		case ')', ']', '>':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, s[start:i])
				start = i + 1
			}
		}
	}
	out = append(out, s[start:])
	return out
}

func findMatchingBracket(s string) int {
	depth := 0
	for i := len(s) - 1; i >= 0; i-- {
		switch s[i] {
		case ']':
			depth++
		case '[':
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func peelTrailingQualifiers(s string) (clean string, isConst, isVolatile bool) {
	s = strings.TrimSpace(s)
	for {
		changed := false
		for _, kw := range []string{
			" const", " volatile", " restrict", " __restrict", " __restrict__",
			" _Nonnull", " _Nullable", " _Null_unspecified",
			" __nonnull", " __nullable", " __null_unspecified",
		} {
			if rest, ok := strings.CutSuffix(s, kw); ok {
				if kw == " const" {
					isConst = true
				} else if kw == " volatile" {
					isVolatile = true
				}
				s = strings.TrimSpace(rest)
				changed = true
			}
		}
		for _, kw := range []string{
			"*const", "*volatile", "*restrict", "*__restrict", "*__restrict__",
			"*_Nonnull", "*_Nullable", "*_Null_unspecified",
		} {
			if rest, ok := strings.CutSuffix(s, kw); ok {
				if kw == "*const" {
					isConst = true
				} else if kw == "*volatile" {
					isVolatile = true
				}
				s = strings.TrimSpace(rest) + "*"
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	return s, isConst, isVolatile
}

func peelQualifiers(s string) (clean string, isConst, isVolatile bool) {
	s = strings.TrimSpace(s)
	for {
		changed := false
		for _, kw := range []string{"const ", "volatile ", "restrict ", "__restrict ", "__restrict__ ", "_Atomic "} {
			if rest, ok := strings.CutPrefix(s, kw); ok {
				if kw == "const " {
					isConst = true
				} else if kw == "volatile " {
					isVolatile = true
				}
				s = strings.TrimSpace(rest)
				changed = true
			}
		}
		for _, kw := range []string{
			" const", " volatile", " restrict", " __restrict", " __restrict__",
			" _Nonnull", " _Nullable", " _Null_unspecified",
			" __nonnull", " __nullable", " __null_unspecified",
		} {
			if rest, ok := strings.CutSuffix(s, kw); ok {
				if kw == " const" {
					isConst = true
				} else if kw == " volatile" {
					isVolatile = true
				}
				s = strings.TrimSpace(rest)
				changed = true
			}
		}
		// Handle qualifiers attached directly to `*` without whitespace (e.g. `char *__restrict`).
		for _, kw := range []string{
			"*const", "*volatile", "*restrict", "*__restrict", "*__restrict__",
			"*_Nonnull", "*_Nullable", "*_Null_unspecified",
		} {
			if rest, ok := strings.CutSuffix(s, kw); ok {
				if kw == "*const" {
					isConst = true
				} else if kw == "*volatile" {
					isVolatile = true
				}
				s = strings.TrimSpace(rest) + "*"
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	return s, isConst, isVolatile
}

func hasQualifier(qt, qual string) bool {
	for _, f := range strings.Fields(qt) {
		if f == qual {
			return true
		}
	}
	return false
}

func isCharElem(baseStr string, elem CTypeRef) bool {
	clean, _, _ := peelQualifiers(baseStr)
	return clean == "char" || clean == "signed char" || clean == "unsigned char" ||
		(elem.Kind == KindInt8 || elem.Kind == KindUint8) && strings.Contains(clean, "char")
}

func primitiveCKind(s string, ptrSize int64) (CTypeKind, bool) {
	switch s {
	case "void":
		return KindVoid, true
	case "_Bool", "bool":
		return KindBool, true
	case "char", "signed char":
		return KindInt8, true
	case "unsigned char":
		return KindUint8, true
	case "short", "short int", "signed short", "signed short int":
		return KindInt16, true
	case "unsigned short", "unsigned short int":
		return KindUint16, true
	case "int", "signed", "signed int":
		return KindInt32, true
	case "unsigned", "unsigned int":
		return KindUint32, true
	case "long", "long int", "signed long", "signed long int":
		if ptrSize == 8 {
			return KindInt64, true
		}
		return KindInt32, true
	case "unsigned long", "unsigned long int":
		if ptrSize == 8 {
			return KindUint64, true
		}
		return KindUint32, true
	case "long long", "long long int", "signed long long", "signed long long int":
		return KindInt64, true
	case "unsigned long long", "unsigned long long int":
		return KindUint64, true
	case "float":
		return KindFloat32, true
	case "double", "long double":
		return KindFloat64, true
	case "int8_t":
		return KindInt8, true
	case "uint8_t":
		return KindUint8, true
	case "int16_t":
		return KindInt16, true
	case "uint16_t":
		return KindUint16, true
	case "int32_t":
		return KindInt32, true
	case "uint32_t":
		return KindUint32, true
	case "int64_t":
		return KindInt64, true
	case "uint64_t":
		return KindUint64, true
	case "size_t", "uintptr_t":
		return KindUintptr, true
	case "ssize_t", "ptrdiff_t", "intptr_t":
		if ptrSize == 8 {
			return KindInt64, true
		}
		return KindInt32, true
	}
	return "", false
}

// applyRecordLayouts merges exact target byte size, alignment, and field/bitfield
// offsets from `-fdump-record-layouts` onto the extracted CTypeDecls.
func applyRecordLayouts(pkg *ImportedPackage, layouts map[string]RecordLayout) {
	if len(layouts) == 0 {
		return
	}
	for i := range pkg.Types {
		td := &pkg.Types[i]
		if td.IsTypedef || td.IsOpaque {
			continue
		}
		tag := "struct"
		if td.IsUnion {
			tag = "union"
		}
		rl, ok := layouts[tag+" "+td.Name]
		if !ok {
			rl, ok = layouts[td.Name]
		}
		if !ok {
			continue
		}
		if rl.ByteSize >= 0 {
			td.ByteSize = rl.ByteSize
		}
		if rl.ByteAlign >= 0 {
			td.ByteAlign = rl.ByteAlign
		}
		applyFieldsLayout(td.Fields, rl.Fields)
	}
}

func applyFieldsLayout(fields []CFieldDecl, flMap map[string]FieldLayout) {
	for i := range fields {
		f := &fields[i]
		if f.Anonymous && (f.Type.Kind == KindStruct || f.Type.Kind == KindUnion) {
			applyFieldsLayout(f.Type.Fields, flMap)
			continue
		}
		if fl, ok := flMap[f.Name]; ok {
			f.ByteOffset = fl.ByteOffset
			if fl.BitWidth > 0 {
				f.BitOffset = fl.BitOffset
				f.BitWidth = fl.BitWidth
			}
		}
	}
}

// parseDepFile parses a Makefile-style `.d` dependency file produced by
// `clang -MD -MF` into a list of DepStamps (stat'ing each resolved header).
func parseDepFile(depData string, skipPrefix string) []DepStamp {
	// Join backslash-continued lines.
	joined := strings.ReplaceAll(depData, "\\\r\n", " ")
	joined = strings.ReplaceAll(joined, "\\\n", " ")
	colon := strings.IndexByte(joined, ':')
	if colon < 0 {
		return nil
	}
	body := joined[colon+1:]
	var stamps []DepStamp
	seen := make(map[string]bool)
	for _, tok := range strings.Fields(body) {
		if tok == "" || seen[tok] {
			continue
		}
		if skipPrefix != "" && strings.HasPrefix(tok, skipPrefix) {
			continue
		}
		seen[tok] = true
		fi, err := os.Stat(tok)
		if err != nil {
			continue
		}
		stamps = append(stamps, DepStamp{
			Path:    tok,
			Size:    fi.Size(),
			ModNano: fi.ModTime().UnixNano(),
		})
	}
	return stamps
}
