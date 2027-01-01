package cimport

import "pkg.si-go.dev/sigo/internal/go/types"

// DepStamp records a resolved C header dependency for cache invalidation.
type DepStamp struct {
	Path    string `json:"path"`
	Size    int64  `json:"size"`
	ModNano int64  `json:"modNano"`
}

// CTypeKind classifies a C type reference in ImportedPackage.
type CTypeKind string

const (
	KindVoid    CTypeKind = "void"
	KindBool    CTypeKind = "bool"
	KindInt8    CTypeKind = "int8"
	KindUint8   CTypeKind = "uint8"
	KindInt16   CTypeKind = "int16"
	KindUint16  CTypeKind = "uint16"
	KindInt32   CTypeKind = "int32"
	KindUint32  CTypeKind = "uint32"
	KindInt64   CTypeKind = "int64"
	KindUint64  CTypeKind = "uint64"
	KindUintptr CTypeKind = "uintptr"
	KindFloat32 CTypeKind = "float32"
	KindFloat64 CTypeKind = "float64"
	KindVoidPtr CTypeKind = "voidptr"
	KindVAList  CTypeKind = "valist"
	KindPointer CTypeKind = "ptr"
	KindArray   CTypeKind = "array"
	KindFunc    CTypeKind = "func"
	KindNamed   CTypeKind = "named"
	KindStruct  CTypeKind = "struct"
	KindUnion   CTypeKind = "union"
)

// CTypeRef is a target-resolved, JSON-serializable C type representation.
type CTypeRef struct {
	Kind       CTypeKind      `json:"kind"`
	Name       string         `json:"name,omitempty"`       // for KindNamed
	TagKind    types.CTagKind `json:"tagKind,omitempty"`    // for KindNamed referencing a struct/union/enum tag
	Elem       *CTypeRef      `json:"elem,omitempty"`       // for KindPointer / KindArray
	ArrayLen   int64          `json:"arrayLen,omitempty"`   // for KindArray
	Params     []CParamDecl   `json:"params,omitempty"`     // for KindFunc
	Result     *CTypeRef      `json:"result,omitempty"`     // for KindFunc (nil == void)
	Variadic   bool           `json:"variadic,omitempty"`   // for KindFunc
	Fields     []CFieldDecl   `json:"fields,omitempty"`     // for anonymous inline KindStruct / KindUnion
	IsConst    bool           `json:"isConst,omitempty"`    // const-qualified pointee or value
	IsVolatile bool           `json:"isVolatile,omitempty"` // volatile-qualified
	IsCharPtr  bool           `json:"isCharPtr,omitempty"`  // explicitly `char *` / `const char *`
	CQualType  string         `json:"cQualType,omitempty"`  // raw Clang qualType for wrapper/hover info
}

// CFieldDecl describes a single field in a C struct or union.
type CFieldDecl struct {
	Name       string   `json:"name"`
	Type       CTypeRef `json:"type"`
	Anonymous  bool     `json:"anonymous,omitempty"`
	Volatile   bool     `json:"volatile,omitempty"`
	ConstPtr   bool     `json:"constPtr,omitempty"`
	BitOffset  int      `json:"bitOffset,omitempty"`
	BitWidth   int      `json:"bitWidth,omitempty"`
	ByteOffset int64    `json:"byteOffset"` // -1 if unknown
	HeaderFile string   `json:"headerFile,omitempty"`
	HeaderLine int      `json:"headerLine,omitempty"`
}

// CTypeDecl describes a top-level C struct, union, enum, or typedef.
type CTypeDecl struct {
	Name       string         `json:"name"`
	TagKind    types.CTagKind `json:"tagKind,omitempty"`
	IsTypedef  bool           `json:"isTypedef,omitempty"`
	IsUnion    bool           `json:"isUnion,omitempty"`
	IsOpaque   bool           `json:"isOpaque,omitempty"` // forward-declared incomplete struct/union
	Packed     bool           `json:"packed,omitempty"`
	ByteSize   int64          `json:"byteSize"`  // -1 if opaque/unknown
	ByteAlign  int64          `json:"byteAlign"` // -1 if opaque/unknown
	Underlying *CTypeRef      `json:"underlying,omitempty"`
	Fields     []CFieldDecl   `json:"fields,omitempty"`
	HeaderFile string         `json:"headerFile,omitempty"`
	HeaderLine int            `json:"headerLine,omitempty"`
}

// CParamDecl describes a single C function parameter.
type CParamDecl struct {
	Name     string   `json:"name,omitempty"`
	Type     CTypeRef `json:"type"`
	ConstPtr bool     `json:"constPtr,omitempty"`
	NoEscape bool     `json:"noEscape,omitempty"`
}

// CFuncDecl describes a C function declaration (extern, static inline, etc.).
type CFuncDecl struct {
	Name         string       `json:"name"`
	LinkName     string       `json:"linkName,omitempty"`
	Params       []CParamDecl `json:"params,omitempty"`
	Result       *CTypeRef    `json:"result,omitempty"` // nil == void
	Variadic     bool         `json:"variadic,omitempty"`
	IsStatic     bool         `json:"isStatic,omitempty"`
	IsInline     bool         `json:"isInline,omitempty"`
	HasBody      bool         `json:"hasBody,omitempty"`
	FromPreamble bool         `json:"fromPreamble,omitempty"`
	NoEscape     bool         `json:"noEscape,omitempty"`
	HeaderFile   string       `json:"headerFile,omitempty"`
	HeaderLine   int          `json:"headerLine,omitempty"`
	CRetType     string       `json:"cRetType,omitempty"`
}

// CVarDecl describes an extern C global variable.
type CVarDecl struct {
	Name          string   `json:"name"`
	LinkName      string   `json:"linkName,omitempty"`
	Type          CTypeRef `json:"type"`
	Volatile      bool     `json:"volatile,omitempty"`
	Const         bool     `json:"const,omitempty"`
	IsStatic      bool     `json:"isStatic,omitempty"`
	HasDefinition bool     `json:"hasDefinition,omitempty"`
	FromPreamble  bool     `json:"fromPreamble,omitempty"`
	HeaderFile    string   `json:"headerFile,omitempty"`
	HeaderLine    int      `json:"headerLine,omitempty"`
}

// CConstKind classifies a C enum or #define constant value.
type CConstKind string

const (
	ConstInt    CConstKind = "int"
	ConstUint   CConstKind = "uint"
	ConstFloat  CConstKind = "float"
	ConstString CConstKind = "string"
)

// CConstDecl describes a C enum constant or evaluated `#define` constant.
type CConstDecl struct {
	Name       string     `json:"name"`
	Kind       CConstKind `json:"kind"`
	IntVal     int64      `json:"intVal,omitempty"`
	UintVal    uint64     `json:"uintVal,omitempty"`
	FloatVal   float64    `json:"floatVal,omitempty"`
	StrVal     string     `json:"strVal,omitempty"`
	TypeName   string     `json:"typeName,omitempty"` // optional enum type name
	HeaderFile string     `json:"headerFile,omitempty"`
	HeaderLine int        `json:"headerLine,omitempty"`
}

// ImportedPackage is the serializable, cached representation of a Clang-imported
// C header or CGo preamble, ready to materialize into a *types.Package.
type ImportedPackage struct {
	PkgPath        string       `json:"pkgPath"`
	PkgName        string       `json:"pkgName"`
	IncludeExpr    string       `json:"includeExpr,omitempty"`
	IsCGoPreamble  bool         `json:"isCGoPreamble,omitempty"`
	PreambleSource string       `json:"preambleSource,omitempty"`
	PkgHash        string       `json:"pkgHash,omitempty"`
	PointerSize    int64        `json:"pointerSize,omitempty"`
	Deps           []DepStamp   `json:"deps,omitempty"`
	Types          []CTypeDecl  `json:"types,omitempty"`
	Funcs          []CFuncDecl  `json:"funcs,omitempty"`
	Vars           []CVarDecl   `json:"vars,omitempty"`
	Consts         []CConstDecl `json:"consts,omitempty"`
	ExtraLDFlags   []string     `json:"extraLDFlags,omitempty"`
}
