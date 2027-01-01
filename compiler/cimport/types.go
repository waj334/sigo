package cimport

import (
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// BuildTypesPackage materializes an ImportedPackage into an in-memory
// *types.Package marked with MarkCPackage(), complete with CObjectMeta,
// secondary C tag namespace entries, flattened anonymous nested struct/union
// fields, and enum / #define constants.
func BuildTypesPackage(ip *ImportedPackage) *types.Package {
	pkg := types.NewPackage(ip.PkgPath, ip.PkgName)
	pkg.MarkCPackage()

	// Pass 1: allocate shell *types.Named objects for every struct, union,
	// enum, and typedef so self-referential and mutually-recursive C types
	// (e.g. `struct pbuf { struct pbuf *next; }`) resolve cleanly.
	tagTypes := make(map[string]*types.Named)   // key: "struct name", "union name", "enum name"
	namedTypes := make(map[string]*types.Named) // key: struct/union/enum tag name
	typedefDecls := make(map[string]*CTypeDecl)
	var typedefOrder []string
	recordDecls := make([]*CTypeDecl, 0, len(ip.Types))

	// Track names of functions/vars so tag/value collisions (e.g. `struct stat`
	// + `stat()`) place the tag in pkg.InsertCTag rather than colliding in Scope.
	valueNames := make(map[string]bool, len(ip.Funcs)+len(ip.Vars))
	for i := range ip.Funcs {
		valueNames[ip.Funcs[i].Name] = true
	}
	for i := range ip.Vars {
		valueNames[ip.Vars[i].Name] = true
	}

	for i := range ip.Types {
		td := &ip.Types[i]
		if td.Name == "" {
			continue
		}
		if td.IsTypedef {
			if _, exists := typedefDecls[td.Name]; !exists {
				typedefOrder = append(typedefOrder, td.Name)
			}
			typedefDecls[td.Name] = td
			continue
		}

		// Struct, union, or enum tag.
		recordDecls = append(recordDecls, td)
		tn := types.NewTypeName(token.NoPos, pkg, td.Name, nil)
		nt := types.NewNamed(tn, types.NewStruct(nil, nil), nil) // filled in Pass 2
		types.SetCObjectMeta(tn, &types.CObjectMeta{
			TagKind:    td.TagKind,
			IsUnion:    td.IsUnion,
			Packed:     td.Packed,
			ByteSize:   td.ByteSize,
			ByteAlign:  td.ByteAlign,
			HeaderFile: td.HeaderFile,
			HeaderLine: td.HeaderLine,
		})

		tagKey := tagPrefix(td.TagKind) + " " + td.Name
		tagTypes[tagKey] = nt
		if _, exists := namedTypes[td.Name]; !exists {
			namedTypes[td.Name] = nt
		}
		pkg.InsertCTag(tn)
		if !valueNames[td.Name] && pkg.Scope().Lookup(td.Name) == nil {
			pkg.Scope().Insert(tn)
		}
	}

	b := &typeBuilder{
		pkg:              pkg,
		tagTypes:         tagTypes,
		namedTypes:       namedTypes,
		typedefDecls:     typedefDecls,
		resolvedTypedefs: make(map[string]types.Type),
		resolving:        make(map[string]bool),
	}

	// Pass 2a: materialize C typedefs as Go type aliases (matching C semantics
	// where `typedef uint8_t u8_t` and `typedef ip4_addr_t ip_addr_t` are
	// transparent aliases rather than incompatible distinct defined types).
	for _, name := range typedefOrder {
		td := typedefDecls[name]
		if td == nil || td.Underlying == nil {
			continue
		}
		target := b.resolveTypedef(name)
		if target == nil {
			continue
		}
		if !valueNames[name] && pkg.Scope().Lookup(name) == nil {
			tn := types.NewTypeName(token.NoPos, pkg, name, nil)
			_ = types.NewAlias(tn, target)
			meta := &types.CObjectMeta{
				ByteSize:   td.ByteSize,
				ByteAlign:  td.ByteAlign,
				HeaderFile: td.HeaderFile,
				HeaderLine: td.HeaderLine,
				IsFuncPtr:  isFuncUnderlying(target),
			}
			// Inherit struct/union layout metadata when aliasing a named C record.
			if nt, ok := types.Unalias(target).(*types.Named); ok {
				if m := types.GetCObjectMeta(nt.Obj()); m != nil {
					if meta.ByteSize < 0 {
						meta.ByteSize = m.ByteSize
					}
					if meta.ByteAlign < 0 {
						meta.ByteAlign = m.ByteAlign
					}
					meta.TagKind = m.TagKind
					meta.IsUnion = m.IsUnion
					meta.Packed = m.Packed
				}
			}
			types.SetCObjectMeta(tn, meta)
			pkg.Scope().Insert(tn)
		}
	}

	// Pass 2b: populate struct, union, and enum underlying types.
	for _, td := range recordDecls {
		tagKey := tagPrefix(td.TagKind) + " " + td.Name
		nt := tagTypes[tagKey]
		if nt == nil {
			continue
		}
		if td.TagKind == types.CTagEnum {
			nt.SetUnderlying(types.Typ[types.Int32])
			continue
		}
		if td.IsOpaque {
			// Opaque forward-declared struct/union: empty struct with ByteSize == -1.
			nt.SetUnderlying(types.NewStruct(nil, nil))
			continue
		}
		fields := b.buildStructFields(td.Fields, td.Packed)
		nt.SetUnderlying(types.NewStruct(fields, nil))
	}

	// Pass 3: insert functions.
	anyType := types.Universe.Lookup("any").Type()
	for i := range ip.Funcs {
		fn := &ip.Funcs[i]
		if fn.Name == "" {
			continue
		}
		params := make([]*types.Var, 0, len(fn.Params)+1)
		paramMeta := make([]types.CParamMeta, 0, len(fn.Params))
		for j, p := range fn.Params {
			pt := b.resolveTypeRef(p.Type)
			pname := p.Name
			if pname == "" {
				pname = "_"
			}
			params = append(params, types.NewParam(token.NoPos, pkg, pname, pt))
			pm := types.CParamMeta{
				ConstPtr:   p.ConstPtr || p.Type.IsConst,
				NoEscape:   p.NoEscape,
				IsCCharPtr: p.Type.IsCharPtr,
				IsVoidPtr:  p.Type.Kind == KindVoidPtr,
				IsFuncPtr:  p.Type.Kind == KindFunc || isFuncUnderlying(pt),
				IsVAList:   p.Type.Kind == KindVAList,
			}
			paramMeta = append(paramMeta, pm)
			_ = j
		}
		if fn.Variadic {
			params = append(params, types.NewParam(token.NoPos, pkg, "args", types.NewSlice(anyType)))
		}
		var results *types.Tuple
		if fn.Result != nil && fn.Result.Kind != KindVoid {
			rt := b.resolveTypeRef(*fn.Result)
			results = types.NewTuple(types.NewParam(token.NoPos, pkg, "", rt))
		}
		sig := types.NewSignatureType(nil, nil, nil, types.NewTuple(params...), results, fn.Variadic)
		fnObj := types.NewFunc(token.NoPos, pkg, fn.Name, sig)
		isPreambleStatic := ip.IsCGoPreamble && fn.IsStatic && fn.FromPreamble
		types.SetCObjectMeta(fnObj, &types.CObjectMeta{
			Hidden:     fn.IsStatic && !fn.IsInline && !isPreambleStatic,
			NoEscape:   fn.NoEscape,
			IsVariadic: fn.Variadic,
			IsInline:   fn.IsInline || isPreambleStatic,
			LinkName:   fn.LinkName,
			HeaderFile: fn.HeaderFile,
			HeaderLine: fn.HeaderLine,
			ParamMeta:  paramMeta,
		})
		if pkg.Scope().Lookup(fn.Name) == nil {
			pkg.Scope().Insert(fnObj)
		}
	}

	// Pass 4: insert global variables.
	for i := range ip.Vars {
		vd := &ip.Vars[i]
		if vd.Name == "" || pkg.Scope().Lookup(vd.Name) != nil {
			continue
		}
		vt := b.resolveTypeRef(vd.Type)
		vObj := types.NewVar(token.NoPos, pkg, vd.Name, vt)
		types.SetCObjectMeta(vObj, &types.CObjectMeta{
			Hidden:     vd.IsStatic,
			Volatile:   vd.Volatile,
			ConstPtr:   vd.Const,
			IsCCharPtr: vd.Type.IsCharPtr,
			IsVoidPtr:  vd.Type.Kind == KindVoidPtr,
			IsFuncPtr:  vd.Type.Kind == KindFunc || isFuncUnderlying(vt),
			LinkName:   vd.LinkName,
			HeaderFile: vd.HeaderFile,
			HeaderLine: vd.HeaderLine,
		})
		pkg.Scope().Insert(vObj)
	}

	// Pass 5: insert enum and #define constants.
	for i := range ip.Consts {
		cd := &ip.Consts[i]
		if cd.Name == "" || pkg.Scope().Lookup(cd.Name) != nil {
			continue
		}
		var typ types.Type
		var val constant.Value
		switch cd.Kind {
		case ConstInt:
			typ = types.Typ[types.UntypedInt]
			val = constant.MakeInt64(cd.IntVal)
		case ConstUint:
			typ = types.Typ[types.UntypedInt]
			val = constant.MakeUint64(cd.UintVal)
		case ConstFloat:
			typ = types.Typ[types.UntypedFloat]
			val = constant.MakeFloat64(cd.FloatVal)
		case ConstString:
			typ = types.Typ[types.UntypedString]
			val = constant.MakeString(cd.StrVal)
		default:
			continue
		}
		cObj := types.NewConst(token.NoPos, pkg, cd.Name, typ, val)
		types.SetCObjectMeta(cObj, &types.CObjectMeta{
			HeaderFile: cd.HeaderFile,
			HeaderLine: cd.HeaderLine,
		})
		pkg.Scope().Insert(cObj)
	}

	// Pass 5b: insert upstream CGo compatibility tag aliases (`struct_T`,
	// `union_T`, `enum_T`) and `sizeof_*` constants.
	insertConst := func(name string, val int64) {
		if name == "" || pkg.Scope().Lookup(name) != nil {
			return
		}
		cObj := types.NewConst(token.NoPos, pkg, name, types.Typ[types.UntypedInt], constant.MakeInt64(val))
		types.SetCObjectMeta(cObj, &types.CObjectMeta{})
		pkg.Scope().Insert(cObj)
	}
	for i := range ip.Types {
		td := &ip.Types[i]
		if td.Name == "" {
			continue
		}
		if !td.IsTypedef && td.TagKind != types.CTagNone {
			prefix := tagPrefix(td.TagKind)
			aliasName := prefix + "_" + td.Name
			if nt := tagTypes[prefix+" "+td.Name]; nt != nil && pkg.Scope().Lookup(aliasName) == nil {
				tn := types.NewTypeName(token.NoPos, pkg, aliasName, nt)
				types.SetCObjectMeta(tn, types.GetCObjectMeta(nt.Obj()))
				pkg.Scope().Insert(tn)
			}
			if td.ByteSize >= 0 {
				insertConst("sizeof_"+aliasName, td.ByteSize)
				insertConst("sizeof_"+td.Name, td.ByteSize)
			}
		} else if td.ByteSize >= 0 {
			insertConst("sizeof_"+td.Name, td.ByteSize)
		}
	}
	ptrSz := ip.PointerSize
	if ptrSz <= 0 {
		ptrSz = 4
	}
	for _, prim := range []struct {
		name string
		size int64
	}{
		{"char", 1}, {"schar", 1}, {"uchar", 1}, {"bool", 1}, {"_Bool", 1},
		{"short", 2}, {"ushort", 2},
		{"int", 4}, {"uint", 4},
		{"long", ptrSz}, {"ulong", ptrSz},
		{"longlong", 8}, {"ulonglong", 8},
		{"float", 4}, {"double", 8},
		{"size_t", ptrSz}, {"ssize_t", ptrSz}, {"uintptr_t", ptrSz}, {"intptr_t", ptrSz},
		{"int8_t", 1}, {"uint8_t", 1},
		{"int16_t", 2}, {"uint16_t", 2},
		{"int32_t", 4}, {"uint32_t", 4},
		{"int64_t", 8}, {"uint64_t", 8},
	} {
		insertConst("sizeof_"+prim.name, prim.size)
	}

	// Pass 5c: for `import "C"` preambles, expose upstream CGo primitive type
	// aliases (C.int, C.char, C.uchar, C.ulonglong, C.void, ...) and the five
	// built-in CGo conversion helpers (C.CString, C.CBytes, C.GoString,
	// C.GoStringN, C.GoBytes) when not already shadowed by user declarations.
	if ip.IsCGoPreamble {
		longType := types.Typ[types.Int32]
		ulongType := types.Typ[types.Uint32]
		if ptrSz == 8 {
			longType = types.Typ[types.Int64]
			ulongType = types.Typ[types.Uint64]
		}
		insertPrimAlias := func(name string, target types.Type, sz int64) types.Type {
			if existing := pkg.Scope().Lookup(name); existing != nil {
				if tn, ok := existing.(*types.TypeName); ok {
					return tn.Type()
				}
				return target
			}
			tn := types.NewTypeName(token.NoPos, pkg, name, nil)
			alias := types.NewAlias(tn, target)
			align := sz
			if align > ptrSz {
				align = ptrSz
			}
			if align < 1 {
				align = 1
			}
			types.SetCObjectMeta(tn, &types.CObjectMeta{
				ByteSize:  sz,
				ByteAlign: align,
			})
			pkg.Scope().Insert(tn)
			return alias
		}

		charType := insertPrimAlias("char", types.Typ[types.Int8], 1)
		insertPrimAlias("schar", types.Typ[types.Int8], 1)
		insertPrimAlias("uchar", types.Typ[types.Uint8], 1)
		insertPrimAlias("short", types.Typ[types.Int16], 2)
		insertPrimAlias("ushort", types.Typ[types.Uint16], 2)
		cIntType := insertPrimAlias("int", types.Typ[types.Int32], 4)
		insertPrimAlias("uint", types.Typ[types.Uint32], 4)
		insertPrimAlias("long", longType, ptrSz)
		insertPrimAlias("ulong", ulongType, ptrSz)
		insertPrimAlias("longlong", types.Typ[types.Int64], 8)
		insertPrimAlias("ulonglong", types.Typ[types.Uint64], 8)
		insertPrimAlias("float", types.Typ[types.Float32], 4)
		insertPrimAlias("double", types.Typ[types.Float64], 8)
		insertPrimAlias("complexfloat", types.Typ[types.Complex64], 8)
		insertPrimAlias("complexdouble", types.Typ[types.Complex128], 16)
		insertPrimAlias("bool", types.Typ[types.Bool], 1)
		insertPrimAlias("_Bool", types.Typ[types.Bool], 1)
		insertPrimAlias("size_t", types.Typ[types.Uintptr], ptrSz)
		insertPrimAlias("ssize_t", longType, ptrSz)
		insertPrimAlias("uintptr_t", types.Typ[types.Uintptr], ptrSz)
		insertPrimAlias("intptr_t", longType, ptrSz)
		insertPrimAlias("ptrdiff_t", types.Typ[types.Int], ptrSz)
		insertPrimAlias("int8_t", types.Typ[types.Int8], 1)
		insertPrimAlias("uint8_t", types.Typ[types.Uint8], 1)
		insertPrimAlias("int16_t", types.Typ[types.Int16], 2)
		insertPrimAlias("uint16_t", types.Typ[types.Uint16], 2)
		insertPrimAlias("int32_t", types.Typ[types.Int32], 4)
		insertPrimAlias("uint32_t", types.Typ[types.Uint32], 4)
		insertPrimAlias("int64_t", types.Typ[types.Int64], 8)
		insertPrimAlias("uint64_t", types.Typ[types.Uint64], 8)
		insertPrimAlias("void", types.NewArray(types.Typ[types.Byte], 0), 0)

		charPtrType := types.NewPointer(charType)
		byteSliceType := types.NewSlice(types.Typ[types.Byte])
		insertHelper := func(name string, params []*types.Var, res types.Type, pmeta []types.CParamMeta, noEscape bool) {
			if pkg.Scope().Lookup(name) != nil {
				return
			}
			sig := types.NewSignatureType(
				nil, nil, nil,
				types.NewTuple(params...),
				types.NewTuple(types.NewParam(token.NoPos, pkg, "", res)),
				false,
			)
			fnObj := types.NewFunc(token.NoPos, pkg, name, sig)
			types.SetCObjectMeta(fnObj, &types.CObjectMeta{
				CGoHelper: name,
				NoEscape:  noEscape,
				ParamMeta: pmeta,
			})
			pkg.Scope().Insert(fnObj)
		}

		insertHelper("CString",
			[]*types.Var{types.NewParam(token.NoPos, pkg, "s", types.Typ[types.String])},
			charPtrType,
			nil, false,
		)
		insertHelper("CBytes",
			[]*types.Var{types.NewParam(token.NoPos, pkg, "b", byteSliceType)},
			types.Typ[types.UnsafePointer],
			nil, false,
		)
		insertHelper("GoString",
			[]*types.Var{types.NewParam(token.NoPos, pkg, "p", charPtrType)},
			types.Typ[types.String],
			[]types.CParamMeta{{IsCCharPtr: true, NoEscape: true}}, true,
		)
		insertHelper("GoStringN",
			[]*types.Var{
				types.NewParam(token.NoPos, pkg, "p", charPtrType),
				types.NewParam(token.NoPos, pkg, "n", cIntType),
			},
			types.Typ[types.String],
			[]types.CParamMeta{{IsCCharPtr: true, NoEscape: true}, {}}, true,
		)
		insertHelper("GoBytes",
			[]*types.Var{
				types.NewParam(token.NoPos, pkg, "p", types.Typ[types.UnsafePointer]),
				types.NewParam(token.NoPos, pkg, "n", cIntType),
			},
			byteSliceType,
			[]types.CParamMeta{{IsVoidPtr: true, NoEscape: true}, {}}, true,
		)
	}

	pkg.MarkComplete()
	return pkg
}

type typeBuilder struct {
	pkg              *types.Package
	tagTypes         map[string]*types.Named
	namedTypes       map[string]*types.Named
	typedefDecls     map[string]*CTypeDecl
	resolvedTypedefs map[string]types.Type
	resolving        map[string]bool
	vaListType       *types.Named
}

func (b *typeBuilder) getVAListType() *types.Named {
	if b.vaListType != nil {
		return b.vaListType
	}
	tn := types.NewTypeName(token.NoPos, b.pkg, "va_list", nil)
	f := types.NewField(token.NoPos, b.pkg, "_", types.NewArray(types.Typ[types.Uintptr], 3), false)
	nt := types.NewNamed(tn, types.NewStruct([]*types.Var{f}, nil), nil)
	types.SetCObjectMeta(tn, &types.CObjectMeta{
		IsVAList: true,
	})
	b.vaListType = nt
	return nt
}

func (b *typeBuilder) resolveTypedef(name string) types.Type {
	if t, ok := b.resolvedTypedefs[name]; ok {
		return t
	}
	if b.resolving[name] {
		return types.Typ[types.UnsafePointer]
	}
	td := b.typedefDecls[name]
	if td == nil || td.Underlying == nil {
		return nil
	}
	b.resolving[name] = true
	t := b.resolveTypeRef(*td.Underlying)
	delete(b.resolving, name)
	b.resolvedTypedefs[name] = t
	return t
}

func (b *typeBuilder) buildStructFields(fields []CFieldDecl, packed bool) []*types.Var {
	var out []*types.Var
	seen := make(map[string]bool)
	var addFields func(list []CFieldDecl)
	addFields = func(list []CFieldDecl) {
		for _, f := range list {
			// Flatten anonymous nested struct/union fields directly onto the
			// enclosing struct, matching C's direct member access (`pkt.u32`).
			if f.Anonymous && (f.Type.Kind == KindStruct || f.Type.Kind == KindUnion) {
				addFields(f.Type.Fields)
				continue
			}
			if f.Name == "" || seen[f.Name] {
				continue
			}
			seen[f.Name] = true
			ft := b.resolveTypeRef(f.Type)
			fld := types.NewField(token.NoPos, b.pkg, f.Name, ft, false)
			types.SetCObjectMeta(fld, &types.CObjectMeta{
				Packed:     packed,
				Volatile:   f.Volatile || f.Type.IsVolatile,
				ConstPtr:   f.ConstPtr || f.Type.IsConst,
				IsCCharPtr: f.Type.IsCharPtr,
				IsVoidPtr:  f.Type.Kind == KindVoidPtr,
				IsFuncPtr:  f.Type.Kind == KindFunc || isFuncUnderlying(ft),
				BitOffset:  f.BitOffset,
				BitWidth:   f.BitWidth,
				ByteOffset: f.ByteOffset,
				HeaderFile: f.HeaderFile,
				HeaderLine: f.HeaderLine,
			})
			out = append(out, fld)
		}
	}
	addFields(fields)
	return out
}

func (b *typeBuilder) resolveTypeRef(ref CTypeRef) types.Type {
	switch ref.Kind {
	case KindVoid:
		return types.NewStruct(nil, nil)
	case KindBool:
		return types.Typ[types.Bool]
	case KindInt8:
		return types.Typ[types.Int8]
	case KindUint8:
		return types.Typ[types.Uint8]
	case KindInt16:
		return types.Typ[types.Int16]
	case KindUint16:
		return types.Typ[types.Uint16]
	case KindInt32:
		return types.Typ[types.Int32]
	case KindUint32:
		return types.Typ[types.Uint32]
	case KindInt64:
		return types.Typ[types.Int64]
	case KindUint64:
		return types.Typ[types.Uint64]
	case KindUintptr:
		return types.Typ[types.Uintptr]
	case KindFloat32:
		return types.Typ[types.Float32]
	case KindFloat64:
		return types.Typ[types.Float64]
	case KindVoidPtr:
		return types.Typ[types.UnsafePointer]
	case KindVAList:
		return b.getVAListType()
	case KindPointer:
		if ref.Elem == nil || ref.Elem.Kind == KindVoid {
			return types.Typ[types.UnsafePointer]
		}
		return types.NewPointer(b.resolveTypeRef(*ref.Elem))
	case KindArray:
		elem := types.Type(types.Typ[types.Uint8])
		if ref.Elem != nil {
			elem = b.resolveTypeRef(*ref.Elem)
		}
		return types.NewArray(elem, ref.ArrayLen)
	case KindFunc:
		params := make([]*types.Var, 0, len(ref.Params)+1)
		for _, p := range ref.Params {
			params = append(params, types.NewParam(token.NoPos, b.pkg, p.Name, b.resolveTypeRef(p.Type)))
		}
		if ref.Variadic {
			anyType := types.Universe.Lookup("any").Type()
			params = append(params, types.NewParam(token.NoPos, b.pkg, "args", types.NewSlice(anyType)))
		}
		var results *types.Tuple
		if ref.Result != nil && ref.Result.Kind != KindVoid {
			results = types.NewTuple(types.NewParam(token.NoPos, b.pkg, "", b.resolveTypeRef(*ref.Result)))
		}
		return types.NewSignatureType(nil, nil, nil, types.NewTuple(params...), results, ref.Variadic)
	case KindStruct, KindUnion:
		return types.NewStruct(b.buildStructFields(ref.Fields, false), nil)
	case KindNamed:
		if ref.TagKind != types.CTagNone {
			if nt, ok := b.tagTypes[tagPrefix(ref.TagKind)+" "+ref.Name]; ok {
				return nt
			}
			if ref.TagKind == types.CTagEnum {
				return types.Typ[types.Int32]
			}
		} else {
			if _, isTd := b.typedefDecls[ref.Name]; isTd {
				if t := b.resolveTypedef(ref.Name); t != nil {
					return t
				}
			}
			if nt, ok := b.namedTypes[ref.Name]; ok {
				return nt
			}
		}
		// Unknown forward-referenced C tag: synthesize an opaque struct on demand.
		if ref.TagKind == types.CTagStruct || ref.TagKind == types.CTagUnion {
			tn := types.NewTypeName(token.NoPos, b.pkg, ref.Name, nil)
			nt := types.NewNamed(tn, types.NewStruct(nil, nil), nil)
			types.SetCObjectMeta(tn, &types.CObjectMeta{
				TagKind:   ref.TagKind,
				IsUnion:   ref.TagKind == types.CTagUnion,
				ByteSize:  -1,
				ByteAlign: -1,
			})
			b.tagTypes[tagPrefix(ref.TagKind)+" "+ref.Name] = nt
			b.pkg.InsertCTag(tn)
			return nt
		}
		if ref.TagKind == types.CTagEnum {
			return types.Typ[types.Int32]
		}
		return types.Typ[types.Uintptr]
	default:
		return types.Typ[types.UnsafePointer]
	}
}

func tagPrefix(k types.CTagKind) string {
	switch k {
	case types.CTagUnion:
		return "union"
	case types.CTagEnum:
		return "enum"
	default:
		return "struct"
	}
}

func isFuncUnderlying(t types.Type) bool {
	if t == nil {
		return false
	}
	_, ok := t.Underlying().(*types.Signature)
	return ok
}
