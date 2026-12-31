package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) lookupBasicType(T types.Type) (mlir.TypeLike, bool) {
	if basic, ok := T.(*types.Basic); ok {
		if k := basic.Kind(); int(k) >= 0 && int(k) < len(b.basicTypes) {
			if t := b.basicTypes[k]; t != nil {
				return t, true
			}
		}
	}
	return nil, false
}

func (b *Builder) lookupCachedType(ctx context.Context, T types.Type) (mlir.TypeLike, bool) {
	if t, ok := b.lookupBasicType(T); ok {
		return t, true
	}
	T = resolveType(ctx, T)
	T = types.Unalias(T)
	if t, ok := b.lookupBasicType(T); ok {
		return t, true
	}
	if currentTypeMap(ctx) != nil {
		if containsTypeParam(T) {
			if instCache := currentInstanceTypeCache(ctx); instCache != nil {
				cached, ok := instCache[T]
				return cached, ok
			}
			return nil, false
		}
	}
	b.typeCacheMutex.RLock()
	if ptr, isPtr := T.(*types.Pointer); isPtr {
		cached, ok := b.ptrTypeCache[ptr.Elem()]
		b.typeCacheMutex.RUnlock()
		return cached, ok
	}
	cached, ok := b.typeCache[T]
	b.typeCacheMutex.RUnlock()
	return cached, ok
}

// GetType is the public entry point for resolving a Go type to an MLIR type.
// It checks lock-free/read-locked caches before acquiring the exclusive lock.
func (b *Builder) GetType(ctx context.Context, T types.Type) mlir.TypeLike {
	if cached, ok := b.lookupCachedType(ctx, T); ok {
		return cached
	}
	b.typeCacheMutex.Lock()
	defer b.typeCacheMutex.Unlock()
	return b.getTypeImpl(ctx, T)
}

// getTypeImpl does the actual type resolution without locking. All internal
// recursive calls (from create* methods) must use this instead of GetType.
func (b *Builder) getTypeImpl(ctx context.Context, T types.Type) (result mlir.TypeLike) {
	if t, ok := b.lookupBasicType(T); ok {
		return t
	}
	// First attempt to resolve type params.
	T = resolveType(ctx, T)

	// For TypeParam-containing types within a generic instance, use a
	// per-instance cache to avoid cross-instance pollution while still
	// breaking recursion for self-referential types within this instance.
	instCache := currentInstanceTypeCache(ctx)
	useInstCache := instCache != nil && containsTypeParam(T)

	if useInstCache {
		if cached, ok := instCache[T]; ok {
			return cached
		}
		// Check if this type is already being created in the current call
		// chain. This detects recursion caused by TypeParam index collisions
		// across different generic scopes (e.g., TypeParam from type A at
		// index 0 is incorrectly resolved using type B's typeMap which also
		// maps index 0). Fall back to the global cache to break the cycle.
		if procSet := currentTypeProcessingSet(ctx); procSet != nil {
			if procSet[T] {
				useInstCache = false
			} else {
				procSet[T] = true
				defer delete(procSet, T)
			}
		}
	}
	// Named structs and named interfaces carry an identifier from their
	// enclosing *types.Named in ctx. Because `type Named Other` shares the
	// exact same underlying *types.Struct / *types.Interface pointer as Other
	// in go/types, caching them by T in b.typeCache would alias distinct named
	// identifiers together. Skip b.typeCache for named structs/interfaces;
	// createStructType / createInterfaceType cache them by identifier instead.
	hasNamedIdent := false
	if len(currentIdentifier(ctx)) > 0 {
		switch T.(type) {
		case *types.Struct, *types.Interface:
			hasNamedIdent = true
		}
	}

	if !useInstCache && !hasNamedIdent {
		if cached, ok := b.typeCache[T]; ok {
			return cached
		}
		if instCache == nil {
			if ptr, isPtr := T.(*types.Pointer); isPtr {
				if cached, ok := b.ptrTypeCache[ptr.Elem()]; ok {
					return cached
				}
			}
		}
	}

	switch T := T.(type) {
	case *types.Alias:
		return b.getTypeImpl(ctx, types.Unalias(T))
	case *types.Array:
		result = b.createArrayType(ctx, T)
	case *types.Basic:
		result = b.createBasicType(T)
		if typeHasFlags(T, types.IsUntyped) {
			// Do not cache untyped types.
			return result
		}
	case *types.Chan:
		result = b.createChanType(ctx, T)
	case *types.Interface:
		result = b.createInterfaceType(ctx, T)
	case *types.Map:
		result = b.createMapType(ctx, T)
	case *types.Named:
		result = b.createNamedType(ctx, T)
	case *types.Pointer:
		result = b.createPointerType(ctx, T)
	case *types.Signature:
		result = b.createSignatureType(ctx, T)
	case *types.Slice:
		result = b.createSliceType(ctx, T)
	case *types.Struct:
		result = b.createStructType(ctx, T)
	case *types.Tuple:
		println(T.String())
		panic("unreachable")
	case *types.TypeParam:
		// Look up the instantiated type in the data of the current function.
		typeMap := currentTypeMap(ctx)
		if typeMap == nil {
			panic("no type mapping exists in the current context")
		}

		concreteType := typeMap.Lookup(T)
		if concreteType == T {
			panic("unreachable")
		} else if concreteType == nil {
			panic("no concrete type for type parameter could be determined")
		}

		// Detect self-referential type parameter resolution (e.g., TypeParam
		// resolves to *TypeParam due to index collision across generic scopes).
		// Replace the TypeParam in the resolved type with the concrete mapping
		// to break the cycle.
		concreteType = resolveTypeInTypeMap(concreteType, typeMap)

		return b.getTypeImpl(ctx, concreteType)
	default:
		panic(fmt.Sprintf("unhandled type: %T %v", T, T))
	}

	if result == nil {
		panic("no type was created")
	}

	if useInstCache {
		instCache[T] = result
	} else if !hasNamedIdent {
		b.typeCache[T] = result
		if instCache == nil {
			if ptr, isPtr := T.(*types.Pointer); isPtr {
				b.ptrTypeCache[ptr.Elem()] = result.(goir.PointerType)
			}
		}
	}
	return result
}

func (b *Builder) createArrayType(ctx context.Context, T *types.Array) goir.ArrayType {
	// Create the element type.
	elementType := b.getRecursiveSafeElemType(ctx, T.Elem())

	// Return the array type.
	return goir.NewArrayType(elementType, int(T.Len()))
}

func (b *Builder) createBasicType(T *types.Basic) mlir.TypeLike {
	switch T.Kind() {
	case types.Bool:
		return goir.NewBooleanType(b.ctx)
	case types.Int:
		return goir.NewSignedIntType(b.ctx, 0)
	case types.Uint:
		return goir.NewUnsignedIntType(b.ctx, 0)
	case types.Uintptr:
		return goir.NewUintptrType(b.ctx)
	case types.Int8:
		return goir.NewSignedIntType(b.ctx, 8)
	case types.Uint8:
		return goir.NewUnsignedIntType(b.ctx, 8)
	case types.Int16:
		return goir.NewSignedIntType(b.ctx, 16)
	case types.Uint16:
		return goir.NewUnsignedIntType(b.ctx, 16)
	case types.Int32:
		return goir.NewSignedIntType(b.ctx, 32)
	case types.Uint32:
		return goir.NewUnsignedIntType(b.ctx, 32)
	case types.Int64:
		return goir.NewSignedIntType(b.ctx, 64)
	case types.Uint64:
		return goir.NewUnsignedIntType(b.ctx, 64)
	case types.Float32:
		return mlir.NewFloatType(b.ctx, mlir.Float32)
	case types.Float64:
		return mlir.NewFloatType(b.ctx, mlir.Float64)
	case types.Complex64:
		return mlir.NewComplexType(mlir.NewFloatType(b.ctx, mlir.Float32))
	case types.Complex128:
		return mlir.NewComplexType(mlir.NewFloatType(b.ctx, mlir.Float64))
	case types.String:
		return goir.NewStringType(b.ctx)
	case types.UnsafePointer:
		return goir.NewUnsafePointerType(b.ctx)
	case types.UntypedBool:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeBoolean)
	case types.UntypedComplex:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeComplex)
	case types.UntypedFloat:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeFloat)
	case types.UntypedInt:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeInteger)
	case types.UntypedNil:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeNil)
	case types.UntypedRune:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeRune)
	case types.UntypedString:
		return goir.NewUntypedType(b.ctx, goir.BasicTypeString)
	default:
		panic(fmt.Sprintf("unknown basic type %+v", T.Kind()))
	}
}

func chanDirToGoir(dir types.ChanDir) goir.ChanDirection {
	switch dir {
	case types.SendRecv:
		return goir.ChanDirectionSendRecv
	case types.SendOnly:
		return goir.ChanDirectionSendOnly
	case types.RecvOnly:
		return goir.ChanDirectionRecvOnly
	default:
		panic("invalid chan direction")
	}
}

func (b *Builder) createChanType(ctx context.Context, T *types.Chan) goir.ChanType {
	// Create the element type.
	elementType := b.getRecursiveSafeElemType(ctx, T.Elem())

	// Return the chan type
	return goir.NewChanType(elementType, chanDirToGoir(T.Dir()))
}

func (b *Builder) createInterfaceType(ctx context.Context, T *types.Interface) goir.InterfaceType {
	var methodNames []string
	var methods []goir.FunctionType

	// Get the identifier if this is actually a named interface type.
	identifier := currentIdentifier(ctx)
	wasNamedIdent := len(identifier) > 0

	// Unset the name in a new context.
	ctx = context.WithValue(ctx, identifierKey{}, "")

	if wasNamedIdent {
		if cached, ok := b.namedInterfaceCache[identifier]; ok {
			return cached
		}
	}

	// Within a generic instance, resolve anonymous interfaces containing type
	// parameters to their concrete counterpart so every occurrence gets the
	// same MLIR interface name and method signatures.
	if len(identifier) == 0 {
		if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
			if resolved, ok := resolveTypeInTypeMap(T, typeMap).(*types.Interface); ok && resolved != T && !containsTypeParam(resolved) {
				return b.getTypeImpl(ctx, resolved).(goir.InterfaceType)
			}
		}
	}

	// For literal interfaces with methods, use a canonical synthetic name so we
	// can break self-referencing cycles (e.g., interface{ Timeout() bool } where
	// the method receiver is the interface itself) while matching across generic
	// and non-generic contexts.
	if len(identifier) == 0 && T.NumMethods() > 0 {
		identifier = b.canonicalTypeKey(ctx, T)
	}

	// NOTE: Named interfaces need to declare the interface type first before creating the methods in order to prevent
	//       infinite recursion.
	if len(identifier) > 0 {
		// Create a named interface.
		result := goir.NewNamedInterfaceType(b.ctx, identifier)

		// Prevent infinite recursion when mutually recursive types are encountered.
		if wasNamedIdent {
			b.namedInterfaceCache[identifier] = result
		} else if instCache := currentInstanceTypeCache(ctx); instCache != nil && containsTypeParam(T) {
			procSet := currentTypeProcessingSet(ctx)
			if procSet != nil && procSet[T] {
				b.typeCache[T] = result
			} else {
				instCache[T] = result
			}
		} else {
			b.typeCache[T] = result
		}

		// Create the function signatures.
		for i := 0; i < T.NumMethods(); i++ {
			method := T.Method(i)
			MT := b.createSignatureType(ctx, method.Type().(*types.Signature))
			methodNames = append(methodNames, method.Id())
			methods = append(methods, MT)
		}

		// Set the interface methods.
		goir.SetNamedInterfaceMethods(b.ctx, result, methodNames, methods)

		// Return the interface type.
		return result
	} else {
		// Create the function signatures
		for i := 0; i < T.NumMethods(); i++ {
			method := T.Method(i)
			MT := b.createSignatureType(ctx, method.Type().(*types.Signature))
			methodNames = append(methodNames, method.Id())
			methods = append(methods, MT)
		}

		// Create a literal interface
		return goir.NewInterfaceType(b.ctx, methodNames, methods)
	}
}

// namedTypeIdentifier returns the identifier of named type T: its qualified
// name, plus its (resolved) type arguments for an instance of a generic type.
// It names T's underlying identified struct type and pointers to T, which MLIR
// uniques by name, so instances like _List[int] and _List[byte] must not
// share it.
func (b *Builder) namedTypeIdentifier(ctx context.Context, T *types.Named) string {
	return b.namedTypeIdentifierImpl(ctx, T, map[types.Type]bool{})
}

func (b *Builder) namedTypeIdentifierImpl(ctx context.Context, T *types.Named, visited map[types.Type]bool) string {
	pkg := T.Obj().Pkg()
	var identifier string
	if pkg != nil && pkg.Name() == "main" {
		identifier = "main." + T.Obj().Name()
	} else {
		identifier = qualifiedName(T.Obj().Name(), pkg)
	}
	if pkg != nil && !pkg.IsCPackage() && T.Obj().Parent() != pkg.Scope() && T.Obj().Pos().IsValid() {
		// Decimal: the runtime strips "$local_<digits>" from type names.
		identifier = fmt.Sprintf("%s$local_%d", identifier, b.locationHash(T.Obj().Pos()))
	}
	if T.TypeArgs().Len() == 0 {
		return identifier
	}
	if visited[T] {
		return identifier
	}
	visited[T] = true
	defer delete(visited, T)

	typeMap := currentTypeMap(ctx)
	args := make([]string, T.TypeArgs().Len())
	for i := range args {
		arg := T.TypeArgs().At(i)
		if typeMap != nil && containsTypeParam(arg) {
			arg = resolveTypeInTypeMap(arg, typeMap)
		}
		arg = resolveType(ctx, arg)
		if containsTypeParam(arg) {
			// Not a concrete instance here (no mapping for its type
			// parameters); naming it by its unresolved arguments would give
			// the same type different names in different contexts.
			return identifier
		}
		args[i] = b.canonicalTypeKeyImpl(ctx, arg, visited)
	}
	return identifier + "[" + strings.Join(args, ",") + "]"
}

func (b *Builder) cgoVAListMLIRType() goir.NamedType {
	underlying := goir.NewArrayType(b.uiptr, 3)
	return goir.NewNamedType(underlying, "runtime/cgo.VAList", mlir.NewArrayAttr[mlir.AttributeLike](b.ctx, nil))
}

func (b *Builder) createNamedType(ctx context.Context, T *types.Named) goir.NamedType {
	// Canonicalize runtime/cgo.VAList and C-imported va_list types to the
	// same MLIR named type so LLVMTypeConverter lowers both to the target's
	// exact C ABI va_list representation.
	if T.Obj() != nil {
		if meta := types.GetCObjectMeta(T.Obj()); meta != nil && meta.IsVAList {
			return b.cgoVAListMLIRType()
		}
		if T.Obj().Pkg() != nil && T.Obj().Pkg().Path() == "runtime/cgo" && T.Obj().Name() == "VAList" {
			return b.cgoVAListMLIRType()
		}
	}

	// Within a generic instance, build Node[T] as the concrete instance it
	// denotes (e.g. Node[uint64]) so every use of an instance gets the same
	// identifier and layout.
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		if resolved, ok := resolveTypeInTypeMap(T, typeMap).(*types.Named); ok && resolved != T && !containsTypeParam(resolved) {
			return b.getTypeImpl(ctx, resolved).(goir.NamedType)
		}
	}

	identifier := b.namedTypeIdentifier(ctx, T)
	var underlyingType mlir.TypeLike
	if backing := b.cStructBackingType(T); backing != nil {
		underlyingType = backing
	} else {
		underlyingCtx := ctx
		switch types.Unalias(T.Underlying()).(type) {
		case *types.Struct, *types.Interface:
			underlyingCtx = newContextWithIdentifier(ctx, identifier)
		default:
			underlyingCtx = newContextWithIdentifier(ctx, "")
		}
		underlyingType = b.getTypeImpl(underlyingCtx, T.Underlying())
	}

	// Direct methods.
	entries := make([]mlir.AttributeLike, 0, T.NumMethods())
	for i := 0; i < T.NumMethods(); i++ {
		method := T.Method(i)
		entries = append(entries,
			mlir.NewFlatSymbolRefAttr(b.ctx, qualifiedFuncName(method)))
	}

	// Promoted methods (struct underlying only — interfaces don't promote,
	// and other underlying kinds can't have embedded fields).
	if _, isStruct := types.Unalias(T.Underlying()).(*types.Struct); isStruct {
		mset := types.NewMethodSet(types.NewPointer(T))
		for i := 0; i < mset.Len(); i++ {
			sel := mset.At(i)
			if len(sel.Index()) == 1 {
				// Directly declared — already in the entries above.
				continue
			}
			trampSym := b.promotedTrampolineSymbol(ctx, T, sel.Obj().Name())
			entries = append(entries,
				mlir.NewFlatSymbolRefAttr(b.ctx, trampSym))
		}
	}

	methodSymbols := mlir.NewArrayAttr(b.ctx, entries)
	result := goir.NewNamedType(underlyingType, identifier, methodSymbols)

	// Existing cache/recursion handling unchanged.
	if instCache := currentInstanceTypeCache(ctx); instCache != nil && containsTypeParam(T) {
		procSet := currentTypeProcessingSet(ctx)
		if procSet != nil && procSet[T] {
			b.typeCache[T] = result
		} else {
			instCache[T] = result
		}
	} else {
		b.typeCache[T] = result
	}
	return result
}

func (b *Builder) createMapType(ctx context.Context, T *types.Map) goir.MapType {
	// Create the key type.
	keyType := b.getRecursiveSafeElemType(ctx, T.Key())

	// Create the element type.
	elementType := b.getRecursiveSafeElemType(ctx, T.Elem())

	// Return the map type.
	return goir.NewMapType(keyType, elementType)
}

func (b *Builder) createPointerType(ctx context.Context, T *types.Pointer) goir.PointerType {
	// Resolve TypeParams in the element type so that pointers to generic type
	// parameters (e.g., *T where T = SomeNamedType) go through the deferred
	// pointer path and produce the same MLIR type as direct *SomeNamedType.
	elem := resolveType(ctx, T.Elem())

	// Guard against TypeParam index collision across generic scopes: if
	// resolving the element produces this pointer type itself, the TypeParam
	// belongs to a different generic scope and was incorrectly resolved.
	// Fall back to the global cache to break the cycle.
	if elem == types.Type(T) {
		if cached, ok := b.typeCache[T]; ok {
			return cached.(goir.PointerType)
		}
	}

	// Pointers to function signatures are stored as pointers to the runtime._func
	// struct.  Use the pre-built _funcPtr (a deferred pointer keyed by "runtime._func")
	// so that they share MLIR type identity with direct *runtime._func pointers.
	if _, ok := elem.(*types.Signature); ok {
		return b._funcPtr.(goir.PointerType)
	}

	cachePtr := func(ptrType goir.PointerType) {
		if instCache := currentInstanceTypeCache(ctx); instCache != nil && containsTypeParam(T) {
			procSet := currentTypeProcessingSet(ctx)
			if procSet != nil && procSet[T] {
				b.typeCache[T] = ptrType
			} else {
				instCache[T] = ptrType
			}
		} else {
			b.typeCache[T] = ptrType
			if currentTypeMap(ctx) == nil {
				b.ptrTypeCache[T.Elem()] = ptrType
			}
		}
	}

	if namedType, ok := resolveToNamed(elem); ok {
		// Determine the fully qualified name of the element type.
		qualName := b.namedTypeIdentifier(ctx, namedType)

		// Create the pointer type now. Its element type will be set later.
		ptrType := goir.NewDeferredPointerType(b.ctx, qualName)
		cachePtr(ptrType)

		// Guard against re-entering the same deferred pointer while its element
		// type is still being constructed (e.g., type P *P or mutually recursive
		// named types referenced by distinct *types.Pointer instances).
		if !ptrType.ElementType().IsNull() || b.activeDeferredPtrs[qualName] {
			return ptrType
		}
		b.activeDeferredPtrs[qualName] = true
		defer delete(b.activeDeferredPtrs, qualName)

		// Create the element type.
		elementType := b.getStoredTypeImpl(ctx, namedType)

		// Finally, set the pointer type's element type.
		if ptrType.ElementType().IsNull() {
			ptrType.SetElementType(elementType)
		}

		return ptrType
	}

	// Non-named cyclic pointers (e.g. `type T18 *[10]T19; type T19 T18` or `type P **P`)
	// cannot be constructed with immutable PointerType::get without infinite recursion;
	// use a canonically-keyed deferred pointer so all identical pointer types share identity.
	if isCyclicNonNamedPointer(elem) {
		ptrID := "$ptr:" + b.canonicalTypeKey(ctx, elem)
		ptrType := goir.NewDeferredPointerType(b.ctx, ptrID)
		cachePtr(ptrType)

		if !ptrType.ElementType().IsNull() || b.activeDeferredPtrs[ptrID] {
			return ptrType
		}
		b.activeDeferredPtrs[ptrID] = true
		defer delete(b.activeDeferredPtrs, ptrID)

		elementType := b.getStoredTypeImpl(ctx, T.Elem())
		if ptrType.ElementType().IsNull() {
			ptrType.SetElementType(elementType)
		}
		return ptrType
	}

	elementType := b.getStoredTypeImpl(ctx, T.Elem())
	return goir.NewPointerType(elementType)
}

// resolveToNamed peels through aliases to find a *types.Named.
func resolveToNamed(T types.Type) (*types.Named, bool) {
	T = types.Unalias(T)
	named, ok := T.(*types.Named)
	return named, ok
}

func (b *Builder) pointerOf(ctx context.Context, T types.Type) goir.PointerType {
	if currentTypeMap(ctx) == nil {
		b.typeCacheMutex.RLock()
		cached, ok := b.ptrTypeCache[T]
		b.typeCacheMutex.RUnlock()
		if ok {
			return cached
		}
	}
	return b.GetType(ctx, types.NewPointer(T)).(goir.PointerType)
}

func (b *Builder) funcPointerOf(ctx context.Context, T *types.Signature) goir.PointerType {
	// Create a pointer to the actual MLIR function type (not the _func struct).
	// This bypasses createPointerType which would redirect Signature pointers
	// to the _funcPtr deferred pointer.
	b.typeCacheMutex.Lock()
	defer b.typeCacheMutex.Unlock()
	fnType := b.getTypeImpl(ctx, T)
	return goir.NewPointerType(fnType)
}

func (b *Builder) createSliceType(ctx context.Context, T *types.Slice) goir.SliceType {
	// Create the element type
	elementType := b.getRecursiveSafeElemType(ctx, T.Elem())

	// Create the slice type
	return goir.NewSliceType(elementType)
}

// getRecursiveSafeElemType builds the MLIR element type for Slice, Chan, Map,
// and Array containers. If elem is a directly self-recursive named reference
// type (e.g. `type S []S`, `type Chan[T] chan Chan[T]`, `type M map[K]M`),
// MLIR cannot construct a cycle purely through immutable Named/Slice/Chan/Map
// types; return a layout-identical placeholder so every occurrence of the
// container type produces the same MLIR type.
func (b *Builder) getRecursiveSafeElemType(ctx context.Context, elem types.Type) mlir.TypeLike {
	resolved := elem
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(resolved) {
		resolved = resolveTypeInTypeMap(resolved, tm)
	}
	resolved = types.Unalias(resolveType(ctx, resolved))
	if named, ok := resolved.(*types.Named); ok && isImmutableRecursiveNamed(named) {
		switch u := types.Unalias(named.Underlying()).(type) {
		case *types.Slice:
			return goir.NewSliceType(b.ptr)
		case *types.Chan:
			return goir.NewChanType(b.ptr, chanDirToGoir(u.Dir()))
		case *types.Map:
			return goir.NewMapType(b.ptr, b.ptr)
		default:
			return b.ptr
		}
	}
	return b.getStoredTypeImpl(ctx, elem)
}

// isImmutableRecursiveNamed reports whether named reaches itself solely
// through immutable MLIR container types (Named, Slice, Chan, Map, Array)
// without crossing a mutable cycle-breaker (Struct, Interface, Pointer).
func isImmutableRecursiveNamed(target *types.Named) bool {
	var visited []*types.Named
	var walk func(types.Type) bool
	walk = func(T types.Type) bool {
		switch T := types.Unalias(T).(type) {
		case *types.Named:
			if T == target || types.Identical(T, target) {
				return true
			}
			for _, v := range visited {
				if v == T || types.Identical(v, T) {
					return false
				}
			}
			visited = append(visited, T)
			return walk(T.Underlying())
		case *types.Slice:
			return walk(T.Elem())
		case *types.Chan:
			return walk(T.Elem())
		case *types.Array:
			return walk(T.Elem())
		case *types.Map:
			return walk(T.Key()) || walk(T.Elem())
		default:
			return false
		}
	}
	return walk(target.Underlying())
}

// isCyclicNonNamedPointer reports whether a pointer whose element type is elem
// participates in a type cycle without crossing Struct or Interface (which
// already break cycles via named MLIR types).
func isCyclicNonNamedPointer(elem types.Type) bool {
	var walk func(T types.Type, path []*types.Named) bool
	walk = func(T types.Type, path []*types.Named) bool {
		switch T := types.Unalias(T).(type) {
		case *types.Named:
			for _, p := range path {
				if p == T || types.Identical(p, T) {
					return true
				}
			}
			return walk(T.Underlying(), append(path, T))
		case *types.Pointer:
			return walk(T.Elem(), path)
		case *types.Array:
			return walk(T.Elem(), path)
		case *types.Slice:
			return walk(T.Elem(), path)
		case *types.Chan:
			return walk(T.Elem(), path)
		case *types.Map:
			return walk(T.Key(), path) || walk(T.Elem(), path)
		default:
			return false
		}
	}
	return walk(elem, nil)
}

// canonicalTypeKey produces a stable, collision-free key for T within ctx
// (including local-type disambiguation and resolved generic type arguments).
func (b *Builder) canonicalTypeKey(ctx context.Context, T types.Type) string {
	return b.canonicalTypeKeyImpl(ctx, T, map[types.Type]bool{})
}

func (b *Builder) canonicalTypeKeyImpl(ctx context.Context, T types.Type, visited map[types.Type]bool) string {
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, tm)
	}
	T = types.Unalias(resolveType(ctx, T))
	switch T := T.(type) {
	case *types.Named:
		return b.namedTypeIdentifierImpl(ctx, T, visited)
	case *types.Pointer:
		return "*" + b.canonicalTypeKeyImpl(ctx, T.Elem(), visited)
	case *types.Array:
		return fmt.Sprintf("[%d]%s", T.Len(), b.canonicalTypeKeyImpl(ctx, T.Elem(), visited))
	case *types.Slice:
		return "[]" + b.canonicalTypeKeyImpl(ctx, T.Elem(), visited)
	case *types.Chan:
		return fmt.Sprintf("chan(%d)%s", T.Dir(), b.canonicalTypeKeyImpl(ctx, T.Elem(), visited))
	case *types.Map:
		return fmt.Sprintf("map[%s]%s", b.canonicalTypeKeyImpl(ctx, T.Key(), visited), b.canonicalTypeKeyImpl(ctx, T.Elem(), visited))
	case *types.Struct:
		if visited[T] {
			return "struct{...}"
		}
		visited[T] = true
		defer delete(visited, T)
		parts := make([]string, T.NumFields())
		for i := range T.NumFields() {
			f := T.Field(i)
			ft := b.canonicalTypeKeyImpl(ctx, f.Type(), visited)
			tag := T.Tag(i)
			if f.Embedded() {
				parts[i] = ft
			} else {
				parts[i] = f.Name() + " " + ft
			}
			if tag != "" {
				parts[i] += fmt.Sprintf(" %q", tag)
			}
		}
		return "struct{" + strings.Join(parts, ";") + "}"
	case *types.Interface:
		if T.NumMethods() == 0 {
			return "interface{}"
		}
		if visited[T] {
			return "interface{...}"
		}
		visited[T] = true
		defer delete(visited, T)
		parts := make([]string, T.NumMethods())
		for i := range T.NumMethods() {
			m := T.Method(i)
			sig := m.Type().(*types.Signature)
			parts[i] = m.Name() + b.canonicalSigKey(ctx, sig, visited)
		}
		return "interface{" + strings.Join(parts, ";") + "}"
	case *types.Signature:
		return "func" + b.canonicalSigKey(ctx, T, visited)
	default:
		return types.TypeString(T, nil)
	}
}

func (b *Builder) canonicalSigKey(ctx context.Context, sig *types.Signature, visited map[types.Type]bool) string {
	params := make([]string, sig.Params().Len())
	for i := range sig.Params().Len() {
		pt := b.canonicalTypeKeyImpl(ctx, sig.Params().At(i).Type(), visited)
		if sig.Variadic() && i == sig.Params().Len()-1 {
			pt = "..." + strings.TrimPrefix(pt, "[]")
		}
		params[i] = pt
	}
	results := make([]string, sig.Results().Len())
	for i := range sig.Results().Len() {
		results[i] = b.canonicalTypeKeyImpl(ctx, sig.Results().At(i).Type(), visited)
	}
	out := "(" + strings.Join(params, ",") + ")"
	if len(results) == 1 {
		out += " " + results[0]
	} else if len(results) > 1 {
		out += " (" + strings.Join(results, ",") + ")"
	}
	return out
}

func (b *Builder) createSignatureType(ctx context.Context, T *types.Signature) goir.FunctionType {
	var receiver mlir.TypeLike
	var inputs []mlir.TypeLike
	var results []mlir.TypeLike

	if T.Recv() != nil {
		// The receiver is always the first parameter to a method.
		receiver = b.getStoredTypeImpl(ctx, T.Recv().Type())
	}

	for i := 0; i < T.Params().Len(); i++ {
		inputs = append(inputs, b.getStoredTypeImpl(ctx, T.Params().At(i).Type()))
	}

	for i := 0; i < T.Results().Len(); i++ {
		results = append(results, b.getStoredTypeImpl(ctx, T.Results().At(i).Type()))
	}

	return goir.NewFunctionType(b.ctx, receiver, inputs, results)
}

func (b *Builder) createStructType(ctx context.Context, T *types.Struct) goir.StructType {
	identifier := currentIdentifier(ctx)

	// Unset the name in a new context
	ctx = context.WithValue(ctx, identifierKey{}, "")

	var structType goir.StructType
	if len(identifier) > 0 {
		if cached, ok := b.namedStructCache[identifier]; ok {
			return cached
		}
		structType = goir.NewNamedStructType(b.ctx, identifier)

		// Prevent infinite recursion when mutually recursive types are encountered.
		b.namedStructCache[identifier] = structType
	}

	// Create the struct field types
	var fieldNames []mlir.StringAttr
	var fieldTags []mlir.StringAttr
	var fieldTypes []mlir.TypeLike
	for i := 0; i < T.NumFields(); i++ {
		f := T.Field(i)
		fieldNames = append(fieldNames, mlir.NewStringAttr(b.ctx, f.Name()))
		fieldTypes = append(fieldTypes, b.getStoredTypeImpl(ctx, f.Type()))
		tag := T.Tag(i)
		if !f.Exported() && f.Name() != "_" && f.Pkg() != nil {
			pkgKey := f.Pkg().Path()
			if f.Pkg().Name() == "main" {
				pkgKey = "main"
			}
			tag = "\x02" + pkgKey + "\x02" + tag
		}
		if f.Embedded() {
			tag = "\x01" + tag
		}
		fieldTags = append(fieldTags, mlir.NewStringAttr(b.ctx, tag))
	}

	if len(identifier) > 0 {
		// Set the struct body
		goir.SetStructTypeBody(structType, fieldNames, fieldTypes, fieldTags)
	} else {
		// Create a literal struct
		structType = goir.NewLiteralStructType(b.ctx, fieldNames, fieldTypes, fieldTags)
	}

	return structType
}

func (b *Builder) GetStoredType(ctx context.Context, T types.Type) mlir.TypeLike {
	if t, ok := b.lookupBasicType(T); ok {
		return t
	}
	resolved := resolveType(ctx, T)
	if t, ok := b.lookupBasicType(resolved); ok {
		return t
	}
	if isCFuncPtrType(resolved) {
		return b.ptr
	}
	if _, isSig := baseType(resolved).(*types.Signature); isSig {
		return b._func
	}
	if cached, ok := b.lookupCachedType(ctx, resolved); ok {
		return cached
	}
	b.typeCacheMutex.Lock()
	defer b.typeCacheMutex.Unlock()
	return b.getStoredTypeImpl(ctx, T)
}

// getStoredTypeImpl is the lock-free version of GetStoredType for internal use.
func (b *Builder) getStoredTypeImpl(ctx context.Context, T types.Type) mlir.TypeLike {
	if t, ok := b.lookupBasicType(T); ok {
		return t
	}
	// First attempt to resolve type params.
	T = resolveType(ctx, T)

	if isCFuncPtrType(T) {
		return b.ptr
	}
	switch baseType(T).(type) {
	case *types.Signature:
		// This variable is a function, so use the _func struct type.
		return b._func
	default:
		return b.getTypeImpl(ctx, T)
	}
}

func (b *Builder) exprTypeHasFlags(ctx context.Context, expr ast.Expr, flags ...types.BasicInfo) bool {
	info := currentInfo(ctx)

	// Look the type information about the input expression, resolving type
	// parameters in a generic function instance.
	T := info.TypeOf(expr)
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, typeMap)
	}
	return typeHasFlags(resolveType(ctx, T), flags...)
}

func typeHasFlags(T types.Type, flags ...types.BasicInfo) bool {
	T = types.Unalias(T)
	_T, ok := T.(*types.Basic)
	if !ok {
		_T, ok = T.Underlying().(*types.Basic)
	}

	if ok {
		for _, flag := range flags {
			if _T.Info()&flag == 0 {
				return false
			}
		}
		return true
	}
	return false
}

func isBasicKind(T types.Type, kind types.BasicKind) bool {
	if T, ok := T.(*types.Basic); ok {
		return T.Kind() == kind
	}
	return false
}

func isNil(T types.Type) bool {
	switch T := T.(type) {
	case *types.Tuple:
		return T == nil
	default:
		return isBasicKind(T, types.UntypedNil)
	}
}

func isUntyped(T types.Type) bool {
	if T == nil {
		return true
	}
	return typeHasFlags(T, types.IsUntyped)
}

func typeIs[KIND types.Type](T types.Type) bool {
	// An alias stands for the type it names: typeIs[*types.Named] must be
	// true for an alias of a named type.
	T = types.Unalias(T)
	_, ok := T.(KIND)
	if !ok {
		_, ok = T.Underlying().(KIND)
	}
	return ok
}

func isPointer(T types.Type) bool {
	T = T.Underlying()
	switch T := T.(type) {
	case *types.Pointer:
		return true
	case *types.Basic:
		if T.Kind() == types.UnsafePointer {
			return true
		}
	}
	return false
}

func isUnsafePointer(T types.Type) bool {
	if T, ok := T.Underlying().(*types.Basic); ok {
		return T.Kind() == types.UnsafePointer
	}
	return false
}

func findStructField(name string, T *types.Struct) (int, *types.Var) {
	for i := 0; i < T.NumFields(); i++ {
		v := T.Field(i)
		if name == v.Name() {
			return i, v
		}
	}
	return -1, nil
}

func baseStructTypeOf(T types.Type) *types.Struct {
	T = types.Unalias(T)
	switch T := T.(type) {
	case *types.Named:
		return baseStructTypeOf(T.Underlying())
	case *types.Pointer:
		return baseStructTypeOf(T.Elem())
	case *types.Struct:
		return T
	default:
		return nil
	}
}

// containsTypeParam reports whether T directly or transitively contains a
// types.TypeParam.  It does NOT follow Named.Underlying() to avoid false
// positives on concrete named types that happen to be defined in a generic
// context; Named types are only flagged when they carry unsubstituted type
// arguments.
func containsTypeParam(T types.Type) bool {
	switch T := T.(type) {
	case *types.Alias:
		return containsTypeParam(types.Unalias(T))
	case *types.TypeParam:
		return true
	case *types.Pointer:
		return containsTypeParam(T.Elem())
	case *types.Array:
		return containsTypeParam(T.Elem())
	case *types.Slice:
		return containsTypeParam(T.Elem())
	case *types.Map:
		return containsTypeParam(T.Key()) || containsTypeParam(T.Elem())
	case *types.Chan:
		return containsTypeParam(T.Elem())
	case *types.Struct:
		for i := range T.NumFields() {
			if containsTypeParam(T.Field(i).Type()) {
				return true
			}
		}
		return false
	case *types.Interface:
		for i := range T.NumMethods() {
			sig := T.Method(i).Type().(*types.Signature)
			for j := range sig.Params().Len() {
				if containsTypeParam(sig.Params().At(j).Type()) {
					return true
				}
			}
			for j := range sig.Results().Len() {
				if containsTypeParam(sig.Results().At(j).Type()) {
					return true
				}
			}
		}
		return false
	case *types.Named:
		if ta := T.TypeArgs(); ta != nil {
			for i := range ta.Len() {
				if containsTypeParam(ta.At(i)) {
					return true
				}
			}
		}
		return false
	case *types.Signature:
		// Uninstantiated generic function/method signatures bind their own type
		// parameters and cannot reference an enclosing function's type parameters.
		if T.TypeParams().Len() > 0 || T.RecvTypeParams().Len() > 0 {
			return false
		}
		for i := range T.Params().Len() {
			if containsTypeParam(T.Params().At(i).Type()) {
				return true
			}
		}
		for i := range T.Results().Len() {
			if containsTypeParam(T.Results().At(i).Type()) {
				return true
			}
		}
		if T.Recv() != nil {
			return containsTypeParam(T.Recv().Type())
		}
		return false
	default:
		return false
	}
}

func baseType(T types.Type) types.Type {
	T = types.Unalias(T)
	for {
		if named, ok := T.(*types.Named); ok {
			T = named.Underlying()
			continue
		}
		return T
	}
}

func (b *Builder) widthOf(T mlir.TypeLike) int {
	if complexType, ok := mlir.AsComplexType(T); ok {
		return b.widthOf(complexType.ElementType()) * 2
	} else if floatType, ok := mlir.AsFloatType(T); ok {
		return floatType.Width()
	} else if intType, ok := goir.AsIntegerType(T); ok {
		width := intType.Width()
		if width == 0 {
			return int(b.config.Sizes.WordSize * 8)
		}
		return width
	} else if untyped, ok := goir.AsUntypedType(T); ok {
		switch untyped.BasicKind() {
		case goir.BasicTypeComplex:
			return 64
		case goir.BasicTypeFloat:
			return 64
		case goir.BasicTypeInteger:
			return int(b.config.Sizes.WordSize) * 8
		default:
			panic("invalid basic type")
		}
	}
	panic("unreachable")
}

func isSigned(T mlir.TypeLike) bool {
	if goir.TypeIsUntyped(T) {
		return true
	}

	// Look through named types (type MyInt int).
	intT, ok := goir.AsIntegerType(goir.GetBaseType(T))
	if !ok {
		panic("invalid type")
	}
	return intT.IsSigned()
}

func isUnsigned(T mlir.TypeLike) bool {
	if goir.TypeIsUntyped(T) {
		return true
	}

	// Look through named types (type MyInt int).
	intT, ok := goir.AsIntegerType(goir.GetBaseType(T))
	if !ok {
		panic("invalid type")
	}
	return intT.IsUnsigned()
}

func isUintptr(T mlir.TypeLike) bool {
	if goir.TypeIsUntyped(T) {
		return true
	}

	intT, ok := goir.AsIntegerType(T)
	if !ok {
		panic("invalid type")
	}
	return intT.IsUintptr()
}

// resolveTypeInTypeMap resolves any TypeParams embedded in T using the given
// typeMap, with cycle detection.  If a TypeParam resolves to a type that
// transitively contains the same TypeParam index, the cycle is broken by
// leaving the inner TypeParam unresolved (it will be resolved by getTypeImpl's
// normal TypeParam handling on the next recursion).
func resolveTypeInTypeMap(T types.Type, typeMap TypeParamMap) types.Type {
	return resolveTypeInTypeMapImpl(T, typeMap, map[*types.TypeParam]bool{})
}

func resolveTypeInTypeMapImpl(T types.Type, typeMap TypeParamMap, visited map[*types.TypeParam]bool) types.Type {
	switch T := T.(type) {
	case *types.Alias:
		return resolveTypeInTypeMapImpl(types.Unalias(T), typeMap, visited)
	case *types.TypeParam:
		if visited[T] {
			// Cycle detected — leave this TypeParam unresolved to break it.
			return T
		}
		if resolved := typeMap.Lookup(T); resolved != nil && resolved != T {
			visited[T] = true
			result := resolveTypeInTypeMapImpl(resolved, typeMap, visited)
			delete(visited, T)
			return result
		}
		return T
	case *types.Pointer:
		elem := resolveTypeInTypeMapImpl(T.Elem(), typeMap, visited)
		if elem == T.Elem() {
			return T
		}
		return types.NewPointer(elem)
	case *types.Slice:
		elem := resolveTypeInTypeMapImpl(T.Elem(), typeMap, visited)
		if elem == T.Elem() {
			return T
		}
		return types.NewSlice(elem)
	case *types.Array:
		elem := resolveTypeInTypeMapImpl(T.Elem(), typeMap, visited)
		if elem == T.Elem() {
			return T
		}
		return types.NewArray(elem, T.Len())
	case *types.Map:
		key := resolveTypeInTypeMapImpl(T.Key(), typeMap, visited)
		val := resolveTypeInTypeMapImpl(T.Elem(), typeMap, visited)
		if key == T.Key() && val == T.Elem() {
			return T
		}
		return types.NewMap(key, val)
	case *types.Chan:
		elem := resolveTypeInTypeMapImpl(T.Elem(), typeMap, visited)
		if elem == T.Elem() {
			return T
		}
		return types.NewChan(T.Dir(), elem)
	case *types.Struct:
		changed := false
		fields := make([]*types.Var, T.NumFields())
		tags := make([]string, T.NumFields())
		for i := range T.NumFields() {
			f := T.Field(i)
			tags[i] = T.Tag(i)
			ft := resolveTypeInTypeMapImpl(f.Type(), typeMap, visited)
			if ft != f.Type() {
				changed = true
				fields[i] = types.NewField(f.Pos(), f.Pkg(), f.Name(), ft, f.Embedded())
			} else {
				fields[i] = f
			}
		}
		if !changed {
			return T
		}
		return types.NewStruct(fields, tags)
	case *types.Interface:
		if T.NumMethods() == 0 {
			return T
		}
		changed := false
		methods := make([]*types.Func, T.NumMethods())
		for i := range T.NumMethods() {
			m := T.Method(i)
			sig := m.Type().(*types.Signature)
			sigChanged := false
			resolveTuple := func(tup *types.Tuple) *types.Tuple {
				if tup == nil {
					return nil
				}
				vars := make([]*types.Var, tup.Len())
				tupChanged := false
				for j := range tup.Len() {
					v := tup.At(j)
					vt := resolveTypeInTypeMapImpl(v.Type(), typeMap, visited)
					if vt != v.Type() {
						tupChanged = true
						sigChanged = true
						vars[j] = types.NewVar(v.Pos(), v.Pkg(), v.Name(), vt)
					} else {
						vars[j] = v
					}
				}
				if !tupChanged {
					return tup
				}
				return types.NewTuple(vars...)
			}
			params := resolveTuple(sig.Params())
			results := resolveTuple(sig.Results())
			if sigChanged {
				changed = true
				newSig := types.NewSignatureType(nil, nil, nil, params, results, sig.Variadic())
				methods[i] = types.NewFunc(m.Pos(), m.Pkg(), m.Name(), newSig)
			} else {
				// Re-bind with nil receiver so NewInterfaceType attaches the new interface.
				newSig := types.NewSignatureType(nil, nil, nil, sig.Params(), sig.Results(), sig.Variadic())
				methods[i] = types.NewFunc(m.Pos(), m.Pkg(), m.Name(), newSig)
			}
		}
		if !changed {
			return T
		}
		iface := types.NewInterfaceType(methods, nil)
		iface.Complete()
		return iface
	case *types.Signature:
		// Uninstantiated generic function/method signatures bind their own type
		// parameters and must not have them rewritten by an enclosing typeMap.
		if T.TypeParams().Len() > 0 || T.RecvTypeParams().Len() > 0 {
			return T
		}
		changed := false
		var recv *types.Var
		if r := T.Recv(); r != nil {
			rt := resolveTypeInTypeMapImpl(r.Type(), typeMap, visited)
			if rt != r.Type() {
				changed = true
				recv = types.NewVar(r.Pos(), r.Pkg(), r.Name(), rt)
			} else {
				recv = r
			}
		}
		resolveTuple := func(tup *types.Tuple) *types.Tuple {
			if tup == nil {
				return nil
			}
			vars := make([]*types.Var, tup.Len())
			tupChanged := false
			for i := range tup.Len() {
				v := tup.At(i)
				vt := resolveTypeInTypeMapImpl(v.Type(), typeMap, visited)
				if vt != v.Type() {
					tupChanged = true
					changed = true
					vars[i] = types.NewVar(v.Pos(), v.Pkg(), v.Name(), vt)
				} else {
					vars[i] = v
				}
			}
			if !tupChanged {
				return tup
			}
			return types.NewTuple(vars...)
		}
		params := resolveTuple(T.Params())
		results := resolveTuple(T.Results())
		if !changed {
			return T
		}
		return types.NewSignatureType(recv, nil, nil, params, results, T.Variadic())
	case *types.Named:
		typeArgs := T.TypeArgs()
		if typeArgs == nil || typeArgs.Len() == 0 {
			return T
		}
		newArgs := make([]types.Type, typeArgs.Len())
		changed := false
		for i := 0; i < typeArgs.Len(); i++ {
			newArgs[i] = resolveTypeInTypeMapImpl(typeArgs.At(i), typeMap, visited)
			if newArgs[i] != typeArgs.At(i) {
				changed = true
			}
		}
		if !changed {
			return T
		}
		inst, err := types.Instantiate(nil, T.Origin(), newArgs, false)
		if err != nil {
			panic(fmt.Sprintf("failed to instantiate type in resolveTypeInTypeMap: %v", err))
		}
		return inst
	default:
		return T
	}
}

func resolveType(ctx context.Context, T types.Type) types.Type {
	if typeParam, ok := T.(*types.TypeParam); ok {
		typeMap := currentTypeMap(ctx)
		if typeMap != nil {
			if resolvedT := typeMap.Lookup(typeParam); resolvedT != nil {
				return resolvedT
			}
		}
	}
	return T
}
