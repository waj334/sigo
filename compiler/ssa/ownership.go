package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// ownershipKind classifies a Go type with respect to SiGo's ownership and
// borrow-checking model.
type ownershipKind uint8

const (
	ownKindNone ownershipKind = iota
	ownKindBox
	ownKindSlice
	ownKindMap
	ownKindChan
	ownKindRef
	ownKindMut
	ownKindRefSlice
	ownKindMutSlice
	ownKindAffineUser
)

// indexNamedTypeOrigins records the declared RHS type of every named type
// definition (`type Foo Bar`) across all loaded packages so named borrow/owner
// wrappers such as `type FrameRef mem.Ref[FrameBuf]` inherit the ownership
// classification of their underlying mem.* type.
func (b *Builder) indexNamedTypeOrigins(pkgs []*Package) {
	for _, pkg := range pkgs {
		if pkg.TypesInfo == nil {
			continue
		}
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				gen, ok := decl.(*ast.GenDecl)
				if !ok || gen.Tok != token.TYPE {
					continue
				}
				for _, spec := range gen.Specs {
					ts, ok := spec.(*ast.TypeSpec)
					if !ok || ts.Assign.IsValid() {
						continue
					}
					def, ok := pkg.TypesInfo.Defs[ts.Name].(*types.TypeName)
					if !ok || def == nil {
						continue
					}
					if rhs := pkg.TypesInfo.TypeOf(ts.Type); rhs != nil {
						b.namedTypeOrigin[def] = rhs
					}
				}
			}
		}
	}
}

// classifyOwnershipType returns the ownershipKind of t, unwrapping type
// aliases and named wrapper definitions (`type FrameRef mem.Ref[T]`).
func (b *Builder) classifyOwnershipType(t types.Type) ownershipKind {
	if t == nil {
		return ownKindNone
	}
	visited := map[*types.TypeName]bool{}
	cur := t
	for cur != nil {
		cur = types.Unalias(cur)
		named, ok := cur.(*types.Named)
		if !ok {
			return ownKindNone
		}
		obj := named.Obj()
		if obj == nil || visited[obj] {
			return ownKindNone
		}
		visited[obj] = true

		if pkg := obj.Pkg(); pkg != nil && pkg.Path() == "mem" {
			switch obj.Name() {
			case "Box":
				return ownKindBox
			case "Slice":
				return ownKindSlice
			case "Map":
				return ownKindMap
			case "Chan":
				return ownKindChan
			case "Ref":
				return ownKindRef
			case "Mut":
				return ownKindMut
			case "RefSlice":
				return ownKindRefSlice
			case "MutSlice":
				return ownKindMutSlice
			}
		}

		// Check for explicit //sigo:affine or a registered //sigo:drop method on
		// this named type (any type with a deterministic destructor is affine).
		if b.config.Program != nil && b.config.Program.Symbols != nil {
			sym := qualifiedName(obj.Name(), obj.Pkg())
			symInfo := b.config.Program.Symbols.LookupSymbolInfo(sym)
			if symInfo.IsAffine || symInfo.DropMethod != "" {
				return ownKindAffineUser
			}
		}

		// Follow named type definition origin (`type FrameRef mem.Ref[T]`).
		origin := named.Origin()
		var rhs types.Type
		if origin != nil && origin.Obj() != nil {
			rhs = b.namedTypeOrigin[origin.Obj()]
		}
		if rhs == nil {
			rhs = b.namedTypeOrigin[obj]
		}
		cur = rhs
	}
	return ownKindNone
}

func (b *Builder) isBorrowType(t types.Type) bool {
	switch b.classifyOwnershipType(t) {
	case ownKindRef, ownKindMut, ownKindRefSlice, ownKindMutSlice:
		return true
	default:
		return false
	}
}

func (b *Builder) isMutBorrowType(t types.Type) bool {
	switch b.classifyOwnershipType(t) {
	case ownKindMut, ownKindMutSlice:
		return true
	default:
		return false
	}
}

// isAffineType reports whether values of type t have move semantics.
func (b *Builder) isAffineType(t types.Type) bool {
	return b.isAffineTypeRec(t, map[types.Type]bool{})
}

func (b *Builder) isAffineTypeRec(t types.Type, visited map[types.Type]bool) bool {
	if t == nil {
		return false
	}
	t = types.Unalias(t)
	if visited[t] {
		return false
	}
	visited[t] = true

	switch b.classifyOwnershipType(t) {
	case ownKindBox, ownKindSlice, ownKindMap, ownKindChan, ownKindMut, ownKindMutSlice, ownKindAffineUser:
		return true
	case ownKindRef, ownKindRefSlice:
		// Shared borrows are Copy.
		return false
	}

	// Check named interfaces participating in ownership contracts: an interface
	// with explicit receiver-mode annotations is Copy if all methods are
	// //sigo:ro, and Affine if any method is //sigo:mut, //sigo:move, or
	// unannotated alongside //sigo:ro methods.
	if named, ok := t.(*types.Named); ok {
		if iface, isIface := named.Underlying().(*types.Interface); isIface && b.config.Program != nil && b.config.Program.Symbols != nil {
			hasAnyAnnotation := false
			hasMutableOrMove := false
			for i := 0; i < iface.NumMethods(); i++ {
				m := iface.Method(i)
				sym := qualifiedName(named.Obj().Name()+"."+m.Name(), named.Obj().Pkg())
				mode := b.config.Program.Symbols.LookupSymbolInfo(sym).ReceiverMode
				if mode != "" {
					hasAnyAnnotation = true
					if mode == "mut" || mode == "move" {
						hasMutableOrMove = true
					}
				} else {
					// Unannotated interface methods default to //sigo:mut when the
					// interface participates in ownership annotations.
					hasMutableOrMove = true
				}
			}
			if hasAnyAnnotation {
				return hasMutableOrMove
			}
			return false
		}
	}

	switch u := t.Underlying().(type) {
	case *types.Struct:
		for i := 0; i < u.NumFields(); i++ {
			if b.isAffineTypeRec(u.Field(i).Type(), visited) {
				return true
			}
		}
	case *types.Array:
		if u.Len() > 0 {
			return b.isAffineTypeRec(u.Elem(), visited)
		}
	}
	return false
}

// lifetimePair encodes a (resultIdx, paramIdx) borrow derivation edge.
type lifetimePair struct {
	resultIdx int64
	paramIdx  int64
}

// parsedLifetimeSpec holds the parsed form of a //sigo:lifetime directive.
type parsedLifetimeSpec struct {
	// entries[i] is the list of parameter names for return position i, or nil
	// for skipped (`_`) positions.
	entries  [][]string
	disjoint bool
}

// parseLifetimeSpec parses the concise //sigo:lifetime syntax:
//   - `,` separates positional return entries (left to right)
//   - `|` unions multiple input parameter names for one return
//   - `_` skips a non-borrow return position
//   - trailing `disjoint` marks non-overlapping mutable outputs
//
// Examples: "a", "a|b", "a|b, b", "_, a", "m, m disjoint".
func parseLifetimeSpec(spec string) parsedLifetimeSpec {
	s := strings.TrimSpace(spec)
	var out parsedLifetimeSpec
	if s == "" {
		return out
	}

	// Check for trailing "disjoint" modifier.
	if fields := strings.Fields(s); len(fields) > 0 && fields[len(fields)-1] == "disjoint" {
		out.disjoint = true
		s = strings.TrimSpace(strings.TrimSuffix(s, "disjoint"))
	}
	if s == "" {
		return out
	}

	parts := strings.Split(s, ",")
	out.entries = make([][]string, len(parts))
	for i, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" || part == "_" {
			continue
		}
		alters := strings.Split(part, "|")
		for _, a := range alters {
			name := strings.TrimSpace(a)
			if name != "" && name != "_" {
				out.entries[i] = append(out.entries[i], name)
			}
		}
	}
	return out
}

// computeLifetimeMap builds the (resultIdx, paramIdx) pairs for a function,
// honoring explicit //sigo:lifetime directives first and falling back to
// Rust-style lifetime elision for functions returning borrow types.
func (b *Builder) computeLifetimeMap(ctx context.Context, data *funcData) ([]lifetimePair, bool) {
	if data.signature == nil {
		return nil, false
	}
	results := data.signature.Results()
	if results == nil || results.Len() == 0 {
		return nil, false
	}

	// Map parameter names to their go.func input indices (receiver is 0 if
	// present; parameters follow).
	paramIndexByName := map[string]int64{}
	argOffset := int64(0)
	if data.signature.Recv() != nil {
		if recvName := data.signature.Recv().Name(); recvName != "" && recvName != "_" {
			paramIndexByName[recvName] = 0
		}
		argOffset = 1
	}
	params := data.signature.Params()
	for i := 0; i < params.Len(); i++ {
		if name := params.At(i).Name(); name != "" && name != "_" {
			paramIndexByName[name] = argOffset + int64(i)
		}
	}

	// Identify which result slots hold borrow types.
	var borrowResultIndices []int64
	for i := 0; i < results.Len(); i++ {
		resT := results.At(i).Type()
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(resT) {
			resT = resolveTypeInTypeMap(resT, tm)
		}
		if b.isBorrowType(resT) {
			borrowResultIndices = append(borrowResultIndices, int64(i))
		}
	}

	if data.lifetimeSpec != "" {
		parsed := parseLifetimeSpec(data.lifetimeSpec)
		var pairs []lifetimePair
		// If the directive lists one entry per total result, map entry i to
		// result i; otherwise if it lists one entry per borrow result, map
		// entry k to the k-th borrow result.
		useBorrowPositions := len(parsed.entries) != results.Len() && len(parsed.entries) == len(borrowResultIndices)
		for i, names := range parsed.entries {
			if len(names) == 0 {
				continue
			}
			var resIdx int64
			if useBorrowPositions {
				resIdx = borrowResultIndices[i]
			} else if i < results.Len() {
				resIdx = int64(i)
			} else {
				continue
			}
			for _, name := range names {
				if paramIdx, ok := paramIndexByName[name]; ok {
					pairs = append(pairs, lifetimePair{resultIdx: resIdx, paramIdx: paramIdx})
				}
			}
		}
		return pairs, parsed.disjoint
	}

	// No explicit //sigo:lifetime directive: apply Rust-style elision when the
	// function returns at least one borrow type.
	if len(borrowResultIndices) == 0 {
		return nil, false
	}

	// Elision rule 1 (methods): if there is a receiver, all returned borrows
	// tie to the receiver (input 0).
	if data.signature.Recv() != nil {
		pairs := make([]lifetimePair, 0, len(borrowResultIndices))
		for _, resIdx := range borrowResultIndices {
			pairs = append(pairs, lifetimePair{resultIdx: resIdx, paramIdx: 0})
		}
		return pairs, false
	}

	// Elision rule 2 (free functions): if exactly one input parameter is a
	// borrow, pointer, or slice, all returned borrows tie to that parameter.
	var candidateInputs []int64
	for i := 0; i < params.Len(); i++ {
		pt := params.At(i).Type()
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(pt) {
			pt = resolveTypeInTypeMap(pt, tm)
		}
		if b.isBorrowType(pt) {
			candidateInputs = append(candidateInputs, int64(i))
			continue
		}
		switch types.Unalias(pt).Underlying().(type) {
		case *types.Pointer, *types.Slice:
			candidateInputs = append(candidateInputs, int64(i))
		}
	}
	if len(candidateInputs) == 1 {
		pairs := make([]lifetimePair, 0, len(borrowResultIndices))
		for _, resIdx := range borrowResultIndices {
			pairs = append(pairs, lifetimePair{resultIdx: resIdx, paramIdx: candidateInputs[0]})
		}
		return pairs, false
	}

	return nil, false
}

// attachOwnershipFuncAttrs attaches Phase 2 ownership metadata attributes
// (`go.lifetime_map`, `go.lifetime_disjoint`, `go.receiver_mode`,
// `go.drop_type`, `go.trusted`, `go.safe`) to a `go.func` operation state.
func (b *Builder) attachOwnershipFuncAttrs(ctx context.Context, state *mlir.OperationState, data *funcData) {
	if data.isTrusted {
		state.AddAttributes(b.namedOf("go.trusted", mlir.NewUnitAttr(b.ctx)))
	}
	if data.isSafe {
		state.AddAttributes(b.namedOf("go.safe", mlir.NewUnitAttr(b.ctx)))
	}
	if data.receiverMode != "" {
		state.AddAttributes(b.namedOf("go.receiver_mode", mlir.NewStringAttr(b.ctx, data.receiverMode)))
	}
	if data.dropType != "" {
		state.AddAttributes(b.namedOf("go.drop_type", mlir.NewStringAttr(b.ctx, data.dropType)))
	}
	if pairs, disjoint := b.computeLifetimeMap(ctx, data); len(pairs) > 0 {
		entries := make([]mlir.AttributeLike, len(pairs))
		for i, pair := range pairs {
			entries[i] = mlir.NewArrayAttr(b.ctx, []mlir.AttributeLike{
				b.intAttr(pair.resultIdx),
				b.intAttr(pair.paramIdx),
			})
		}
		state.AddAttributes(b.namedOf("go.lifetime_map", mlir.NewArrayAttr(b.ctx, entries)))
		if disjoint {
			state.AddAttributes(b.namedOf("go.lifetime_disjoint", mlir.NewUnitAttr(b.ctx)))
		}
	}
}

// baseSymbolName strips any monomorphization suffix (`$instance_...`) from a
// GoIR function symbol name so ownership emission recognizes generic
// instantiations such as `mem.Borrow$instance_...` or `mem.Box.Ref$instance_...`.
func baseSymbolName(sym string) string {
	if idx := strings.Index(sym, "$instance_"); idx >= 0 {
		return sym[:idx]
	}
	return sym
}

func isGoPointerValue(v mlir.ValueLike) bool {
	if v == nil || v.IsNull() {
		return false
	}
	_, ok := goir.AsPointerType(v.Type())
	return ok
}

// resolveMoveSourcePlace returns the GoIR pointer to the storage slot of expr
// when expr refers to a local or global variable, without allocating a stack
// copy for read-only / rvalue expressions.
func (b *Builder) resolveMoveSourcePlace(ctx context.Context, expr ast.Expr, location mlir.LocationLike) mlir.ValueLike {
	if expr == nil {
		return nil
	}
	switch e := ast.Unparen(expr).(type) {
	case *ast.Ident:
		if e.Name == "_" {
			return nil
		}
		obj := b.objectOf(ctx, e)
		if obj == nil {
			return nil
		}
		val := b.lookupValue(ctx, obj)
		switch lv := val.(type) {
		case LocalValue:
			if isGoPointerValue(lv.ptr) {
				return lv.ptr
			}
		case *LocalValue:
			if lv != nil && isGoPointerValue(lv.ptr) {
				return lv.ptr
			}
		case GlobalValue:
			return lv.Pointer(ctx, location)
		case *GlobalValue:
			if lv != nil {
				return lv.Pointer(ctx, location)
			}
		}
	}
	return nil
}

// emitOwnTransfer wraps val in `go.own.move` (for affine values) or
// `go.own.reborrow` (for `Mut`/`MutSlice` values when allowMutReborrow is true,
// implementing implicit mutable reborrowing at call sites and method receivers).
func (b *Builder) emitOwnTransfer(
	ctx context.Context,
	expr ast.Expr,
	val mlir.ValueLike,
	goType types.Type,
	allowMutReborrow bool,
	location mlir.LocationLike,
) mlir.ValueLike {
	if val == nil || val.IsNull() || goType == nil {
		return val
	}
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(goType) {
		goType = resolveTypeInTypeMap(goType, tm)
	}
	if !b.isAffineType(goType) {
		return val
	}

	if allowMutReborrow && b.isMutBorrowType(goType) {
		op := goir.NewOwnReborrowOperation(b.ctx, val.Type(), val, val, goir.BorrowKindMut, nil, false, location)
		appendOperation(ctx, op)
		return resultOf(op)
	}

	place := b.resolveMoveSourcePlace(ctx, expr, location)
	op := goir.NewOwnMoveOperation(b.ctx, val.Type(), val, place, location)
	appendOperation(ctx, op)
	return resultOf(op)
}

// borrowOrigin describes what a `mem.Borrow(arg)` / `mem.BorrowMut(arg)` call
// is anchored to, along with any struct field path extracted from `&x.A.B` or
// `&m.Ptr().TX`.
type borrowOrigin struct {
	place        mlir.ValueLike // Go_Pointer root for go.own.borrow
	parentLoan   mlir.ValueLike // non-nil when reborrowing from an existing Ref/Mut (`&m.Ptr().Field`)
	fieldIndices []int64
}

// extractBorrowOrigin inspects the AST argument to `mem.Borrow` / `mem.BorrowMut`
// and its emitted pointer value to recover the root place (or parent borrow)
// and struct field path (`field_indices`, with -1 for dynamic slice/array indexing).
func (b *Builder) extractBorrowOrigin(
	ctx context.Context,
	argExpr ast.Expr,
	argVal mlir.ValueLike,
	location mlir.LocationLike,
) borrowOrigin {
	info := currentInfo(ctx)
	un := ast.Unparen(argExpr)

	// Peel `&base.Field1[i].Field2` from the AST to extract exact field indices
	// and check whether the base is a local variable or a `m.Ptr()` call on a
	// parent Ref/Mut borrow.
	if unary, ok := un.(*ast.UnaryExpr); ok && unary.Op == token.AND {
		var reversed []int64
		cur := ast.Unparen(unary.X)
		for {
			switch node := cur.(type) {
			case *ast.SelectorExpr:
				if info != nil {
					if sel := info.Selections[node]; sel != nil && sel.Kind() == types.FieldVal {
						idx := sel.Index()
						// Reverse-append so reversing at the end restores outer->inner order.
						for i := len(idx) - 1; i >= 0; i-- {
							reversed = append(reversed, int64(idx[i]))
						}
						cur = ast.Unparen(node.X)
						continue
					}
				}
			case *ast.IndexExpr:
				reversed = append(reversed, -1)
				cur = ast.Unparen(node.X)
				continue
			}
			break
		}

		// Reverse collected indices to outer -> inner order.
		var fields []int64
		if len(reversed) > 0 {
			fields = make([]int64, len(reversed))
			for i := range reversed {
				fields[i] = reversed[len(reversed)-1-i]
			}
		}

		// Case 1: `&m.Ptr().Field` where m is a Ref/Mut borrow -> reborrow from m!
		if callExpr, ok := cur.(*ast.CallExpr); ok {
			if selExpr, ok := ast.Unparen(callExpr.Fun).(*ast.SelectorExpr); ok && selExpr.Sel.Name == "Ptr" {
				recvT := b.typeOf(ctx, selExpr.X)
				if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(recvT) {
					recvT = resolveTypeInTypeMap(recvT, tm)
				}
				if b.isBorrowType(recvT) {
					// If selExpr.X is a local variable, reference its slot pointer
					// without re-evaluating side effects; otherwise use argVal.
					if slot := b.resolveMoveSourcePlace(ctx, selExpr.X, location); slot != nil {
						return borrowOrigin{
							parentLoan:   slot,
							fieldIndices: fields,
						}
					}
				}
			}
		}

		// Case 2: `&local.Field` where local is a stack/global variable -> borrow of local!
		if len(fields) > 0 {
			if root := b.resolveMoveSourcePlace(ctx, cur, location); root != nil {
				return borrowOrigin{
					place:        root,
					fieldIndices: fields,
				}
			}
		}
	}

	// Fallback: walk emitted GEP/bitcast IR chain backward from argVal.
	root, irFields := extractGEPFieldPathFromIR(argVal)
	if isGoPointerValue(root) {
		return borrowOrigin{
			place:        root,
			fieldIndices: irFields,
		}
	}
	return borrowOrigin{place: argVal}
}

// extractGEPFieldPathFromIR walks backward through go.gep and go.bitcast ops
// starting from val to find the base Go_Pointer and constant/dynamic indices.
func extractGEPFieldPathFromIR(val mlir.ValueLike) (mlir.ValueLike, []int64) {
	if val == nil || val.IsNull() {
		return val, nil
	}
	cur := val.AsValue()
	for {
		res, ok := cur.AsResult()
		if !ok {
			return cur, nil
		}
		op := res.OwningOperation()
		if op.IsNull() {
			return cur, nil
		}
		switch op.Name().String() {
		case "go.bitcast", "go.noescape":
			if op.NumOperands() > 0 {
				cur = op.Operand(0)
				continue
			}
		}
		return cur, nil
	}
}

// emitPostCallOwnershipOps emits the appropriate Phase 2 `go.own.*` marker ops
// around calls to `mem.*`, `arena.*`, and `//sigo:drop` functions/methods.
func (b *Builder) emitPostCallOwnershipOps(
	ctx context.Context,
	expr *ast.CallExpr,
	opArgs callOpArgs,
	symbol string,
	results []mlir.ValueLike,
	location mlir.LocationLike,
) []mlir.ValueLike {
	baseSym := baseSymbolName(symbol)

	switch baseSym {
	case "mem.Borrow", "mem.BorrowMut":
		if len(results) == 1 && len(expr.Args) == 1 && len(opArgs.args) == 1 {
			kind := goir.BorrowKindShared
			if baseSym == "mem.BorrowMut" {
				kind = goir.BorrowKindMut
			}
			origin := b.extractBorrowOrigin(ctx, expr.Args[0], opArgs.args[0], location)
			if origin.parentLoan != nil {
				op := goir.NewOwnReborrowOperation(
					b.ctx, results[0].Type(), results[0], origin.parentLoan, kind, origin.fieldIndices, false, location)
				appendOperation(ctx, op)
				results[0] = resultOf(op)
			} else if isGoPointerValue(origin.place) {
				op := goir.NewOwnBorrowOperation(
					b.ctx, results[0].Type(), results[0], origin.place, kind, origin.fieldIndices, location)
				appendOperation(ctx, op)
				results[0] = resultOf(op)
			}
		}
		return results

	case "mem.BorrowSlice", "mem.BorrowSliceMut":
		if len(results) == 1 && len(expr.Args) == 1 {
			kind := goir.BorrowKindShared
			if baseSym == "mem.BorrowSliceMut" {
				kind = goir.BorrowKindMut
			}
			if place := b.resolveMoveSourcePlace(ctx, expr.Args[0], location); isGoPointerValue(place) {
				op := goir.NewOwnBorrowOperation(
					b.ctx, results[0].Type(), results[0], place, kind, nil, location)
				appendOperation(ctx, op)
				results[0] = resultOf(op)
			}
		}
		return results

	case "mem.Box.Ref", "mem.Slice.Ref":
		if len(results) == 1 && len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
			op := goir.NewOwnBorrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindShared, nil, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.Box.Mut", "mem.Slice.Mut":
		if len(results) == 1 && len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
			op := goir.NewOwnBorrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindMut, nil, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.Mut.Ref", "mem.MutSlice.Ref":
		if len(results) == 1 && len(opArgs.args) >= 1 {
			op := goir.NewOwnReborrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindShared, nil, false, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.Mut.Reborrow", "mem.MutSlice.Reborrow":
		if len(results) == 1 && len(opArgs.args) >= 1 {
			op := goir.NewOwnReborrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindMut, nil, false, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.RefSlice.Sub", "mem.RefSlice.From", "mem.RefSlice.To", "mem.RefSlice.BorrowAt":
		if len(results) == 1 && len(opArgs.args) >= 1 {
			op := goir.NewOwnReborrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindShared, []int64{-1}, false, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.MutSlice.Sub", "mem.MutSlice.From", "mem.MutSlice.To", "mem.MutSlice.BorrowAt":
		if len(results) == 1 && len(opArgs.args) >= 1 {
			op := goir.NewOwnReborrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindMut, []int64{-1}, false, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "mem.MutSlice.SplitAt":
		if len(results) == 2 && len(opArgs.args) >= 1 {
			op0 := goir.NewOwnReborrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindMut, nil, true, location)
			appendOperation(ctx, op0)
			results[0] = resultOf(op0)

			op1 := goir.NewOwnReborrowOperation(
				b.ctx, results[1].Type(), results[1], opArgs.args[0], goir.BorrowKindMut, nil, true, location)
			appendOperation(ctx, op1)
			results[1] = resultOf(op1)
		}
		return results

	case "mem.Ref.Load", "mem.Ref.Ptr", "mem.RefSlice.At", "mem.Mut.Load", "mem.MutSlice.At":
		if len(opArgs.args) >= 1 {
			appendOperation(ctx, goir.NewOwnCheckAccessOperation(b.ctx, opArgs.args[0], goir.AccessKindRead, location))
		}
		return results

	case "mem.Mut.Set", "mem.MutSlice.Set", "mem.MutSlice.Clear", "mem.MutSlice.Fill", "mem.MutSlice.CopyFrom", "mem.Replace", "mem.CopySlice", "mem.ClearSlice":
		if len(opArgs.args) >= 1 {
			appendOperation(ctx, goir.NewOwnCheckAccessOperation(b.ctx, opArgs.args[0], goir.AccessKindWrite, location))
		}
		return results

	case "arena.NewValue", "arena.MakeSlice":
		if len(results) == 1 && len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
			op := goir.NewOwnBorrowOperation(
				b.ctx, results[0].Type(), results[0], opArgs.args[0], goir.BorrowKindRegion, nil, location)
			appendOperation(ctx, op)
			results[0] = resultOf(op)
		}
		return results

	case "arena.Arena.Reset":
		if len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
			appendOperation(ctx, goir.NewOwnRegionResetOperation(b.ctx, opArgs.args[0], location))
		}
		return results

	case "arena.Arena.Free":
		if len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
			appendOperation(ctx, goir.NewOwnRegionResetOperation(b.ctx, opArgs.args[0], location))
			appendOperation(ctx, goir.NewOwnDropOperation(b.ctx, opArgs.args[0], symbol, true, location))
		}
		return results
	}

	// Any method registered with //sigo:drop (including mem.Box/Slice/Map/Chan.Free).
	if b.config.Program != nil && b.config.Program.Symbols != nil {
		if b.config.Program.Symbols.LookupSymbolInfo(baseSym).IsDrop {
			if len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
				appendOperation(ctx, goir.NewOwnDropOperation(b.ctx, opArgs.args[0], symbol, true, location))
			}
		}
	}

	// General method receiver-elision borrow emission: any pointer-receiver
	// method returning a borrow handle (e.g., MutexGuard.Ref/Mut,
	// bytes.Buffer.Bytes, io.SliceWriter.Bytes, FrameBuf.TrimPrefix) anchors
	// the returned borrow handle to its pointer receiver!
	if opArgs.signature != nil && opArgs.signature.Recv() != nil &&
		len(opArgs.args) >= 1 && isGoPointerValue(opArgs.args[0]) {
		resTuple := opArgs.signature.Results()
		for i := 0; i < len(results) && resTuple != nil && i < resTuple.Len(); i++ {
			resT := resTuple.At(i).Type()
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(resT) {
				resT = resolveTypeInTypeMap(resT, tm)
			}
			if !b.isBorrowType(resT) {
				continue
			}
			kind := goir.BorrowKindShared
			if b.isMutBorrowType(resT) {
				kind = goir.BorrowKindMut
			}
			op := goir.NewOwnBorrowOperation(
				b.ctx, results[i].Type(), results[i], opArgs.args[0], kind, nil, location)
			appendOperation(ctx, op)
			results[i] = resultOf(op)
		}
	}

	return results
}

// isNonMovingMemValueMethod reports whether a value-receiver method on a built-in
// mem owner handle (Box/Slice/Map/Chan) is a non-consuming accessor (e.g. Len,
// Cap, IsNil, Get) rather than a consuming move.
func isNonMovingMemValueMethod(sym string) bool {
	base := baseSymbolName(sym)
	return strings.HasPrefix(base, "mem.Box.") ||
		strings.HasPrefix(base, "mem.Slice.") ||
		strings.HasPrefix(base, "mem.Map.") ||
		strings.HasPrefix(base, "mem.Chan.")
}

// resolveDropMethodSymbol returns the concrete GoIR symbol name of the
// //sigo:drop method for goType (instantiating generic methods such as
// mem.Box[T].Free when needed), or "" if goType has no registered drop method.
func (b *Builder) resolveDropMethodSymbol(ctx context.Context, goType types.Type) string {
	if goType == nil || b.config.Program == nil || b.config.Program.Symbols == nil {
		return ""
	}
	t := types.Unalias(goType)
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(t) {
		t = resolveTypeInTypeMap(t, tm)
	}
	named, ok := t.(*types.Named)
	if !ok || named.Obj() == nil {
		return ""
	}
	typeSym := qualifiedName(named.Obj().Name(), named.Obj().Pkg())
	dropSym := b.config.Program.Symbols.LookupSymbolInfo(typeSym).DropMethod
	if dropSym == "" {
		return ""
	}

	// Non-generic type: queue the drop method directly.
	if named.TypeArgs() == nil || named.TypeArgs().Len() == 0 {
		b.queueJob(ctx, dropSym)
		return b.resolveSymbol(dropSym)
	}

	// Generic type (e.g. mem.Box[Link], mem.Slice[byte]): instantiate the drop
	// method for named's concrete type arguments.
	origin := named.Origin()
	typeMap := make(TypeParamMap)
	outerTypeMap := currentTypeMap(ctx)
	for i := 0; i < origin.TypeParams().Len(); i++ {
		targ := named.TypeArgs().At(i)
		if containsTypeParam(targ) {
			if outerTypeMap == nil {
				return ""
			}
			targ = resolveTypeInTypeMap(targ, outerTypeMap)
			if containsTypeParam(targ) {
				return ""
			}
		}
		typeMap[origin.TypeParams().At(i).Index()] = targ
	}

	// Locate the instantiated method signature on named.
	dotIdx := strings.LastIndex(dropSym, ".")
	if dotIdx < 0 {
		return ""
	}
	methodName := dropSym[dotIdx+1:]
	var instSig *types.Signature
	for i := 0; i < named.NumMethods(); i++ {
		if named.Method(i).Name() == methodName {
			instSig = named.Method(i).Signature()
			break
		}
	}
	if instSig == nil {
		return ""
	}

	genericData := b.ensureGenericFunc(ctx, dropSym)
	if genericData == nil {
		return ""
	}
	instanceData := b.findFuncInstance(genericData, typeMap)
	if instanceData == nil {
		instanceData = b.createFuncInstance(ctx, instSig, genericData, typeMap)
	}
	return instanceData.linkname
}

// attachLocalAllocaOwnershipAttrs tags local allocas inside checked functions
// with `go.affine` and (for non-argument locals with //sigo:drop) `go.drop_fn`
// so BorrowCheckPass and AutoDropPass can verify moves and insert deterministic
// LIFO drops.
func (b *Builder) attachLocalAllocaOwnershipAttrs(ctx context.Context, allocaOp mlir.Operation, goType types.Type, isArg bool) {
	data := currentFuncData(ctx)
	if data == nil || data.isTrusted {
		return
	}
	checked := data.isSafe || b.config.SafetyMode == "check" || b.config.SafetyMode == "strict"
	if !checked {
		return
	}
	if b.isAffineType(goType) {
		allocaOp.SetAttributeByName("go.affine", mlir.NewUnitAttr(b.ctx))
	}
	if !isArg {
		if dropSym := b.resolveDropMethodSymbol(ctx, goType); dropSym != "" {
			allocaOp.SetAttributeByName("go.drop_fn", mlir.NewFlatSymbolRefAttr(b.ctx, dropSym))
		}
	}
}
