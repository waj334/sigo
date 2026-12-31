package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitTypeConversion(ctx context.Context, X mlir.ValueLike, src types.Type, dest types.Type, location mlir.LocationLike) mlir.Value {
	// Resolve TypeParams to their concrete types in generic function instances.
	if tp, ok := baseType(src).(*types.TypeParam); ok {
		if typeMap := currentTypeMap(ctx); typeMap != nil {
			src = resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap)
		}
	}
	if tp, ok := baseType(dest).(*types.TypeParam); ok {
		if typeMap := currentTypeMap(ctx); typeMap != nil {
			dest = resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap)
		}
	}

	if isNil(src) {
		// Untyped nil converts to the zero value of the destination type.
		return b.emitZeroValue(ctx, dest, location)
	}

	if typeHasFlags(src, types.IsUntyped) && typeHasFlags(dest, types.IsUntyped) {
		// TODO: Determine the best action to take here.
		return X.AsValue()
	}

	srcType := b.GetStoredType(ctx, baseType(src))
	destType := b.GetStoredType(ctx, baseType(dest))
	result := X.AsValue()

	if !types.Identical(src, dest) {
		if types.Identical(baseType(src), baseType(dest)) {
			// The underlying types are exactly the same, so just perform a bitcast to the destination type.
			destType = b.GetStoredType(ctx, dest)
			return b.bitcastTo(ctx, result, destType, location)
		}

		if sameRepresentation(baseType(src), baseType(dest)) {
			// Types that differ only in struct tags or channel direction
			// share a representation.
			return b.bitcastTo(ctx, result, b.GetStoredType(ctx, dest), location)
		}

		// Handle interface conversions.
		if types.IsInterface(dest) {
			if types.IsInterface(src) {
				return b.emitChangeType(ctx, dest, X, location)
			}

			// Convert this value to the requested interface type.
			return b.emitInterfaceValue(ctx, dest, src, X, location)
		}

		switch {
		case typeHasFlags(src, types.IsInteger):
			switch {
			case typeHasFlags(dest, types.IsInteger):
				srcWidth := b.widthOf(srcType)
				destWidth := b.widthOf(destType)
				if srcWidth > destWidth {
					op := goir.NewIntTruncateOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				} else if srcWidth == destWidth {
					result = b.bitcastTo(ctx, result, destType, location)
				} else if isUnsigned(srcType) {
					op := goir.NewZeroExtendOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				} else {
					op := goir.NewSignedExtendOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				}
			case typeHasFlags(dest, types.IsFloat):
				if isSigned(srcType) {
					op := goir.NewSignedIntToFloatOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				} else {
					op := goir.NewUnsignedIntToFloatOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				}
			case typeHasFlags(dest, types.IsComplex):
				// TODO: Need operation for this.
				panic("unimplemented")
			case typeHasFlags(dest, types.IsString): // Rune conversion
				xVal := b.bitcastTo(ctx, X, srcType, location)
				op := goir.NewIntToStringOperation(b.ctx, xVal, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			case isUnsafePointer(dest):
				op := goir.NewIntToPtrOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			default:
				panic("unhandled")
			}
		case typeHasFlags(src, types.IsComplex):
			srcComplexType, _ := mlir.AsComplexType(srcType)
			destComplexType, _ := mlir.AsComplexType(destType)
			srcWidth := b.widthOf(srcComplexType.ElementType())
			destWidth := b.widthOf(destComplexType.ElementType())
			if destWidth < srcWidth {
				op := goir.NewComplexTruncateOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			} else {
				op := goir.NewComplexExtendOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			}
		case typeHasFlags(src, types.IsFloat):
			switch {
			case typeHasFlags(dest, types.IsInteger):
				if isSigned(destType) {
					op := goir.NewFloatToSignedIntOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				} else {
					op := goir.NewFloatToUnsignedIntOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				}
			case typeHasFlags(dest, types.IsFloat):
				srcWidth := b.widthOf(srcType)
				destWidth := b.widthOf(destType)
				if srcWidth < destWidth {
					op := goir.NewFloatExtendOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				} else {
					op := goir.NewFloatTruncateOperation(b.ctx, X, destType, location)
					appendOperation(ctx, op)
					result = resultOf(op).AsValue()
				}
			case typeHasFlags(dest, types.IsComplex):
				// TODO: Need operation for this.
				panic("unimplemented")
			default:
				panic("unhandled")
			}
		case typeHasFlags(src, types.IsString):
			switch {
			case typeIs[*types.Slice](dest):
				op := goir.NewStringToSliceOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			case typeHasFlags(dest, types.IsString):
				// NOTE: The input is probably untyped. Just perform a bitcast.
				op := goir.NewBitcastOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			default:
				panic("unhandled")
			}
		case typeIs[*types.Pointer](src):
			switch {
			case isUnsafePointer(dest), typeIs[*types.Pointer](src):
				result = b.bitcastTo(ctx, X, destType, location)
			default:
				panic("unhandled")
			}
		case typeIs[*types.Slice](src):
			switch {
			case typeHasFlags(dest, types.IsString):
				op := goir.NewSliceToStringOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			case typeIs[*types.Pointer](dest), typeIs[*types.Array](dest):
				xVal := b.bitcastTo(ctx, X, srcType, location)
				arrT := dest
				if ptrT, ok := baseType(dest).(*types.Pointer); ok {
					arrT = ptrT.Elem()
				}
				b.emitSliceToArrayCheck(ctx, xVal, baseType(arrT).(*types.Array).Len(), location)
				op := goir.NewSliceToArrayOperation(b.ctx, xVal, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			default:
				panic("unhandled")
			}
		case isUnsafePointer(src):
			switch {
			case typeHasFlags(dest, types.IsInteger):
				op := goir.NewPtrToIntOperation(b.ctx, X, destType, location)
				appendOperation(ctx, op)
				result = resultOf(op).AsValue()
			case typeIs[*types.Pointer](dest):
				result = b.bitcastTo(ctx, X, destType, location)
			case isCFuncPtrType(dest):
				return b.bitcastTo(ctx, X, b.ptr, location)
			default:
				panic("unhandled")
			}
		case isCFuncPtrType(src) && isUnsafePointer(dest):
			if _, isPtr := goir.AsPointerType(X.Type()); isPtr {
				return b.bitcastTo(ctx, X, b.ptr, location)
			}
			// Extract raw C function pointer stored in closure field 1 (captures).
			ext := goir.NewExtractOperation(b.ctx, 1, b.ptr, X, location)
			appendOperation(ctx, ext)
			return resultOf(ext).AsValue()
		default:
			panic("unhandled")
		}
	}

	// Perform a final bitcast if the destination type is named.
	if typeIs[*types.Named](dest) && !types.Identical(src, dest) {
		T := b.GetStoredType(ctx, dest)
		result = b.bitcastTo(ctx, result, T, location)
	}

	return result
}

// sameRepresentation reports whether values of types a and b have the same
// runtime representation because the types are identical except for struct
// tags or channel direction, which conversions may change.
func sameRepresentation(a, b types.Type) bool {
	if types.IdenticalIgnoreTags(a, b) {
		return true
	}
	ca, okA := a.(*types.Chan)
	cb, okB := b.(*types.Chan)
	return okA && okB && types.IdenticalIgnoreTags(ca.Elem(), cb.Elem())
}
