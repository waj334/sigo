package check

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"regexp"
	"strings"
)

var interruptPragmaRegex = regexp.MustCompile(`^//[\t\f\v ]*(?:go|sigo):[\t\f\v ]*([a-zA-Z0-9 ./_]+)$`)

// CheckInterrupts enforces that inside //sigo:interrupt (or //go:interrupt)
// handlers, channel sends and receives only appear inside a select statement
// with a mandatory default case. Bare sends, bare receives, range-over-channel
// loops, and select statements without a default case are rejected at compile
// time because an interrupt handler cannot block or park.
func CheckInterrupts(fset *token.FileSet, file *ast.File, info *types.Info) []error {
	isInterrupt := collectInterruptFuncs(file)
	if len(isInterrupt) == 0 {
		return nil
	}

	var errs []error
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil || !isInterrupt[fn] {
			continue
		}
		errs = append(errs, checkInterruptFuncBody(fset, fn.Body, info)...)
	}
	return errs
}

func collectInterruptFuncs(file *ast.File) map[*ast.FuncDecl]bool {
	result := map[*ast.FuncDecl]bool{}

	// Map top-level (non-method) function names to their declarations for
	// old-style `//sigo:interrupt <FuncName> <VectorSymbol>` directives.
	topFuncs := map[string]*ast.FuncDecl{}
	funcDecls := make([]*ast.FuncDecl, 0)
	for _, decl := range file.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok {
			funcDecls = append(funcDecls, fn)
			if fn.Recv == nil && fn.Name != nil {
				topFuncs[fn.Name.Name] = fn
			}
		}
	}

	// Check doc comments directly attached to each FuncDecl.
	for _, fn := range funcDecls {
		if fn.Doc == nil {
			continue
		}
		for _, c := range fn.Doc.List {
			if parts := parseInterruptDirective(c.Text); len(parts) == 2 {
				result[fn] = true
			}
		}
	}

	// Also scan all file comments for old-style 3-field directives
	// (`//sigo:interrupt <FuncName> <VectorSymbol>`) and new-style 2-field
	// directives separated from the function by a blank line.
	for _, cg := range file.Comments {
		for _, c := range cg.List {
			parts := parseInterruptDirective(c.Text)
			switch len(parts) {
			case 3:
				if fn, ok := topFuncs[parts[1]]; ok {
					result[fn] = true
				}
			case 2:
				// Find the first declaration starting after this comment.
				for _, decl := range file.Decls {
					if decl.Pos() > c.End() {
						if fn, ok := decl.(*ast.FuncDecl); ok {
							result[fn] = true
						}
						break
					}
				}
			}
		}
	}

	return result
}

func parseInterruptDirective(text string) []string {
	matches := interruptPragmaRegex.FindStringSubmatch(text)
	if len(matches) == 0 {
		return nil
	}
	parts := strings.Fields(matches[1])
	if len(parts) < 2 || parts[0] != "interrupt" {
		return nil
	}
	return parts
}

func checkInterruptFuncBody(fset *token.FileSet, body *ast.BlockStmt, info *types.Info) []error {
	var errs []error

	// Track channel send/receive AST nodes that are the direct comm operation
	// of a select clause (so valid selects with default are allowed, and
	// selects without default report a single error on the select itself
	// rather than duplicate errors on every clause).
	allowedSend := map[*ast.SendStmt]bool{}
	allowedRecv := map[*ast.UnaryExpr]bool{}

	ast.Inspect(body, func(node ast.Node) bool {
		if node == nil {
			return false
		}
		// Do not descend into nested function literals; they are separate
		// functions (e.g., callbacks), not the ISR body itself.
		if _, ok := node.(*ast.FuncLit); ok {
			return false
		}

		switch n := node.(type) {
		case *ast.SelectStmt:
			hasDefault := false
			for _, s := range n.Body.List {
				clause, ok := s.(*ast.CommClause)
				if !ok {
					continue
				}
				if clause.Comm == nil {
					hasDefault = true
					continue
				}
				switch comm := clause.Comm.(type) {
				case *ast.SendStmt:
					allowedSend[comm] = true
				case *ast.ExprStmt:
					if u, ok := ast.Unparen(comm.X).(*ast.UnaryExpr); ok && u.Op == token.ARROW {
						allowedRecv[u] = true
					}
				case *ast.AssignStmt:
					if len(comm.Rhs) == 1 {
						if u, ok := ast.Unparen(comm.Rhs[0]).(*ast.UnaryExpr); ok && u.Op == token.ARROW {
							allowedRecv[u] = true
						}
					}
				}
			}
			if !hasDefault {
				errs = append(errs, typesError(
					fset,
					n.Pos(),
					"select statement in interrupt handler must have a default case",
				))
			}

		case *ast.SendStmt:
			if !allowedSend[n] {
				errs = append(errs, typesError(
					fset,
					n.Pos(),
					"channel send in interrupt handler must be inside a select statement with a default case",
				))
			}

		case *ast.UnaryExpr:
			if n.Op == token.ARROW && !allowedRecv[n] {
				errs = append(errs, typesError(
					fset,
					n.Pos(),
					"channel receive in interrupt handler must be inside a select statement with a default case",
				))
			}

		case *ast.RangeStmt:
			if info != nil && n.X != nil {
				if t := info.TypeOf(n.X); t != nil {
					if _, isChan := t.Underlying().(*types.Chan); isChan {
						errs = append(errs, typesError(
							fset,
							n.Pos(),
							"cannot range over channel in interrupt handler; use a select statement with a default case",
						))
					}
				}
			}
		}

		return true
	})

	return errs
}
