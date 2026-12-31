package ssa

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"regexp"
	"strconv"
	"testing"
)

// TestDirectiveTableMatchesParser checks that Directives names exactly the
// verbs Program acts on: the cases of the switch over the pragma verb
// (parts[0]) plus the verbs that have a regex of their own.
func TestDirectiveTableMatchesParser(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "program.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}

	parsed := map[string]bool{}
	ast.Inspect(f, func(n ast.Node) bool {
		sw, ok := n.(*ast.SwitchStmt)
		if !ok {
			return true
		}
		idx, ok := sw.Tag.(*ast.IndexExpr)
		if !ok {
			return true
		}
		if id, ok := idx.X.(*ast.Ident); !ok || id.Name != "parts" {
			return true
		}
		for _, stmt := range sw.Body.List {
			for _, expr := range stmt.(*ast.CaseClause).List {
				if lit, ok := expr.(*ast.BasicLit); ok && lit.Kind == token.STRING {
					if s, err := strconv.Unquote(lit.Value); err == nil {
						parsed[s] = true
					}
				}
			}
		}
		return true
	})
	if len(parsed) == 0 {
		t.Fatal("found no pragma switch over parts[0] in program.go")
	}

	// Directives matched by a regex of their own instead of the switch.
	verb := regexp.MustCompile(`(?:go|sigo):(?:\[[^\]]*\]\*)?([a-z]+)`)
	for _, re := range []*regexp.Regexp{embedRegex, defineRegex, clibRegex, cflagRegex, assetRegex, lifetimeRegex} {
		m := verb.FindStringSubmatch(re.String())
		if m == nil {
			t.Fatalf("cannot find the directive verb in %q", re.String())
		}
		parsed[m[1]] = true
	}

	table := map[string]bool{}
	for _, d := range Directives {
		if table[d.Name] {
			t.Errorf("directive %q is listed twice", d.Name)
		}
		table[d.Name] = true
		if len(d.Prefixes) == 0 || len(d.AppliesTo) == 0 || d.Doc == "" {
			t.Errorf("directive %q lacks prefixes, appliesTo or doc", d.Name)
		}
		if d.MaxArgs != -1 && d.MaxArgs < d.MinArgs {
			t.Errorf("directive %q: maxArgs %d < minArgs %d", d.Name, d.MaxArgs, d.MinArgs)
		}
	}

	for name := range parsed {
		if !table[name] {
			t.Errorf("program.go handles //sigo:%s but Directives doesn't list it", name)
		}
	}
	for name := range table {
		if !parsed[name] {
			t.Errorf("Directives lists %q but program.go doesn't handle it", name)
		}
	}
}
