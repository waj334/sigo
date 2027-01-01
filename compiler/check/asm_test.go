package check

import (
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"
	"testing"
)

type asmPackageImporter struct {
	pkgs map[string]*types.Package
}

func (i *asmPackageImporter) Import(path string) (*types.Package, error) {
	if pkg, ok := i.pkgs[path]; ok {
		return pkg, nil
	}
	return nil, types.Error{Msg: "unknown package " + path}
}

func loadRealAsmPackages(t *testing.T, fset *token.FileSet) *asmPackageImporter {
	t.Helper()

	sizes := &types.StdSizes{WordSize: 4, MaxAlign: 4}
	imp := &asmPackageImporter{pkgs: map[string]*types.Package{}}

	asmAST, err := parser.ParseFile(fset, filepath.Join("..", "..", "src", "asm", "asm.go"), nil, 0)
	if err != nil {
		t.Fatalf("parse src/asm/asm.go: %v", err)
	}
	asmCfg := types.Config{Importer: imp, Sizes: sizes}
	asmPkg, err := asmCfg.Check("asm", fset, []*ast.File{asmAST}, nil)
	if err != nil {
		t.Fatalf("typecheck asm: %v", err)
	}
	imp.pkgs["asm"] = asmPkg

	regGeneralAST, err := parser.ParseFile(fset, filepath.Join("..", "..", "src", "asm", "register", "general.go"), nil, 0)
	if err != nil {
		t.Fatalf("parse src/asm/register/general.go: %v", err)
	}
	regArmAST, err := parser.ParseFile(fset, filepath.Join("..", "..", "src", "asm", "register", "arm.go"), nil, 0)
	if err != nil {
		t.Fatalf("parse src/asm/register/arm.go: %v", err)
	}
	regPkg, err := asmCfg.Check("asm/register", fset, []*ast.File{regGeneralAST, regArmAST}, nil)
	if err != nil {
		t.Fatalf("typecheck asm/register: %v", err)
	}
	imp.pkgs["asm/register"] = regPkg

	return imp
}

func runCheckASTOnSource(t *testing.T, src string) error {
	t.Helper()

	fset := token.NewFileSet()
	imp := loadRealAsmPackages(t, fset)
	sizes := &types.StdSizes{WordSize: 4, MaxAlign: 4}

	file, err := parser.ParseFile(fset, "test.go", src, 0)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}

	info := &types.Info{
		Types:      map[ast.Expr]types.TypeAndValue{},
		Instances:  map[*ast.Ident]types.Instance{},
		Defs:       map[*ast.Ident]types.Object{},
		Uses:       map[*ast.Ident]types.Object{},
		Implicits:  map[ast.Node]types.Object{},
		Selections: map[*ast.SelectorExpr]*types.Selection{},
		Scopes:     map[ast.Node]*types.Scope{},
	}

	cfg := types.Config{
		Importer: imp,
		Sizes:    sizes,
	}
	pkg, err := cfg.Check("main", fset, []*ast.File{file}, info)
	if err != nil {
		t.Fatalf("unexpected go/types error: %v", err)
	}

	return CheckAST(fset, pkg, file, info, sizes)
}

func TestCheckInlineAsmValid(t *testing.T) {
	const src = `package main

import (
	"asm"
	"asm/register"
)

const (
	nopTemplate = "nop"
	accAlias    = "acc"
)

type holder struct {
	val uint32
	ptr *uint32
}

func validInlineAsm(dst *uint32, x, y uint32, f1, f2 float32) uint32 {
	// Zero-constraint and constant-string templates.
	asm.Inline("wfi")
	asm.Inline(nopTemplate)

	// Out, InOut, In with register classes, Reserve, and Clobber (including D/Q/status/AAPCS registers).
	var sum, diff uint32
	asm.Inline("adds {{sum}}, {{x}}, {{y}}\nsubs {{diff}}, {{x}}, {{y}}",
		asm.Out(register.L, &sum, asm.Reserve),
		asm.Out(register.L, &diff),
		asm.In(register.L, x),
		asm.In(register.L, y),
		asm.Clobber(register.CC),
		asm.Clobber(register.Memory),
		asm.Clobber(register.A1),
		asm.Clobber(register.D0),
		asm.Clobber(register.Q0),
		asm.Clobber(register.FPSCR),
		register.R1,
		register.LR,
	)

	// Even/odd Thumb GPR classes (Te / To).
	var evenOut, oddOut uint32
	asm.Inline("mov {{evenOut}}, {{x}}\nmov {{oddOut}}, {{y}}",
		asm.Out(register.Te, &evenOut, asm.Reserve),
		asm.Out(register.To, &oddOut),
		asm.In(register.Te, x),
		asm.In(register.To, y),
	)

	// InOut with explicit Alias (string literal and named constant) + custom RegisterClass.
	acc := sum
	asm.Inline("add {{acc}}, {{acc}}, {{rhs}}",
		asm.InOut(register.R, asm.Alias(accAlias), &acc),
		asm.In(asm.RegisterClass("r"), asm.Alias("rhs"), diff),
	)

	// Pointer-typed parameters and struct fields passed directly to Out and InOut.
	asm.Inline("rev {{dst}}, {{x}}",
		asm.Out(register.L, dst),
		asm.In(register.L, x),
	)
	asm.Inline("subs {{dst}}, #1",
		asm.InOut(register.L, dst),
		asm.Clobber(asm.Register("cc")),
	)

	var h holder
	h.ptr = dst
	asm.Inline("mov {{ptr}}, {{val}}",
		asm.Out(register.R, h.ptr),
		asm.In(register.R, h.val),
	)

	// Floating-point register constraints and positional $0/$1 references.
	facc := f1
	asm.Inline("vfma.f32 {{facc}}, {{f1}}, {{f2}}",
		asm.InOut(register.T, &facc),
		asm.In(register.T, f1),
		asm.In(register.T, f2),
	)
	asm.Inline("mov $0, $1",
		asm.Out(register.R, &sum),
		asm.In(register.R, x),
	)

	return acc + sum + uint32(facc)
}
`
	if err := runCheckASTOnSource(t, src); err != nil {
		t.Fatalf("expected valid inline asm to pass CheckAST, got: %v", err)
	}
}

func TestCheckInlineAsmErrors(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		wantErr string
	}{
		{
			name:    "empty_asm_string",
			body:    `asm.Inline("")`,
			wantErr: "assembly string cannot be empty",
		},
		{
			name:    "whitespace_only_asm_string",
			body:    `asm.Inline("  \n\t ")`,
			wantErr: "assembly string cannot be empty",
		},
		{
			name: "non_constant_asm_string",
			body: `
				s := "nop"
				asm.Inline(s)
			`,
			wantErr: "assembly string must be a string constant",
		},
		{
			name: "constraint_outside_inline_in",
			body: `
				x := 1
				_ = asm.In(x)
			`,
			wantErr: "asm.In can only be used as an argument to asm.Inline",
		},
		{
			name: "constraint_outside_inline_out",
			body: `
				var x int
				_ = asm.Out(&x)
			`,
			wantErr: "asm.Out can only be used as an argument to asm.Inline",
		},
		{
			name: "constraint_outside_inline_inout",
			body: `
				var x int
				_ = asm.InOut(&x)
			`,
			wantErr: "asm.InOut can only be used as an argument to asm.Inline",
		},
		{
			name:    "constraint_outside_inline_clobber",
			body:    `_ = asm.Clobber(register.R0)`,
			wantErr: "asm.Clobber can only be used as an argument to asm.Inline",
		},
		{
			name: "undefined_alias",
			body: `
				x := 1
				asm.Inline("mov {{missing}}, {{x}}", asm.In(x))
			`,
			wantErr: `undefined alias "missing" used in assembly string`,
		},
		{
			name: "positional_index_out_of_range",
			body: `
				var out int
				asm.Inline("mov $0, $1", asm.Out(&out))
			`,
			wantErr: `constraint "$1" index out of range`,
		},
		{
			name: "direct_register_in_constraint",
			body: `
				x := 1
				asm.Inline("mov r0, {{x}}", asm.In(register.R0, x))
			`,
			wantErr: "a direct register cannot be specified for a constraint",
		},
		{
			name: "non_constant_direct_clobber_arg",
			body: `
				var reg asm.Register = "r0"
				asm.Inline("nop", reg)
			`,
			wantErr: "invalid constraint argument",
		},
		{
			name: "early_clobber_on_input",
			body: `
				x := 1
				asm.Inline("mov r0, {{x}}", asm.In(register.R, x, asm.Reserve))
			`,
			wantErr: "early clobber can only be specified for an output constraint",
		},
		{
			name: "duplicate_alias_on_constraint",
			body: `
				x := 1
				asm.Inline("mov r0, {{a}}", asm.In(asm.Alias("a"), asm.Alias("b"), x))
			`,
			wantErr: "constraint already has an alias",
		},
		{
			name: "non_constant_register_class",
			body: `
				cls := "r"
				x := 1
				asm.Inline("mov r0, {{x}}", asm.In(asm.RegisterClass(cls), x))
			`,
			wantErr: "invalid parameter to constraint",
		},
		{
			name: "non_constant_clobber_register",
			body: `
				var reg asm.Register = "r0"
				asm.Inline("nop", asm.Clobber(reg))
			`,
			wantErr: "clobber register must be a constant",
		},
		{
			name: "multiple_variables_in_input_constraint",
			body: `
				x, y := 1, 2
				asm.Inline("nop", asm.In(x, y))
			`,
			wantErr: "only one variable can be specified for any constraint",
		},
		{
			name: "multiple_variables_in_output_constraint",
			body: `
				var x, y int
				asm.Inline("nop", asm.Out(&x, &y))
			`,
			wantErr: "only one variable can be specified for any constraint",
		},
		{
			name: "non_pointer_out_variable",
			body: `
				var out int
				asm.Inline("mov {{out}}, #1", asm.Out(out))
			`,
			wantErr: "output constraint variable must be a pointer",
		},
		{
			name: "non_pointer_inout_variable",
			body: `
				acc := 1
				asm.Inline("adds {{acc}}, #1", asm.InOut(acc))
			`,
			wantErr: "output constraint variable must be a pointer",
		},
		{
			name:    "missing_operand_in_out",
			body:    `asm.Inline("nop", asm.Out(register.R))`,
			wantErr: "constraint requires an operand variable",
		},
		{
			name:    "missing_operand_in_in",
			body:    `asm.Inline("nop", asm.In(register.R))`,
			wantErr: "constraint requires an operand variable",
		},
		{
			name:    "missing_operand_in_inout",
			body:    `asm.Inline("nop", asm.InOut(register.R))`,
			wantErr: "constraint requires an operand variable",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src := "package main\nimport (\n\t\"asm\"\n\t\"asm/register\"\n)\nvar _ = register.R\nfunc f() {\n" + tc.body + "\n}\n"
			err := runCheckASTOnSource(t, src)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}
