package cimport_test

import (
	goast "go/ast"
	"go/importer"
	goparser "go/parser"
	gotoken "go/token"
	gotypes "go/types"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/go/types"
)

func verifyStandardGoParsesAndTypeChecks(t *testing.T, filename string, src []byte) *gotypes.Package {
	t.Helper()
	fset := gotoken.NewFileSet()
	f, err := goparser.ParseFile(fset, filename, src, goparser.ParseComments)
	if err != nil {
		t.Fatalf("standard go/parser failed on %s: %v\n---\n%s", filename, err, string(src))
	}
	conf := gotypes.Config{
		Importer: importer.Default(),
	}
	pkg, err := conf.Check(f.Name.Name, fset, []*goast.File{f}, nil)
	if err != nil {
		t.Fatalf("standard go/types failed on %s: %v\n---\n%s", filename, err, string(src))
	}
	return pkg
}

func TestEmitGoStubSynthetic(t *testing.T) {
	ip := &cimport.ImportedPackage{
		PkgPath:     "C/./demo.h",
		PkgName:     "type", // Go keyword -> should sanitize to c_type
		PointerSize: 4,
		Types: []cimport.CTypeDecl{
			{
				Name:       "packet",
				TagKind:    types.CTagStruct,
				ByteSize:   16,
				ByteAlign:  4,
				HeaderFile: "/inc/demo.h",
				HeaderLine: 12,
				Fields: []cimport.CFieldDecl{
					{Name: "len", Type: cimport.CTypeRef{Kind: cimport.KindUint16}, ByteOffset: 0, HeaderFile: "/inc/demo.h", HeaderLine: 13},
					{Name: "type", Type: cimport.CTypeRef{Kind: cimport.KindUint8}, ByteOffset: 2, HeaderFile: "/inc/demo.h", HeaderLine: 14},
					{Name: "flags", Type: cimport.CTypeRef{Kind: cimport.KindUint8}, ByteOffset: 3, BitOffset: 0, BitWidth: 4, Volatile: true, HeaderFile: "/inc/demo.h", HeaderLine: 15},
					{Name: "next", Type: cimport.CTypeRef{Kind: cimport.KindPointer, Elem: &cimport.CTypeRef{Kind: cimport.KindNamed, Name: "packet", TagKind: types.CTagStruct}}, ByteOffset: 4},
				},
			},
			{
				Name:       "packet_t",
				IsTypedef:  true,
				ByteSize:   16,
				ByteAlign:  4,
				Underlying: &cimport.CTypeRef{Kind: cimport.KindNamed, Name: "packet", TagKind: types.CTagStruct},
				HeaderFile: "/inc/demo.h",
				HeaderLine: 20,
			},
			{
				Name:      "cb_fn",
				IsTypedef: true,
				Underlying: &cimport.CTypeRef{
					Kind: cimport.KindFunc,
					Params: []cimport.CParamDecl{
						{Name: "packet", Type: cimport.CTypeRef{Kind: cimport.KindPointer, Elem: &cimport.CTypeRef{Kind: cimport.KindNamed, Name: "packet", TagKind: types.CTagStruct}}},
						{Name: "type", Type: cimport.CTypeRef{Kind: cimport.KindUint8}},
					},
					Result: &cimport.CTypeRef{Kind: cimport.KindInt32},
				},
			},
		},
		Funcs: []cimport.CFuncDecl{
			{
				Name:       "send_packet",
				HeaderFile: "/inc/demo.h",
				HeaderLine: 30,
				Params: []cimport.CParamDecl{
					{Name: "panic", Type: cimport.CTypeRef{Kind: cimport.KindPointer, Elem: &cimport.CTypeRef{Kind: cimport.KindNamed, Name: "packet_t"}}},
					{Name: "uint8", Type: cimport.CTypeRef{Kind: cimport.KindUint8}},
					{Name: "cb", Type: cimport.CTypeRef{Kind: cimport.KindNamed, Name: "cb_fn"}},
				},
				Result:   &cimport.CTypeRef{Kind: cimport.KindInt32},
				Variadic: true,
			},
			{
				Name:       "select", // Go keyword symbol -> should emit //sigo:ckeyword
				HeaderFile: "/inc/demo.h",
				HeaderLine: 40,
				Params: []cimport.CParamDecl{
					{Name: "nfds", Type: cimport.CTypeRef{Kind: cimport.KindInt32}},
				},
				Result: &cimport.CTypeRef{Kind: cimport.KindInt32},
			},
		},
		Vars: []cimport.CVarDecl{
			{Name: "global_pkt", Type: cimport.CTypeRef{Kind: cimport.KindPointer, Elem: &cimport.CTypeRef{Kind: cimport.KindNamed, Name: "packet_t"}}, Volatile: true},
		},
		Consts: []cimport.CConstDecl{
			{Name: "PKT_OK", Kind: cimport.ConstInt, IntVal: 0, HeaderFile: "/inc/demo.h", HeaderLine: 5},
			{Name: "PKT_ERR", Kind: cimport.ConstInt, IntVal: -1},
			{Name: "PKT_MAX", Kind: cimport.ConstUint, UintVal: 18446744073709551615},
			{Name: "PKT_PI", Kind: cimport.ConstFloat, FloatVal: 3.14159},
			{Name: "PKT_TAG", Kind: cimport.ConstString, StrVal: "hello\nworld"},
			{Name: "true", Kind: cimport.ConstInt, IntVal: 1}, // predeclared -> skipped
		},
	}

	src, err := cimport.EmitGoStub(ip)
	if err != nil {
		t.Fatalf("EmitGoStub failed: %v", err)
	}
	text := string(src)
	if !strings.Contains(text, "package c_type\n") {
		t.Fatalf("expected sanitized package name c_type, got:\n%s", text)
	}
	if !strings.Contains(text, "//sigo:cheader /inc/demo.h:12") {
		t.Fatalf("missing //sigo:cheader on struct packet:\n%s", text)
	}
	if !strings.Contains(text, "//sigo:ckeyword field packet.type uint8 | /inc/demo.h:14") {
		t.Fatalf("missing //sigo:ckeyword for keyword field packet.type:\n%s", text)
	}
	if !strings.Contains(text, "//sigo:ckeyword symbol select func ") {
		t.Fatalf("missing //sigo:ckeyword for keyword func select:\n%s", text)
	}

	pkg := verifyStandardGoParsesAndTypeChecks(t, "cstub_generated.go", src)
	if pkg.Scope().Lookup("packet") == nil || pkg.Scope().Lookup("packet_t") == nil || pkg.Scope().Lookup("send_packet") == nil {
		t.Fatalf("expected packet, packet_t, and send_packet in emitted stub package")
	}
}

func TestEmitGoStubRealHeaders(t *testing.T) {
	clangBin, sysrootInc := findTestClangAndSysroot(t)
	if sysrootInc == "" {
		t.Skip("armv7em-fp sysroot include dir not found")
	}
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}

	imp := cimport.NewImporter(cimport.Config{
		ClangPath:    clangBin,
		TargetFlags:  []string{"--target=thumbv7em-unknown-none-eabi", "-mthumb", "-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard"},
		IncludePaths: []string{sysrootInc},
		PointerSize:  4,
	})

	cases := []struct {
		name       string
		importPath string
		dir        string
		wantSyms   []string
	}{
		{
			name:       "lwip_headers",
			importPath: "C/./lwip_headers.h",
			dir:        filepath.Join(repoRoot, "src", "net", "backend", "lwip"),
			wantSyms:   []string{"netif", "pbuf", "tcp_pcb", "ip_addr_t", "pbuf_alloc", "netif_add", "PBUF_TRANSPORT", "NETIF_FLAG_UP", "sizeof_struct_netif"},
		},
		{
			name:       "stdio",
			importPath: "C/stdio",
			dir:        filepath.Join(repoRoot, "src", "fmt"),
			wantSyms:   []string{"snprintf"},
		},
		{
			name:       "sigo_tls",
			importPath: "C/sigo_tls",
			dir:        filepath.Join(repoRoot, "src", "crypto", "tls"),
			wantSyms:   []string{"sigo_tls_init", "SIGO_TLS_OK"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := os.Stat(tc.dir); err != nil {
				t.Skipf("dir %s not found: %v", tc.dir, err)
			}
			_, ip, err := imp.ImportHeader(tc.importPath, tc.dir, nil)
			if err != nil {
				t.Fatalf("ImportHeader(%q) failed: %v", tc.importPath, err)
			}
			src, err := cimport.EmitGoStub(ip)
			if err != nil {
				t.Fatalf("EmitGoStub(%q) failed: %v", tc.importPath, err)
			}
			pkg := verifyStandardGoParsesAndTypeChecks(t, tc.name+"_cstub.go", src)
			for _, sym := range tc.wantSyms {
				if pkg.Scope().Lookup(sym) == nil {
					t.Errorf("expected symbol %q in generated stub for %s", sym, tc.importPath)
				}
			}
		})
	}
}
