package lsp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strings"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/format"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// Server implements a JSON-RPC 2.0 Language Server Protocol server backed by
// SiGo's internal/go frontend, Clang C header importer, compiler/check, and
// internal/go/format.
type Server struct {
	ws       *Workspace
	in       *bufio.Reader
	out      io.Writer
	shutdown bool
}

// NewServer creates a new LSP Server speaking over in and out.
func NewServer(cfg Config, in io.Reader, out io.Writer) *Server {
	return &Server{
		ws:  NewWorkspace(cfg),
		in:  bufio.NewReader(in),
		out: out,
	}
}

// Serve runs the JSON-RPC message loop until exit or EOF.
func (s *Server) Serve() error {
	for {
		raw, err := readRPCMessage(s.in)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		var msg rpcMessage
		if err := json.Unmarshal(raw, &msg); err != nil {
			_ = s.sendError(nil, errCodeParseError, err.Error())
			continue
		}
		if stop := s.handleMessage(&msg); stop {
			return nil
		}
	}
}

func (s *Server) handleMessage(msg *rpcMessage) bool {
	switch msg.Method {
	case "initialize":
		var params InitializeParams
		_ = json.Unmarshal(msg.Params, &params)
		if s.ws.cfg.RootDir == "" {
			if params.RootURI != "" {
				s.ws.cfg.RootDir = uriToPath(params.RootURI)
			} else if params.RootPath != "" {
				s.ws.cfg.RootDir = params.RootPath
			}
			if s.ws.cfg.RootDir != "" {
				s.ws.detectModule(s.ws.cfg.RootDir)
			}
		}
		res := InitializeResult{
			Capabilities: ServerCapabilities{
				TextDocumentSync: 1, // Full sync
				CompletionProvider: &CompletionOptions{
					TriggerCharacters: []string{".", ":", "/"},
				},
				HoverProvider:              true,
				DefinitionProvider:         true,
				DocumentFormattingProvider: true,
			},
			ServerInfo: &ServerInfo{
				Name:    "sigoc-lsp",
				Version: s.ws.cfg.Version,
			},
		}
		_ = s.sendResult(msg.ID, res)

	case "initialized":
		// No-op notification.

	case "shutdown":
		s.shutdown = true
		_ = s.sendResult(msg.ID, nil)

	case "exit":
		return true

	case "textDocument/didOpen":
		var params DidOpenTextDocumentParams
		if err := json.Unmarshal(msg.Params, &params); err == nil {
			path := uriToPath(params.TextDocument.URI)
			s.ws.SetDocument(path, params.TextDocument.Text)
			s.publishDiagnosticsFor(path)
		}

	case "textDocument/didChange":
		var params DidChangeTextDocumentParams
		if err := json.Unmarshal(msg.Params, &params); err == nil && len(params.ContentChanges) > 0 {
			path := uriToPath(params.TextDocument.URI)
			// Full sync: take the latest content change.
			s.ws.SetDocument(path, params.ContentChanges[len(params.ContentChanges)-1].Text)
			s.publishDiagnosticsFor(path)
		}

	case "textDocument/didSave":
		var params DidSaveTextDocumentParams
		if err := json.Unmarshal(msg.Params, &params); err == nil {
			path := uriToPath(params.TextDocument.URI)
			if params.Text != nil {
				s.ws.SetDocument(path, *params.Text)
			}
			s.publishDiagnosticsFor(path)
		}

	case "textDocument/didClose":
		var params DidCloseTextDocumentParams
		if err := json.Unmarshal(msg.Params, &params); err == nil {
			path := uriToPath(params.TextDocument.URI)
			s.ws.DeleteDocument(path)
			_ = s.sendNotification("textDocument/publishDiagnostics", PublishDiagnosticsParams{
				URI:         params.TextDocument.URI,
				Diagnostics: []Diagnostic{},
			})
		}

	case "textDocument/completion":
		var params TextDocumentPositionParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			_ = s.sendError(msg.ID, errCodeInvalidParams, err.Error())
			return false
		}
		list := s.complete(uriToPath(params.TextDocument.URI), params.Position)
		_ = s.sendResult(msg.ID, list)

	case "textDocument/hover":
		var params TextDocumentPositionParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			_ = s.sendError(msg.ID, errCodeInvalidParams, err.Error())
			return false
		}
		h := s.hover(uriToPath(params.TextDocument.URI), params.Position)
		_ = s.sendResult(msg.ID, h)

	case "textDocument/definition":
		var params TextDocumentPositionParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			_ = s.sendError(msg.ID, errCodeInvalidParams, err.Error())
			return false
		}
		locs := s.definition(uriToPath(params.TextDocument.URI), params.Position)
		_ = s.sendResult(msg.ID, locs)

	case "textDocument/formatting":
		var params DocumentFormattingParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			_ = s.sendError(msg.ID, errCodeInvalidParams, err.Error())
			return false
		}
		edits, err := s.formatDoc(uriToPath(params.TextDocument.URI))
		if err != nil {
			_ = s.sendError(msg.ID, errCodeInternalError, err.Error())
			return false
		}
		_ = s.sendResult(msg.ID, edits)

	default:
		if msg.ID != nil {
			_ = s.sendError(msg.ID, errCodeMethodNotFound, "method not supported: "+msg.Method)
		}
	}
	return false
}

func (s *Server) sendResult(id *json.RawMessage, result any) error {
	return writeRPCMessage(s.out, rpcMessage{
		JSONRPC: "2.0",
		ID:      id,
		Result:  result,
	})
}

func (s *Server) sendError(id *json.RawMessage, code int, message string) error {
	return writeRPCMessage(s.out, rpcMessage{
		JSONRPC: "2.0",
		ID:      id,
		Error:   &rpcError{Code: code, Message: message},
	})
}

func (s *Server) sendNotification(method string, params any) error {
	raw, err := json.Marshal(params)
	if err != nil {
		return err
	}
	return writeRPCMessage(s.out, rpcMessage{
		JSONRPC: "2.0",
		Method:  method,
		Params:  raw,
	})
}

func (s *Server) publishDiagnosticsFor(path string) {
	analysis := s.ws.AnalyzeFile(path)
	diags := analysis.Diagnostics[path]
	if diags == nil {
		diags = []Diagnostic{}
	}
	_ = s.sendNotification("textDocument/publishDiagnostics", PublishDiagnosticsParams{
		URI:         pathToURI(path),
		Diagnostics: diags,
	})
}

// ---------------------------------------------------------------------------
// Formatting (backed by internal/go/format — identical to `sigoc fmt`)
// ---------------------------------------------------------------------------

func (s *Server) formatDoc(path string) ([]TextEdit, error) {
	src, ok := s.ws.GetDocument(path)
	if !ok {
		return []TextEdit{}, nil
	}
	formatted, err := format.Source([]byte(src))
	if err != nil {
		return nil, err
	}
	if string(formatted) == src {
		return []TextEdit{}, nil
	}
	lines := strings.Split(src, "\n")
	endLine := len(lines) - 1
	endCol := len(lines[endLine])
	return []TextEdit{{
		Range: Range{
			Start: Position{Line: 0, Character: 0},
			End:   Position{Line: endLine, Character: endCol},
		},
		NewText: string(formatted),
	}}, nil
}

// ---------------------------------------------------------------------------
// Completion (Go + C packages, keyword accessors, C struct fields, directives)
// ---------------------------------------------------------------------------

func (s *Server) complete(path string, pos Position) CompletionList {
	analysis := s.ws.AnalyzeFile(path)
	src := analysis.Sources[path]
	if src == "" {
		return CompletionList{Items: []CompletionItem{}}
	}

	lineText := lineAt(src, pos.Line)
	prefix := lineText
	if pos.Character >= 0 && pos.Character <= len(lineText) {
		prefix = lineText[:pos.Character]
	}

	// 1. Directive completion after `//sigo:` or `//go:`.
	trimmed := strings.TrimSpace(prefix)
	if strings.HasPrefix(trimmed, "//sigo:") || strings.HasPrefix(trimmed, "//go:") {
		isSigo := strings.HasPrefix(trimmed, "//sigo:")
		var items []CompletionItem
		for _, d := range s.ws.cfg.Directives {
			okPrefix := false
			for _, p := range d.Prefixes {
				if (isSigo && p == "sigo") || (!isSigo && p == "go") {
					okPrefix = true
					break
				}
			}
			if !okPrefix {
				continue
			}
			detail := d.Name
			if d.Syntax != "" {
				detail += " " + d.Syntax
			}
			items = append(items, CompletionItem{
				Label:         d.Name,
				Kind:          CompletionKindKeyword,
				Detail:        detail,
				Documentation: d.Doc,
			})
		}
		return CompletionList{Items: items}
	}

	// 2. Selector completion after `<expr>.` (including lowercase C symbols &
	// Go keywords on C packages and C structs).
	if dotIdx := strings.LastIndexByte(prefix, '.'); dotIdx >= 0 {
		recvName := extractTrailingIdent(prefix[:dotIdx])
		partial := strings.TrimSpace(prefix[dotIdx+1:])
		if recvName != "" && analysis.Info != nil && analysis.Files[path] != nil {
			items := s.completeSelector(analysis, path, pos, recvName, partial)
			if len(items) > 0 {
				return CompletionList{Items: items}
			}
		}
	}

	// 3. Keyed C struct literal completion inside `T{...}`.
	if items := s.completeStructLiteralFields(analysis, path, pos); len(items) > 0 {
		return CompletionList{Items: items}
	}

	return CompletionList{Items: []CompletionItem{}}
}

func (s *Server) completeSelector(analysis *PackageAnalysis, path string, pos Position, recvName, partial string) []CompletionItem {
	// Look for an imported package name matching recvName first.
	f := analysis.Files[path]
	for _, imp := range f.Imports {
		pkgObj := analysis.Info.Implicits[imp]
		if imp.Name != nil {
			pkgObj = analysis.Info.Defs[imp.Name]
		}
		pname, ok := pkgObj.(*types.PkgName)
		if !ok || pname == nil || pname.Name() != recvName {
			continue
		}
		return collectPackageCompletions(pname.Imported(), partial)
	}

	// Otherwise resolve the identifier recvName in scope at pos.
	offset := posToOffset(analysis.Sources[path], pos)
	tf := analysis.Fset.File(f.Pos())
	if tf == nil {
		return nil
	}
	targetPos := tf.Pos(clampInt(offset, 0, tf.Size()))
	if analysis.Pkg != nil && analysis.Pkg.Scope() != nil {
		if inner := analysis.Pkg.Scope().Innermost(targetPos); inner != nil {
			if _, obj := inner.LookupParent(recvName, targetPos); obj != nil {
				return collectTypeCompletions(obj.Type(), partial)
			}
		}
	}
	return nil
}

func collectPackageCompletions(pkg *types.Package, partial string) []CompletionItem {
	if pkg == nil || pkg.Scope() == nil {
		return nil
	}
	var items []CompletionItem
	seen := make(map[string]bool)
	for _, name := range pkg.Scope().Names() {
		if partial != "" && !strings.HasPrefix(name, partial) {
			continue
		}
		obj := pkg.Scope().Lookup(name)
		if obj == nil || !obj.Exported() {
			continue
		}
		seen[name] = true
		items = append(items, objectToCompletionItem(obj))
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Label < items[j].Label })
	return items
}

func collectTypeCompletions(t types.Type, partial string) []CompletionItem {
	if t == nil {
		return nil
	}
	t = types.Unalias(t)
	if ptr, ok := t.(*types.Pointer); ok {
		t = types.Unalias(ptr.Elem())
	}
	var items []CompletionItem
	if st, ok := t.Underlying().(*types.Struct); ok {
		for i := 0; i < st.NumFields(); i++ {
			fld := st.Field(i)
			if !fld.Exported() {
				continue
			}
			if partial != "" && !strings.HasPrefix(fld.Name(), partial) {
				continue
			}
			items = append(items, objectToCompletionItem(fld))
		}
	}
	mset := types.NewMethodSet(types.NewPointer(t))
	for i := 0; i < mset.Len(); i++ {
		m := mset.At(i).Obj()
		if !m.Exported() {
			continue
		}
		if partial != "" && !strings.HasPrefix(m.Name(), partial) {
			continue
		}
		items = append(items, objectToCompletionItem(m))
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Label < items[j].Label })
	return items
}

func (s *Server) completeStructLiteralFields(analysis *PackageAnalysis, path string, pos Position) []CompletionItem {
	f := analysis.Files[path]
	if f == nil || analysis.Info == nil {
		return nil
	}
	tf := analysis.Fset.File(f.Pos())
	if tf == nil {
		return nil
	}
	offset := posToOffset(analysis.Sources[path], pos)
	targetPos := tf.Pos(clampInt(offset, 0, tf.Size()))

	var innermost *ast.CompositeLit
	ast.Inspect(f, func(n ast.Node) bool {
		if n == nil {
			return false
		}
		if lit, ok := n.(*ast.CompositeLit); ok {
			if lit.Lbrace <= targetPos && targetPos <= lit.Rbrace {
				innermost = lit
			}
		}
		return true
	})
	if innermost == nil {
		return nil
	}
	tv, ok := analysis.Info.Types[innermost]
	if !ok || tv.Type == nil {
		return nil
	}
	st, ok := types.Unalias(tv.Type).Underlying().(*types.Struct)
	if !ok {
		return nil
	}
	var items []CompletionItem
	for i := 0; i < st.NumFields(); i++ {
		fld := st.Field(i)
		if !fld.Exported() {
			continue
		}
		item := objectToCompletionItem(fld)
		item.InsertText = fld.Name() + ": "
		items = append(items, item)
	}
	return items
}

func objectToCompletionItem(obj types.Object) CompletionItem {
	item := CompletionItem{
		Label:  obj.Name(),
		Detail: types.ObjectString(obj, nil),
	}
	switch obj.(type) {
	case *types.Func:
		item.Kind = CompletionKindFunction
	case *types.Const:
		item.Kind = CompletionKindConstant
	case *types.TypeName:
		item.Kind = CompletionKindStruct
	case *types.Var:
		if v := obj.(*types.Var); v.IsField() {
			item.Kind = CompletionKindField
		} else {
			item.Kind = CompletionKindVariable
		}
	}
	if meta := types.GetCObjectMeta(obj); meta != nil {
		item.Documentation = formatCMetaSummary(obj, meta)
	}
	return item
}

// ---------------------------------------------------------------------------
// Hover & Go-to-Definition (including C header file:line navigation!)
// ---------------------------------------------------------------------------

func (s *Server) hover(path string, pos Position) *Hover {
	analysis := s.ws.AnalyzeFile(path)
	ident, obj := findIdentAndObjectAt(analysis, path, pos)
	if ident == nil || obj == nil {
		return nil
	}

	var b strings.Builder
	fmt.Fprintf(&b, "```go\n%s\n```", types.ObjectString(obj, nil))
	if c, ok := obj.(*types.Const); ok && c.Val() != nil {
		fmt.Fprintf(&b, "\n\nConstant value: `%s`", c.Val().ExactString())
	}
	if meta := types.GetCObjectMeta(obj); meta != nil {
		if summary := formatCMetaSummary(obj, meta); summary != "" {
			fmt.Fprintf(&b, "\n\n%s", summary)
		}
	}

	r := nodeRange(analysis.Fset, ident)
	return &Hover{
		Contents: MarkupContent{
			Kind:  "markdown",
			Value: b.String(),
		},
		Range: &r,
	}
}

func (s *Server) definition(path string, pos Position) []Location {
	analysis := s.ws.AnalyzeFile(path)
	_, obj := findIdentAndObjectAt(analysis, path, pos)
	if obj == nil {
		return []Location{}
	}

	// Native C symbol: jump directly to the declaring C header file and line!
	if meta := types.GetCObjectMeta(obj); meta != nil && meta.HeaderFile != "" {
		line := meta.HeaderLine - 1
		if line < 0 {
			line = 0
		}
		return []Location{{
			URI: pathToURI(meta.HeaderFile),
			Range: Range{
				Start: Position{Line: line, Character: 0},
				End:   Position{Line: line, Character: 0},
			},
		}}
	}

	// Ordinary Go symbol: jump to its declaration in Go source.
	if obj.Pos().IsValid() {
		p := analysis.Fset.Position(obj.Pos())
		if p.Filename != "" {
			line := p.Line - 1
			if line < 0 {
				line = 0
			}
			col := p.Column - 1
			if col < 0 {
				col = 0
			}
			return []Location{{
				URI: pathToURI(p.Filename),
				Range: Range{
					Start: Position{Line: line, Character: col},
					End:   Position{Line: line, Character: col + len(obj.Name())},
				},
			}}
		}
	}
	return []Location{}
}

func formatCMetaSummary(obj types.Object, meta *types.CObjectMeta) string {
	var parts []string
	if meta.IsUnion {
		parts = append(parts, "C `union`")
	} else if meta.TagKind == types.CTagStruct {
		parts = append(parts, "C `struct`")
	} else if meta.TagKind == types.CTagEnum {
		parts = append(parts, "C `enum`")
	}
	if meta.ByteSize >= 0 {
		if meta.ByteAlign > 0 {
			parts = append(parts, fmt.Sprintf("size=%d B, align=%d B", meta.ByteSize, meta.ByteAlign))
		} else {
			parts = append(parts, fmt.Sprintf("size=%d B", meta.ByteSize))
		}
	}
	if meta.ByteOffset >= 0 {
		if meta.BitWidth > 0 {
			parts = append(parts, fmt.Sprintf("offset=%d B (bits %d..%d, width=%d)", meta.ByteOffset, meta.BitOffset, meta.BitOffset+meta.BitWidth-1, meta.BitWidth))
		} else {
			parts = append(parts, fmt.Sprintf("offset=%d B", meta.ByteOffset))
		}
	}
	if meta.Packed {
		parts = append(parts, "`packed`")
	}
	if meta.Volatile {
		parts = append(parts, "`volatile`")
	}
	if meta.IsInline {
		parts = append(parts, "`static inline` (bitcode-inlined)")
	}
	if meta.IsVariadic {
		parts = append(parts, "variadic `...`")
	}
	if meta.HeaderFile != "" {
		if meta.HeaderLine > 0 {
			parts = append(parts, fmt.Sprintf("declared at `%s:%d`", meta.HeaderFile, meta.HeaderLine))
		} else {
			parts = append(parts, fmt.Sprintf("declared in `%s`", meta.HeaderFile))
		}
	}
	return strings.Join(parts, " · ")
}

func findIdentAndObjectAt(analysis *PackageAnalysis, path string, pos Position) (*ast.Ident, types.Object) {
	if analysis == nil || analysis.Info == nil {
		return nil, nil
	}
	f := analysis.Files[path]
	if f == nil {
		return nil, nil
	}
	tf := analysis.Fset.File(f.Pos())
	if tf == nil {
		return nil, nil
	}
	offset := posToOffset(analysis.Sources[path], pos)
	targetPos := tf.Pos(clampInt(offset, 0, tf.Size()))

	var found *ast.Ident
	ast.Inspect(f, func(n ast.Node) bool {
		if n == nil || found != nil {
			return false
		}
		if id, ok := n.(*ast.Ident); ok {
			if id.Pos() <= targetPos && targetPos <= id.End() {
				found = id
				return false
			}
		}
		return true
	})
	if found == nil {
		return nil, nil
	}
	if obj := analysis.Info.Uses[found]; obj != nil {
		return found, obj
	}
	if obj := analysis.Info.Defs[found]; obj != nil {
		return found, obj
	}
	return found, nil
}

func nodeRange(fset *token.FileSet, n ast.Node) Range {
	start := fset.Position(n.Pos())
	end := fset.Position(n.End())
	return Range{
		Start: Position{Line: max(0, start.Line-1), Character: max(0, start.Column-1)},
		End:   Position{Line: max(0, end.Line-1), Character: max(0, end.Column-1)},
	}
}

func lineAt(src string, line int) string {
	lines := strings.Split(src, "\n")
	if line < 0 || line >= len(lines) {
		return ""
	}
	return lines[line]
}

func posToOffset(src string, pos Position) int {
	curLine := 0
	for i := 0; i < len(src); i++ {
		if curLine == pos.Line {
			off := i + pos.Character
			if off > len(src) {
				return len(src)
			}
			return off
		}
		if src[i] == '\n' {
			curLine++
		}
	}
	return len(src)
}

func extractTrailingIdent(s string) string {
	s = strings.TrimSpace(s)
	end := len(s)
	start := end
	for start > 0 {
		ch := s[start-1]
		if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' {
			start--
		} else {
			break
		}
	}
	return s[start:end]
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
