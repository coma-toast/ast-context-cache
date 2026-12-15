package indexer

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/search"
	sitter "github.com/smacker/go-tree-sitter"
	"github.com/smacker/go-tree-sitter/bash"
	"github.com/smacker/go-tree-sitter/golang"
	"github.com/smacker/go-tree-sitter/hcl"
	"github.com/smacker/go-tree-sitter/javascript"
	"github.com/smacker/go-tree-sitter/markdown"
	"github.com/smacker/go-tree-sitter/markdown/tree-sitter-markdown"
	"github.com/smacker/go-tree-sitter/python"
	"github.com/smacker/go-tree-sitter/rust"
	"github.com/smacker/go-tree-sitter/typescript/tsx"
	"github.com/smacker/go-tree-sitter/typescript/typescript"
	"github.com/smacker/go-tree-sitter/yaml"
)

const (
	deleteFileSymbolsQuery   = "DELETE FROM symbols WHERE file = ? AND project_path = ?"
	deleteFileEdgesQuery     = "DELETE FROM edges WHERE source_file = ? AND project_path = ?"
	insertSymbolQuery        = "INSERT INTO symbols (name, kind, file, start_line, end_line, code, fqn, project_path, skeleton, embed_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
	countSymbolsQuery        = "SELECT COUNT(*), COUNT(DISTINCT file) FROM symbols"
	countProjectSymbolsQuery = "SELECT COUNT(*), COUNT(DISTINCT file) FROM symbols WHERE project_path = ?"
)

var SkipDirs = map[string]bool{
	"node_modules": true, "vendor": true, "venv": true, "env": true,
	"__pycache__": true, "dist": true, "build": true, ".astcache": true,
	"target": true, "bower_components": true, "third_party": true,
	"site-packages": true, "coverage": true, "tmp": true,
	"pkg": true, "Pods": true,
}

func ShouldSkipDir(name string) bool {
	return strings.HasPrefix(name, ".") || SkipDirs[name]
}

func GetLanguage(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	if indexLogFilesEnabled() {
		switch ext {
		case ".log", ".txt":
			return "plaintext"
		}
	}
	switch ext {
	case ".py":
		return "python"
	case ".js", ".jsx":
		return "javascript"
	case ".ts":
		return "typescript"
	case ".tsx":
		return "tsx"
	case ".go":
		return "go"
	case ".rs":
		return "rust"
	case ".sh":
		return "bash"
	case ".fish":
		return "fish"
	case ".yaml", ".yml":
		return "yaml"
	case ".tf", ".tfvars":
		return "hcl"
	case ".md", ".markdown":
		return "markdown"
	}
	return ""
}

func IsCodeFile(path string) bool {
	return GetLanguage(path) != ""
}

func getSitterLanguage(lang string) *sitter.Language {
	switch lang {
	case "python":
		return python.GetLanguage()
	case "javascript":
		return javascript.GetLanguage()
	case "typescript":
		return typescript.GetLanguage()
	case "tsx":
		return tsx.GetLanguage()
	case "go":
		return golang.GetLanguage()
	case "rust":
		return rust.GetLanguage()
	case "bash":
		return bash.GetLanguage()
	case "yaml":
		return yaml.GetLanguage()
	case "hcl":
		return hcl.GetLanguage()
	case "markdown":
		return tree_sitter_markdown.GetLanguage()
	}
	return nil
}

type SymbolDef struct {
	Name string
	Kind string
}

func extractSymbol(node *sitter.Node, content []byte, lang string) *SymbolDef {
	nodeType := node.Type()

	switch lang {
	case "python":
		switch nodeType {
		case "function_definition":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "function"}
		case "class_definition":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "class"}
		case "decorated_definition":
			for j := 0; j < int(node.NamedChildCount()); j++ {
				if s := extractSymbol(node.NamedChild(j), content, lang); s != nil {
					return s
				}
			}
		}

	case "javascript":
		switch nodeType {
		case "function_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "function"}
		case "class_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "class"}
		case "lexical_declaration", "variable_declaration":
			if name := getVarDeclName(node, content); name != "" {
				return &SymbolDef{name, "variable"}
			}
		case "export_statement":
			for j := 0; j < int(node.NamedChildCount()); j++ {
				if s := extractSymbol(node.NamedChild(j), content, lang); s != nil {
					return s
				}
			}
		}

	case "typescript", "tsx":
		switch nodeType {
		case "function_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "function"}
		// TS names classes, interfaces and type aliases with a type_identifier, not an identifier.
		case "class_declaration", "abstract_class_declaration":
			return &SymbolDef{nodeName(node, content), "class"}
		case "interface_declaration":
			return &SymbolDef{nodeName(node, content), "interface"}
		case "type_alias_declaration":
			return &SymbolDef{nodeName(node, content), "type"}
		case "enum_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "enum"}
		case "lexical_declaration", "variable_declaration":
			if name := getVarDeclName(node, content); name != "" {
				return &SymbolDef{name, "variable"}
			}
		case "export_statement":
			for j := 0; j < int(node.NamedChildCount()); j++ {
				if s := extractSymbol(node.NamedChild(j), content, lang); s != nil {
					return s
				}
			}
		}

	case "go":
		switch nodeType {
		case "function_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "identifier"), "function"}
		case "method_declaration":
			return &SymbolDef{getFirstChildByType(node, content, "field_identifier"), "method"}
		case "type_declaration":
			for j := 0; j < int(node.NamedChildCount()); j++ {
				child := node.NamedChild(j)
				if child.Type() == "type_spec" {
					name := getFirstChildByType(child, content, "type_identifier")
					if name != "" {
						kind := "type"
						for k := 0; k < int(child.NamedChildCount()); k++ {
							switch child.NamedChild(k).Type() {
							case "struct_type":
								kind = "struct"
							case "interface_type":
								kind = "interface"
							}
						}
						return &SymbolDef{name, kind}
					}
				}
			}
		}

	case "bash":
		if nodeType == "function_definition" {
			return &SymbolDef{getFirstChildByType(node, content, "word"), "function"}
		}

	case "hcl":
		switch nodeType {
		case "block":
			return extractHCLBlock(node, content)
		case "attribute":
			name := getFirstChildByType(node, content, "identifier")
			if name != "" {
				return &SymbolDef{name, "variable"}
			}
		}

	case "markdown":
		return extractMarkdownSymbol(node, content)

	}

	return nil
}

func extractHCLBlock(node *sitter.Node, content []byte) *SymbolDef {
	var blockType string
	var labels []string
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		switch child.Type() {
		case "identifier":
			if blockType == "" {
				blockType = child.Content(content)
			}
		case "string_lit":
			if lit := getFirstChildByType(child, content, "template_literal"); lit != "" {
				labels = append(labels, lit)
			}
		}
	}
	if blockType == "" {
		return nil
	}
	name := blockType
	if len(labels) > 0 {
		name = strings.Join(labels, ".")
	}
	return &SymbolDef{name, blockType}
}

// extractImports returns the modules a single Go/HCL top-level node or bash
// command imports. Python and JS/TS imports are collected by collectImports
// (imports.go), which also walks function bodies.
func extractImports(node *sitter.Node, content []byte, lang string) []string {
	var imports []string
	nodeType := node.Type()

	switch lang {
	case "go":
		if nodeType == "import_declaration" {
			for i := 0; i < int(node.NamedChildCount()); i++ {
				child := node.NamedChild(i)
				switch child.Type() {
				case "import_spec":
					p := getFirstChildByType(child, content, "interpreted_string_literal")
					if p != "" {
						imports = append(imports, strings.Trim(p, "\""))
					}
				case "import_spec_list":
					for j := 0; j < int(child.NamedChildCount()); j++ {
						spec := child.NamedChild(j)
						if spec.Type() == "import_spec" {
							p := getFirstChildByType(spec, content, "interpreted_string_literal")
							if p != "" {
								imports = append(imports, strings.Trim(p, "\""))
							}
						}
					}
				}
			}
		}

	case "bash":
		if nodeType == "command" {
			name := getFirstChildByType(node, content, "command_name")
			if name == "source" || name == "." {
				for i := 0; i < int(node.NamedChildCount()); i++ {
					child := node.NamedChild(i)
					if child.Type() == "word" || child.Type() == "string" {
						value := strings.Trim(child.Content(content), "'\"")
						if value != name {
							imports = append(imports, value)
						}
					}
				}
			}
		}

	case "hcl":
		if nodeType == "block" {
			blockType := getFirstChildByType(node, content, "identifier")
			if blockType == "module" {
				if src := hclBlockAttrValue(node, content, "source"); src != "" {
					imports = append(imports, src)
				}
			}
		}
	}

	return imports
}

func hclBlockAttrValue(block *sitter.Node, content []byte, attrName string) string {
	for i := 0; i < int(block.NamedChildCount()); i++ {
		child := block.NamedChild(i)
		if child.Type() == "body" {
			for j := 0; j < int(child.NamedChildCount()); j++ {
				attr := child.NamedChild(j)
				if attr.Type() != "attribute" {
					continue
				}
				name := getFirstChildByType(attr, content, "identifier")
				if name != attrName {
					continue
				}
				for k := 0; k < int(attr.NamedChildCount()); k++ {
					expr := attr.NamedChild(k)
					if expr.Type() == "expression" {
						return extractHCLStringValue(expr, content)
					}
				}
			}
		}
	}
	return ""
}

func extractHCLStringValue(expr *sitter.Node, content []byte) string {
	for i := 0; i < int(expr.NamedChildCount()); i++ {
		child := expr.NamedChild(i)
		if child.Type() == "literal_value" {
			for j := 0; j < int(child.NamedChildCount()); j++ {
				lit := child.NamedChild(j)
				if lit.Type() == "string_lit" {
					if tpl := getFirstChildByType(lit, content, "template_literal"); tpl != "" {
						return tpl
					}
				}
			}
		}
	}
	return ""
}

func extractMarkdownSymbol(node *sitter.Node, content []byte) *SymbolDef {
	nodeType := node.Type()

	switch nodeType {
	case "atx_heading":
		text := extractHeadingText(node, content)
		if text != "" {
			return &SymbolDef{text, "heading"}
		}
	case "setext_heading":
		text := extractHeadingText(node, content)
		if text != "" {
			return &SymbolDef{text, "heading"}
		}
	case "fenced_code_block":
		lang := extractCodeBlockLanguage(node, content)
		if lang != "" {
			return &SymbolDef{fmt.Sprintf("code_block (%s)", lang), "code_block"}
		}
		return &SymbolDef{"code_block", "code_block"}
	case "link", "inline_link", "shortcut_link", "full_reference_link":
		text := extractLinkText(node, content)
		if text != "" {
			return &SymbolDef{text, "link"}
		}
	case "image":
		alt := extractImageAlt(node, content)
		if alt != "" {
			return &SymbolDef{alt, "image"}
		}
	case "table", "pipe_table":
		return &SymbolDef{"table", "table"}
	case "list":
		return &SymbolDef{"list", "list"}
	}
	return nil
}

func extractHeadingText(node *sitter.Node, content []byte) string {
	return findInlineContent(node, content)
}

// findInlineContent returns the first "inline" node's content, searching the
// node's direct children and one level deeper (setext headings nest their
// inline text under a paragraph child).
func findInlineContent(node *sitter.Node, content []byte) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == "inline" {
			return strings.TrimSpace(child.Content(content))
		}
		if text := findInlineContent(child, content); text != "" {
			return text
		}
	}
	return ""
}

func extractCodeBlockLanguage(node *sitter.Node, content []byte) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == "info_string" {
			return strings.TrimSpace(child.Content(content))
		}
	}
	return ""
}

func extractLinkText(node *sitter.Node, content []byte) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == "link_text" {
			return strings.TrimSpace(child.Content(content))
		}
	}
	return ""
}

func extractImageAlt(node *sitter.Node, content []byte) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == "image_description" || child.Type() == "image_alt" {
			return strings.TrimSpace(child.Content(content))
		}
	}
	return ""
}

func getFirstChildByType(node *sitter.Node, content []byte, nodeType string) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == nodeType {
			return child.Content(content)
		}
	}
	return ""
}

func getVarDeclName(node *sitter.Node, content []byte) string {
	for i := 0; i < int(node.NamedChildCount()); i++ {
		child := node.NamedChild(i)
		if child.Type() == "variable_declarator" {
			return getFirstChildByType(child, content, "identifier")
		}
	}
	return ""
}

func indexMarkdownFile(filePath, projectPath string) (count, fullTokens, skeletonTokens int, err error) {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return 0, 0, 0, err
	}

	mdTree, err := markdown.ParseCtx(context.Background(), nil, content)
	if err != nil {
		return 0, 0, 0, err
	}
	defer mdTree.BlockTree().Close()

	err = db.IndexWrite(func(tx *sql.Tx) error {
		if err := deleteCodeVectorsTx(tx, filePath, projectPath); err != nil {
			return err
		}
		if _, err := tx.Exec(deleteFileSymbolsQuery, filePath, projectPath); err != nil {
			return err
		}
		if _, err := tx.Exec(deleteFileEdgesQuery, filePath, projectPath); err != nil {
			return err
		}

		lines := strings.Split(string(content), "\n")

		walkMarkdownNodes := collectMarkdownNodes(mdTree, content)

		for _, node := range walkMarkdownNodes {
			sym := extractMarkdownSymbol(node, content)
			if sym == nil || sym.Name == "" {
				continue
			}
			start := node.StartPoint()
			end := node.EndPoint()
			code := ""
			if int(start.Row) < len(lines) {
				code = strings.TrimSpace(lines[start.Row])
			}
			fqn := fmt.Sprintf("%s.%s", filepath.Base(filePath), sym.Name)
			skeleton := ""
			if int(start.Row) < len(lines) && int(end.Row) < len(lines) {
				src := strings.Join(lines[start.Row:end.Row+1], "\n")
				fullTokens += db.EstimateTokens(src)
				skeleton = ExtractSkeleton(src, "markdown", sym.Kind)
				skeletonTokens += db.EstimateTokens(skeleton)
			}
			embedHash := ExpectedEmbedHash(sym.Kind, sym.Name, filePath, int(start.Row)+1, int(end.Row)+1)
			if _, err := tx.Exec(insertSymbolQuery,
				sym.Name, sym.Kind, filePath, start.Row+1, end.Row+1, code, fqn, projectPath, skeleton, embedHash); err == nil {
				count++
			}
		}
		return db.UpsertIndexedFileWith(tx, filePath, projectPath, time.Now())
	})
	if err != nil {
		return 0, 0, 0, err
	}
	search.Cache.DeleteByFile(filePath, projectPath)
	db.InvalidateSummariesForFile(filePath, projectPath)
	notifyIndexCommitted(projectPath)
	return count, fullTokens, skeletonTokens, nil
}

func collectMarkdownNodes(mdTree *markdown.MarkdownTree, content []byte) []*sitter.Node {
	var nodes []*sitter.Node
	root := mdTree.BlockTree().RootNode()

	var walk func(*sitter.Node)
	walk = func(node *sitter.Node) {
		nodes = append(nodes, node)
		for i := 0; i < int(node.NamedChildCount()); i++ {
			walk(node.NamedChild(i))
		}
		// Also walk inline trees
		inlineTree := mdTree.InlineTree(node)
		if inlineTree != nil {
			inlineRoot := inlineTree.RootNode()
			for j := 0; j < int(inlineRoot.NamedChildCount()); j++ {
				walk(inlineRoot.NamedChild(j))
			}
		}
	}

	for i := 0; i < int(root.NamedChildCount()); i++ {
		walk(root.NamedChild(i))
	}
	return nodes
}

func IndexFile(filePath, projectPath string) (count, fullTokens, skeletonTokens int, err error) {
	filePath = filepath.Clean(filePath)
	if projectlinks.IsUnderLinkedChild(filePath, projectPath) {
		return 0, 0, 0, nil
	}
	if target, alias := SymlinkAlias(filePath, projectPath); alias {
		// Drop rows from before symlink dedup so the target's symbols appear once.
		_ = PurgeFile(filePath, projectPath)
		return 0, 0, 0, errs.WrapMessage(fmt.Sprintf("failed to index %s (target %q)", filePath, target), ErrSymlinkAlias, "file", filePath, "target", target)
	}
	lang := GetLanguage(filePath)
	if lang == "" {
		return 0, 0, 0, errs.NewCode(errs.CodeUnsupported, "unsupported file type", "file", filePath)
	}
	if lang == "plaintext" {
		return indexPlaintextFile(filePath, projectPath)
	}
	if lang == "fish" {
		return IndexFishFile(filePath, projectPath)
	}
	if lang == "markdown" {
		return indexMarkdownFile(filePath, projectPath)
	}

	content, err := os.ReadFile(filePath)
	if err != nil {
		return 0, 0, 0, err
	}

	sitterLang := getSitterLanguage(lang)
	if sitterLang == nil {
		return 0, 0, 0, errs.NewCode(errs.CodeUnsupported, "no parser for language", "language", lang)
	}

	parser := sitter.NewParser()
	parser.SetLanguage(sitterLang)

	tree, err := parser.ParseCtx(context.Background(), nil, content)
	if err != nil {
		return 0, 0, 0, err
	}
	defer tree.Close()

	err = db.IndexWrite(func(tx *sql.Tx) error {
		if err := deleteCodeVectorsTx(tx, filePath, projectPath); err != nil {
			return err
		}
		if _, err := tx.Exec(deleteFileSymbolsQuery, filePath, projectPath); err != nil {
			return err
		}
		if _, err := tx.Exec(deleteFileEdgesQuery, filePath, projectPath); err != nil {
			return err
		}

		lines := strings.Split(string(content), "\n")
		root := tree.RootNode()

		if lang == "yaml" {
			var e error
			count, fullTokens, skeletonTokens, e = indexYAMLTree(tx, root, content, lines, filePath, projectPath)
			if e != nil {
				return e
			}
			return db.UpsertIndexedFileWith(tx, filePath, projectPath, time.Now())
		}

		if err := insertImportEdges(tx, collectImports(root, content, lang), filePath, projectPath); err != nil {
			return err
		}
		walkNodes := collectTopLevelNodes(root, lang)
		for _, node := range walkNodes {
			for _, sym := range declaredSymbols(node, content, lang) {
				start := sym.Node.StartPoint()
				end := sym.Node.EndPoint()
				code := ""
				fqn := fmt.Sprintf("%s.%s", filepath.Base(filePath), sym.Qualified())
				skeleton := ""
				if int(start.Row) < len(lines) && int(end.Row) < len(lines) {
					src := nodeSource(lines, start, end)
					code = strings.TrimSpace(strings.SplitN(src, "\n", 2)[0])
					// A member's source is already inside its class's, so only
					// top-level symbols add to the file's full-source baseline.
					if sym.Node.Equal(node) {
						fullTokens += db.EstimateTokens(src)
					}
					skeleton = ExtractSkeleton(src, lang, sym.Kind)
					skeletonTokens += db.EstimateTokens(skeleton)
				}
				embedHash := ExpectedEmbedHash(sym.Kind, sym.Name, filePath, int(start.Row)+1, int(end.Row)+1)
				if _, err := tx.Exec(insertSymbolQuery,
					sym.Name, sym.Kind, filePath, start.Row+1, end.Row+1, code, fqn, projectPath, skeleton, embedHash); err == nil {
					count++
				}
			}
		}
		return db.UpsertIndexedFileWith(tx, filePath, projectPath, time.Now())
	})
	if err != nil {
		return 0, 0, 0, err
	}
	search.Cache.DeleteByFile(filePath, projectPath)
	db.InvalidateSummariesForFile(filePath, projectPath)
	notifyIndexCommitted(projectPath)
	return count, fullTokens, skeletonTokens, nil
}

// ParseSymbols returns the symbols tree-sitter finds in content (top-level
// declarations plus class methods) without touching the index, so two revisions
// of a file can be compared. Languages with their own indexing path (yaml, fish,
// plaintext) yield no symbols here.
func ParseSymbols(content []byte, lang string) []SymbolDef {
	sitterLang := getSitterLanguage(lang)
	if sitterLang == nil || lang == "yaml" || lang == "markdown" {
		return nil
	}
	parser := sitter.NewParser()
	parser.SetLanguage(sitterLang)
	tree, err := parser.ParseCtx(context.Background(), nil, content)
	if err != nil {
		return nil
	}
	defer tree.Close()
	var out []SymbolDef
	for _, node := range collectTopLevelNodes(tree.RootNode(), lang) {
		for _, sym := range declaredSymbols(node, content, lang) {
			out = append(out, sym.SymbolDef)
		}
	}
	return out
}

// collectTopLevelNodes returns the nodes to walk for symbol extraction.
// For HCL, we descend into the body node since blocks are children of body, not config_file directly.
func collectTopLevelNodes(root *sitter.Node, lang string) []*sitter.Node {
	var nodes []*sitter.Node
	if lang == "hcl" {
		for i := 0; i < int(root.NamedChildCount()); i++ {
			child := root.NamedChild(i)
			if child.Type() == "body" {
				for j := 0; j < int(child.NamedChildCount()); j++ {
					nodes = append(nodes, child.NamedChild(j))
				}
				return nodes
			}
		}
	}
	for i := 0; i < int(root.NamedChildCount()); i++ {
		nodes = append(nodes, root.NamedChild(i))
	}
	return nodes
}

func IndexDirectory(dirPath, projectPath string) (int, error) {
	return IndexDirectoryProgress(dirPath, projectPath, nil)
}

// IndexDirectoryProgress is IndexDirectory with an optional per-file callback (symbols
// indexed or reused for that file), used by async index_files jobs to report progress.
//
// A projectPath that is itself a symlink to a directory is keyed under its target
// (projectlinks.CanonicalProject), and a dirPath reaching into the project through
// a symlink is respelled under it, so the walk never starts at a link: Walk Lstats
// its root and would visit a linked root as a single non-directory entry.
func IndexDirectoryProgress(dirPath, projectPath string, onFile func(symbols int)) (int, error) {
	projectPath = projectlinks.CanonicalProject(projectPath)
	dirPath = projectlinks.RebaseIntoProject(projectlinks.CanonicalProject(dirPath), projectPath)
	if fi, err := os.Stat(dirPath); err == nil && !fi.IsDir() {
		return 0, errs.NewCode(errs.CodeInvalidInput, "path is not a directory", "path", dirPath, "project", projectPath)
	}
	if kids := projectlinks.SpaceCheckouts(projectPath); len(kids) > 0 {
		return indexSpace(dirPath, projectPath, kids, onFile)
	}
	if dirPath == projectPath {
		projectlinks.SyncAutoLinks(projectPath)
	}
	// A fresh checkout of an already-indexed repo copies unchanged files from its
	// sibling instead of re-parsing and re-embedding them.
	reuse := FindReuseSource(projectPath)
	reused, parsed, count, files := 0, 0, 0, 0
	filter := NewPathFilter(projectPath)
	err := filepath.Walk(dirPath, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			if ShouldSkipDir(info.Name()) {
				return filepath.SkipDir
			}
			if projectlinks.ShouldSkipDirDuringWalk(path, projectPath) {
				return filepath.SkipDir
			}
			// The walk root may be a subdirectory, so check its ancestors too.
			if (path == dirPath && filter.IgnoredByFiles(path, true)) || filter.SkipDir(path) {
				return filepath.SkipDir
			}
			return nil
		}
		if !IsCodeFile(path) {
			return nil
		}
		if SkipSymlinkAlias(path, projectPath, info) {
			return nil
		}
		if filter.SkipFile(path) {
			return nil
		}
		files++
		out, err := IndexOrReuse(path, projectPath, reuse)
		if err != nil {
			logger.Warn("Failed to index file", "file", path, "error", err)
		}
		if out.Reused {
			reused++
		} else if err == nil {
			parsed++
		}
		count += out.Symbols
		if onFile != nil {
			onFile(out.Symbols)
		}
		return nil
	})
	LogReuse(reuse, projectPath, reused, parsed)
	if err == nil && files == 0 {
		logger.Warn("No code files found to index", "path", dirPath, "project", projectPath)
	}
	// Files deleted while no watcher was running (e.g. server down) are never seen
	// by the walk above; drop their rows so search stops returning them.
	PruneMissingFiles(dirPath, projectPath)
	return count, err
}

// indexSpace indexes a wtg space root as its child checkouts: each becomes its own
// project (reusing a sibling checkout's index where it can) linked under the root,
// so the root is never indexed as one project that duplicates them all.
func indexSpace(dirPath, root string, kids []string, onFile func(symbols int)) (int, error) {
	projectlinks.LinkSpaceCheckouts(root, kids)
	total := 0
	for _, k := range kids {
		dir := ""
		switch {
		case dirPath == root:
			dir = k
		case projectlinks.IsUnderPath(dirPath, k):
			dir = dirPath
		default:
			continue
		}
		n, err := IndexDirectoryProgress(dir, k, onFile)
		total += n
		if err != nil {
			return total, err
		}
		if dirPath != root {
			return total, nil
		}
	}
	if dirPath != root {
		return 0, errs.NewCode(errs.CodeInvalidInput, "path is in a wtg space but outside every checkout; index it with its own project_path", "path", dirPath, "space", root)
	}
	logger.Info("Indexed space checkouts", "space", root, "checkouts", len(kids), "symbols", total)
	return total, nil
}

// LogReuse logs how many files a first index copied from a sibling checkout
// versus parsed, so reuse (or its absence) shows up in the server log.
func LogReuse(src *ReuseSource, projectPath string, reused, parsed int) {
	if src == nil || reused == 0 {
		return
	}
	logger.Info("Reused unchanged files from sibling checkout", "files", reused, "parsed", parsed, "sibling", src.ProjectPath, "project", projectPath)
}

func GetIndexStats(projectPath string) (map[string]interface{}, error) {
	conn, err := db.IndexReader()
	if err != nil {
		return nil, err
	}
	if projectPath == "" {
		var nodes, files int
		err := conn.QueryRow(countSymbolsQuery).Scan(&nodes, &files)
		if err != nil {
			return nil, err
		}
		return map[string]interface{}{"total_nodes": nodes, "total_files": files}, nil
	}
	var ownNodes, ownFiles int
	err = conn.QueryRow(countProjectSymbolsQuery, projectPath).Scan(&ownNodes, &ownFiles)
	if err != nil {
		return nil, err
	}
	out := map[string]interface{}{
		"total_nodes": ownNodes,
		"total_files": ownFiles,
		"own_nodes":   ownNodes,
		"own_files":   ownFiles,
	}
	linked, _ := projectlinks.Links(projectPath)
	if len(linked) > 0 {
		out["linked_projects"] = linked
		var linkedInfo []map[string]interface{}
		var totalNodes, totalFiles int
		totalNodes = ownNodes
		totalFiles = ownFiles
		for _, child := range linked {
			sym, fil := projectlinks.LinkStats(child)
			linkedInfo = append(linkedInfo, map[string]interface{}{
				"path":        child,
				"total_nodes": sym,
				"total_files": fil,
			})
			totalNodes += sym
			totalFiles += fil
		}
		out["linked"] = linkedInfo
		out["total_nodes"] = totalNodes
		out["total_files"] = totalFiles
	}
	return out, nil
}

func ReadSourceRange(file string, startLine, endLine int, cache map[string][]string) string {
	if _, ok := cache[file]; !ok {
		content, err := os.ReadFile(file)
		if err != nil {
			return ""
		}
		cache[file] = strings.Split(string(content), "\n")
	}
	lines := cache[file]
	if startLine < 1 || endLine > len(lines) || startLine > endLine {
		return ""
	}
	return strings.Join(lines[startLine-1:endLine], "\n")
}
