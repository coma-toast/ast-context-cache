package ngramopt

import (
	"context"
	"os"
	"regexp"
	"strings"
	"unicode"

	sitter "github.com/smacker/go-tree-sitter"
	"github.com/smacker/go-tree-sitter/golang"
	"github.com/smacker/go-tree-sitter/javascript"
	"github.com/smacker/go-tree-sitter/python"
	"github.com/smacker/go-tree-sitter/rust"
	"github.com/smacker/go-tree-sitter/typescript/tsx"
	"github.com/smacker/go-tree-sitter/typescript/typescript"
)

var (
	cliFlagRe = regexp.MustCompile(`add_argument\(\s*["'](--?[a-zA-Z0-9_-]+)["']`)
	sqlColRe  = regexp.MustCompile(`(?i)\b(?:SELECT|WHERE|INSERT\s+INTO|UPDATE)\b[^;\n]*`)
)

// ExtractRepo scans repoRoot, loads/updates the external incremental parse cache,
// and extracts AST-bound local symbols, internal function signatures, idioms, and advisories.
func ExtractRepo(repoRoot string, opts ScanOptions) (*ExtractResult, error) {
	cfg, err := LoadConfig(repoRoot)
	if err != nil {
		return nil, err
	}
	files, skips, err := DiscoverFiles(repoRoot, cfg, opts)
	if err != nil {
		return nil, err
	}

	cachePath := parseCachePath(repoRoot, opts.CacheDir)
	cache := loadParseCache(cachePath)
	nextCache := parseCacheFile{Version: 1, Entries: make(map[string]FileParseSummary, len(files))}

	res := &ExtractResult{
		RepoRoot:   repoRoot,
		Config:     cfg,
		Files:      files,
		ScopeNames: map[string][]string{},
		SkipCounts: skips,
	}

	for _, f := range files {
		if prev, ok := cache.Entries[f.RelPath]; ok &&
			prev.Entry.MtimeNS == f.MtimeNS &&
			prev.Entry.SizeBytes == f.SizeBytes &&
			prev.Entry.SHA256 == f.SHA256 {
			res.CacheHits++
			nextCache.Entries[f.RelPath] = prev
			appendSummary(res, prev)
			continue
		}
		res.CacheMisses++
		src, readErr := os.ReadFile(f.AbsPath)
		if readErr != nil {
			continue
		}
		summary := extractFile(f, src)
		nextCache.Entries[f.RelPath] = summary
		appendSummary(res, summary)
	}

	_ = saveParseCache(cachePath, nextCache)
	return res, nil
}

func appendSummary(res *ExtractResult, s FileParseSummary) {
	res.LocalSymbols = append(res.LocalSymbols, s.LocalSymbols...)
	for k, names := range s.ScopeNames {
		res.ScopeNames[k] = append(res.ScopeNames[k], names...)
	}
	res.Functions = append(res.Functions, s.Functions...)
	res.Idioms = append(res.Idioms, s.Idioms...)
	res.Advisories = append(res.Advisories, s.Advisories...)
}

func sitterLangFor(lang string) *sitter.Language {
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
	default:
		return nil
	}
}

func extractFile(f FileScanEntry, src []byte) FileParseSummary {
	summary := FileParseSummary{
		Entry:      f,
		ScopeNames: map[string][]string{},
	}
	// Detect CLI flags & SQL column hints across source text as advisories.
	if f.Language == "python" {
		for _, m := range cliFlagRe.FindAllStringSubmatchIndex(string(src), -1) {
			name := string(src[m[2]:m[3]])
			summary.Advisories = append(summary.Advisories, AdvisoryItem{
				File:   f.RelPath,
				Name:   name,
				Reason: "cli_flag",
				Line:   lineAt(src, m[2]),
			})
		}
	}

	sl := sitterLangFor(f.Language)
	if sl == nil || f.ParserMode != "ast" {
		summary.Idioms = extractTokenOnlyIdioms(f, src)
		return summary
	}

	parser := sitter.NewParser()
	parser.SetLanguage(sl)
	tree, err := parser.ParseCtx(context.Background(), nil, src)
	if err != nil || tree == nil {
		summary.Idioms = extractTokenOnlyIdioms(f, src)
		return summary
	}
	defer tree.Close()

	root := tree.RootNode()
	scopeSet := map[string]map[string]bool{}
	addScopeName := func(scopeID, name string) {
		if scopeSet[scopeID] == nil {
			scopeSet[scopeID] = map[string]bool{}
		}
		scopeSet[scopeID][name] = true
	}

	switch f.Language {
	case "python":
		extractPython(f, src, root, &summary, addScopeName)
	case "typescript", "tsx", "javascript":
		extractTSJS(f, src, root, &summary, addScopeName)
	case "go":
		extractGo(f, src, root, &summary, addScopeName)
	case "rust":
		extractRust(f, src, root, &summary, addScopeName)
	}

	for scopeID, set := range scopeSet {
		names := make([]string, 0, len(set))
		for n := range set {
			names = append(names, n)
		}
		summary.ScopeNames[scopeID] = names
	}
	summary.Idioms = append(summary.Idioms, extractTokenOnlyIdioms(f, src)...)
	return summary
}

func extractTokenOnlyIdioms(f FileScanEntry, src []byte) []BoilerplateIdiom {
	var idioms []BoilerplateIdiom
	lines := strings.Split(string(src), "\n")
	offset := 0
	for idx, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "//") {
			offset += len(raw) + 1
			continue
		}
		if len(trimmed) >= 16 && (strings.Contains(trimmed, "err != nil") ||
			strings.Contains(trimmed, "return ") ||
			strings.Contains(trimmed, "logger.") ||
			strings.Contains(trimmed, "log.") ||
			strings.Contains(trimmed, "console.") ||
			strings.Contains(trimmed, "=") ||
			f.ParserMode == "token_only") {
			idioms = append(idioms, BoilerplateIdiom{
				File:       f.RelPath,
				Language:   f.Language,
				Kind:       "line_idiom",
				Normalized: normalizeIdiomLine(trimmed),
				StartByte:  offset,
				EndByte:    offset + len(raw),
				Line:       idx + 1,
			})
		}
		offset += len(raw) + 1
	}
	return idioms
}

func normalizeIdiomLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func lineAt(src []byte, bytePos int) int {
	if bytePos <= 0 {
		return 1
	}
	if bytePos > len(src) {
		bytePos = len(src)
	}
	return 1 + strings.Count(string(src[:bytePos]), "\n")
}

func extractPython(f FileScanEntry, src []byte, root *sitter.Node, summary *FileParseSummary, addScopeName func(string, string)) {
	walkAST(root, func(n *sitter.Node) bool {
		if n.Type() != "function_definition" {
			return true
		}
		nameNode := n.ChildByFieldName("name")
		if nameNode == nil {
			return true
		}
		fnName := nameNode.Content(src)
		exported := !strings.HasPrefix(fnName, "_") && fnName != "main"
		params := collectParams(n.ChildByFieldName("parameters"), src, "identifier", "default_parameter", "typed_parameter", "typed_default_parameter")
		summary.Functions = append(summary.Functions, FunctionSig{
			File:       f.RelPath,
			Language:   f.Language,
			Name:       fnName,
			IsExported: exported,
			Params:     params,
			StartByte:  int(n.StartByte()),
			EndByte:    int(n.EndByte()),
			Line:       int(n.StartPoint().Row) + 1,
		})
		if exported {
			summary.Advisories = append(summary.Advisories, AdvisoryItem{
				File:   f.RelPath,
				Name:   fnName,
				Reason: "exported_api",
				Line:   int(n.StartPoint().Row) + 1,
			})
		}
		scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
		locals := map[string]bool{}
		for _, p := range params {
			locals[p] = true
			addScopeName(scopeID, p)
		}
		body := n.ChildByFieldName("body")
		if body == nil {
			return false
		}
		// Collect assignment targets inside this function body.
		walkAST(body, func(c *sitter.Node) bool {
			if c.Type() == "function_definition" {
				return false
			}
			if c.Type() == "assignment" {
				left := c.ChildByFieldName("left")
				if left != nil && left.Type() == "identifier" {
					id := left.Content(src)
					locals[id] = true
					addScopeName(scopeID, id)
				}
			}
			return true
		})
		// Emit occurrences for declared locals/params, skipping attributes, keyword args, strings, comments.
		walkAST(body, func(c *sitter.Node) bool {
			if c.Type() == "function_definition" || c.Type() == "string" || c.Type() == "comment" {
				return false
			}
			if c.Type() != "identifier" {
				return true
			}
			id := c.Content(src)
			if !locals[id] {
				return true
			}
			parent := c.Parent()
			if parent != nil {
				pt := parent.Type()
				if pt == "attribute" && parent.ChildByFieldName("attribute") != nil && parent.ChildByFieldName("attribute").StartByte() == c.StartByte() {
					return true
				}
				if pt == "keyword_argument" && parent.ChildByFieldName("name") != nil && parent.ChildByFieldName("name").StartByte() == c.StartByte() {
					return true
				}
			}
			summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
				File:      f.RelPath,
				Language:  f.Language,
				ScopeID:   scopeID,
				Name:      id,
				Kind:      "local",
				StartByte: int(c.StartByte()),
				EndByte:   int(c.EndByte()),
				Line:      int(c.StartPoint().Row) + 1,
			})
			return true
		})
		return false
	})
}

func extractTSJS(f FileScanEntry, src []byte, root *sitter.Node, summary *FileParseSummary, addScopeName func(string, string)) {
	walkAST(root, func(n *sitter.Node) bool {
		t := n.Type()
		if t != "function_declaration" && t != "method_definition" && t != "arrow_function" {
			return true
		}
		fnName := "<anon>"
		if nameNode := n.ChildByFieldName("name"); nameNode != nil {
			fnName = nameNode.Content(src)
		}
		exported := n.Parent() != nil && n.Parent().Type() == "export_statement"
		params := collectTSParams(n.ChildByFieldName("parameters"), src)
		if fnName != "<anon>" {
			summary.Functions = append(summary.Functions, FunctionSig{
				File:       f.RelPath,
				Language:   f.Language,
				Name:       fnName,
				IsExported: exported,
				Params:     params,
				StartByte:  int(n.StartByte()),
				EndByte:    int(n.EndByte()),
				Line:       int(n.StartPoint().Row) + 1,
			})
			if exported {
				summary.Advisories = append(summary.Advisories, AdvisoryItem{
					File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
				})
			}
		}
		scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
		locals := map[string]bool{}
		for _, p := range params {
			locals[p] = true
			addScopeName(scopeID, p)
		}
		body := n.ChildByFieldName("body")
		if body == nil {
			return false
		}
		walkAST(body, func(c *sitter.Node) bool {
			if c.Type() == "function_declaration" || c.Type() == "arrow_function" {
				return false
			}
			if c.Type() == "variable_declarator" {
				if nameNode := c.ChildByFieldName("name"); nameNode != nil && nameNode.Type() == "identifier" {
					id := nameNode.Content(src)
					locals[id] = true
					addScopeName(scopeID, id)
				}
			}
			return true
		})
		walkAST(body, func(c *sitter.Node) bool {
			ct := c.Type()
			if ct == "function_declaration" || ct == "arrow_function" || ct == "string" || ct == "template_string" || ct == "comment" {
				return false
			}
			if ct != "identifier" {
				return true
			}
			id := c.Content(src)
			if !locals[id] {
				return true
			}
			parent := c.Parent()
			if parent != nil {
				pt := parent.Type()
				if pt == "member_expression" && parent.ChildByFieldName("property") != nil && parent.ChildByFieldName("property").StartByte() == c.StartByte() {
					return true
				}
				if pt == "shorthand_property_identifier" || pt == "property_identifier" || pt == "pair" {
					return true
				}
			}
			summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
				File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: id, Kind: "local",
				StartByte: int(c.StartByte()), EndByte: int(c.EndByte()), Line: int(c.StartPoint().Row) + 1,
			})
			return true
		})
		return false
	})
}

func extractGo(f FileScanEntry, src []byte, root *sitter.Node, summary *FileParseSummary, addScopeName func(string, string)) {
	walkAST(root, func(n *sitter.Node) bool {
		switch n.Type() {
		case "type_spec":
			if nameNode := n.ChildByFieldName("name"); nameNode != nil {
				name := nameNode.Content(src)
				if isUpperStart(name) {
					summary.Advisories = append(summary.Advisories, AdvisoryItem{
						File: f.RelPath, Name: name, Reason: "exported_api", Line: int(nameNode.StartPoint().Row) + 1,
					})
				}
			}
			return true
		case "field_declaration":
			if tagNode := n.ChildByFieldName("tag"); tagNode != nil {
				summary.Advisories = append(summary.Advisories, AdvisoryItem{
					File: f.RelPath, Name: tagNode.Content(src), Reason: "wire_schema", Line: int(tagNode.StartPoint().Row) + 1,
				})
			}
			return false
		case "function_declaration", "method_declaration":
			nameNode := n.ChildByFieldName("name")
			if nameNode == nil {
				return true
			}
			fnName := nameNode.Content(src)
			exported := isUpperStart(fnName)
			params := collectGoParams(n.ChildByFieldName("parameters"), src)
			summary.Functions = append(summary.Functions, FunctionSig{
				File: f.RelPath, Language: f.Language, Name: fnName, IsExported: exported, Params: params,
				StartByte: int(n.StartByte()), EndByte: int(n.EndByte()), Line: int(n.StartPoint().Row) + 1,
			})
			if exported {
				summary.Advisories = append(summary.Advisories, AdvisoryItem{
					File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
				})
			}
			scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
			locals := map[string]bool{}
			for _, p := range params {
				locals[p] = true
				addScopeName(scopeID, p)
			}
			body := n.ChildByFieldName("body")
			if body == nil {
				return false
			}
			walkAST(body, func(c *sitter.Node) bool {
				if c.Type() == "func_literal" {
					return false
				}
				if c.Type() == "short_var_declaration" {
					if left := c.ChildByFieldName("left"); left != nil {
						for i := 0; i < int(left.NamedChildCount()); i++ {
							ch := left.NamedChild(i)
							if ch.Type() == "identifier" {
								id := ch.Content(src)
								locals[id] = true
								addScopeName(scopeID, id)
							}
						}
					}
				}
				if c.Type() == "var_spec" {
					if nameN := c.ChildByFieldName("name"); nameN != nil {
						id := nameN.Content(src)
						locals[id] = true
						addScopeName(scopeID, id)
					}
				}
				return true
			})
			walkAST(body, func(c *sitter.Node) bool {
				ct := c.Type()
				if ct == "func_literal" || ct == "interpreted_string_literal" || ct == "raw_string_literal" || ct == "comment" {
					return false
				}
				if ct != "identifier" {
					return true
				}
				id := c.Content(src)
				if !locals[id] {
					return true
				}
				parent := c.Parent()
				if parent != nil && parent.Type() == "selector_expression" && parent.ChildByFieldName("field") != nil && parent.ChildByFieldName("field").StartByte() == c.StartByte() {
					return true
				}
				summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
					File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: id, Kind: "local",
					StartByte: int(c.StartByte()), EndByte: int(c.EndByte()), Line: int(c.StartPoint().Row) + 1,
				})
				return true
			})
			return false
		}
		return true
	})
}

func extractRust(f FileScanEntry, src []byte, root *sitter.Node, summary *FileParseSummary, addScopeName func(string, string)) {
	walkAST(root, func(n *sitter.Node) bool {
		if n.Type() != "function_item" {
			return true
		}
		nameNode := n.ChildByFieldName("name")
		if nameNode == nil {
			return true
		}
		fnName := nameNode.Content(src)
		exported := strings.HasPrefix(strings.TrimSpace(n.Content(src)), "pub")
		params := collectRustParams(n.ChildByFieldName("parameters"), src)
		summary.Functions = append(summary.Functions, FunctionSig{
			File: f.RelPath, Language: f.Language, Name: fnName, IsExported: exported, Params: params,
			StartByte: int(n.StartByte()), EndByte: int(n.EndByte()), Line: int(n.StartPoint().Row) + 1,
		})
		if exported {
			summary.Advisories = append(summary.Advisories, AdvisoryItem{
				File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
			})
		}
		scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
		locals := map[string]bool{}
		for _, p := range params {
			locals[p] = true
			addScopeName(scopeID, p)
		}
		body := n.ChildByFieldName("body")
		if body == nil {
			return false
		}
		walkAST(body, func(c *sitter.Node) bool {
			if c.Type() == "function_item" || c.Type() == "closure_expression" {
				return false
			}
			if c.Type() == "let_declaration" {
				if pat := c.ChildByFieldName("pattern"); pat != nil && pat.Type() == "identifier" {
					id := pat.Content(src)
					locals[id] = true
					addScopeName(scopeID, id)
				}
			}
			return true
		})
		walkAST(body, func(c *sitter.Node) bool {
			ct := c.Type()
			if ct == "function_item" || ct == "closure_expression" || ct == "string_literal" || ct == "line_comment" || ct == "block_comment" {
				return false
			}
			if ct != "identifier" {
				return true
			}
			id := c.Content(src)
			if !locals[id] {
				return true
			}
			parent := c.Parent()
			if parent != nil && parent.Type() == "field_expression" && parent.ChildByFieldName("field") != nil && parent.ChildByFieldName("field").StartByte() == c.StartByte() {
				return true
			}
			summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
				File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: id, Kind: "local",
				StartByte: int(c.StartByte()), EndByte: int(c.EndByte()), Line: int(c.StartPoint().Row) + 1,
			})
			return true
		})
		return false
	})
}

func walkAST(n *sitter.Node, fn func(*sitter.Node) bool) {
	if n == nil || !fn(n) {
		return
	}
	for i := 0; i < int(n.NamedChildCount()); i++ {
		walkAST(n.NamedChild(i), fn)
	}
}

func collectParams(paramsNode *sitter.Node, src []byte, simpleType string, wrappedTypes ...string) []string {
	if paramsNode == nil {
		return nil
	}
	wrapped := map[string]bool{}
	for _, w := range wrappedTypes {
		wrapped[w] = true
	}
	var out []string
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() == simpleType {
			out = append(out, ch.Content(src))
			continue
		}
		if wrapped[ch.Type()] {
			if nameN := ch.ChildByFieldName("name"); nameN != nil {
				out = append(out, nameN.Content(src))
			} else if ch.NamedChildCount() > 0 && ch.NamedChild(0).Type() == simpleType {
				out = append(out, ch.NamedChild(0).Content(src))
			}
		}
	}
	return out
}

func collectTSParams(paramsNode *sitter.Node, src []byte) []string {
	if paramsNode == nil {
		return nil
	}
	var out []string
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if pat := ch.ChildByFieldName("pattern"); pat != nil && pat.Type() == "identifier" {
			out = append(out, pat.Content(src))
		} else if ch.Type() == "identifier" {
			out = append(out, ch.Content(src))
		}
	}
	return out
}

func collectGoParams(paramsNode *sitter.Node, src []byte) []string {
	if paramsNode == nil {
		return nil
	}
	var out []string
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() != "parameter_declaration" {
			continue
		}
		for j := 0; j < int(ch.NamedChildCount())-1; j++ {
			idN := ch.NamedChild(j)
			if idN.Type() == "identifier" {
				out = append(out, idN.Content(src))
			}
		}
	}
	return out
}

func collectRustParams(paramsNode *sitter.Node, src []byte) []string {
	if paramsNode == nil {
		return nil
	}
	var out []string
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() != "parameter" {
			continue
		}
		if pat := ch.ChildByFieldName("pattern"); pat != nil && pat.Type() == "identifier" {
			out = append(out, pat.Content(src))
		}
	}
	return out
}

func isUpperStart(s string) bool {
	for _, r := range s {
		return unicode.IsUpper(r)
	}
	return false
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

// Unused helper guard for sqlColRe until deeper SQL literal extraction is wired in D2/D3.
var _ = sqlColRe
