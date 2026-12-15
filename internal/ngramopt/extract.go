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
	if opts.IncludeExported {
		cfg.AllowPublicRenames = true
	}
	files, skips, err := DiscoverFiles(repoRoot, cfg, opts)
	if err != nil {
		return nil, err
	}

	cachePath := parseCachePath(repoRoot, opts.CacheDir)
	cache := loadParseCache(cachePath)
	nextCache := parseCacheFile{Version: parseCacheVersion, Entries: make(map[string]FileParseSummary, len(files))}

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
	res.IdentRefs = append(res.IdentRefs, s.IdentRefs...)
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
		summary.Idioms = extractTokenOnlyIdioms(f, src, nil)
		return summary
	}

	parser := sitter.NewParser()
	parser.SetLanguage(sl)
	tree, err := parser.ParseCtx(context.Background(), nil, src)
	if err != nil || tree == nil {
		summary.Idioms = extractTokenOnlyIdioms(f, src, nil)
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
	summary.IdentRefs = collectIdentRefs(f, src, root)

	for scopeID, set := range scopeSet {
		names := make([]string, 0, len(set))
		for n := range set {
			names = append(names, n)
		}
		summary.ScopeNames[scopeID] = names
	}
	summary.Idioms = append(summary.Idioms, extractTokenOnlyIdioms(f, src, collectExcludedIdiomSpans(f.Language, root))...)
	return summary
}

func collectExcludedIdiomSpans(lang string, root *sitter.Node) []byteSpan {
	if root == nil {
		return nil
	}
	var spans []byteSpan
	walkAST(root, func(c *sitter.Node) bool {
		ct := c.Type()
		switch ct {
		case "string", "template_string", "regex",
			"interpreted_string_literal", "raw_string_literal", "rune_literal",
			"string_literal", "char_literal",
			"comment", "line_comment", "block_comment":
			spans = append(spans, byteSpan{start: int(c.StartByte()), end: int(c.EndByte())})
			return false
		}
		if lang == "go" && (ct == "var_declaration" || ct == "const_declaration" || ct == "struct_type") {
			spans = append(spans, byteSpan{start: int(c.StartByte()), end: int(c.EndByte())})
			return false
		}
		return true
	})
	return spans
}

func lineOverlapsExcluded(excluded []byteSpan, start, end int) bool {
	for _, sp := range excluded {
		if start < sp.end && sp.start < end {
			return true
		}
	}
	return false
}

func extractTokenOnlyIdioms(f FileScanEntry, src []byte, excluded []byteSpan) []BoilerplateIdiom {
	var idioms []BoilerplateIdiom
	lines := strings.Split(string(src), "\n")
	offset := 0
	for idx, raw := range lines {
		wsLen := len(raw) - len(strings.TrimLeft(raw, " \t"))
		leadingWS := raw[:wsLen]
		rawLine := strings.TrimRight(raw[wsLen:], "\r")
		startByte := offset + wsLen
		endByte := startByte + len(rawLine)
		trimmed := strings.TrimSpace(rawLine)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "//") ||
			lineOverlapsExcluded(excluded, startByte, endByte) {
			offset += len(raw) + 1
			continue
		}
		if (len(trimmed) >= 10 && (strings.Contains(trimmed, "err != nil") || strings.Contains(trimmed, "err!=nil"))) ||
			(len(trimmed) >= 16 && (strings.Contains(trimmed, "return ") ||
				strings.Contains(trimmed, "logger.") ||
				strings.Contains(trimmed, "log.") ||
				strings.Contains(trimmed, "console.") ||
				strings.Contains(trimmed, "=") ||
				f.ParserMode == "token_only")) {
			idioms = append(idioms, BoilerplateIdiom{
				File:       f.RelPath,
				Language:   f.Language,
				Kind:       "line_idiom",
				Normalized: normalizeIdiomLine(trimmed),
				RawLine:    rawLine,
				LeadingWS:  leadingWS,
				StartByte:  startByte,
				EndByte:    endByte,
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
		isMethod := hasAncestorType(n, "class_definition")
		paramInfos := collectParams(n.ChildByFieldName("parameters"), src, "identifier", "default_parameter", "typed_parameter", "typed_default_parameter")
		params := paramNames(paramInfos)
		summary.Functions = append(summary.Functions, FunctionSig{
			File:          f.RelPath,
			Language:      f.Language,
			Name:          fnName,
			IsExported:    exported,
			IsMethod:      isMethod,
			Params:        params,
			NameStartByte: int(nameNode.StartByte()),
			NameEndByte:   int(nameNode.EndByte()),
			StartByte:     int(n.StartByte()),
			EndByte:       int(n.EndByte()),
			Line:          int(n.StartPoint().Row) + 1,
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
		for _, p := range paramInfos {
			locals[p.name] = true
			addScopeName(scopeID, p.name)
			if !exported && p.node != nil {
				summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
					File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: p.name, Kind: "param",
					StartByte: int(p.node.StartByte()), EndByte: int(p.node.EndByte()), Line: int(p.node.StartPoint().Row) + 1,
				})
			}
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
		nameStart, nameEnd := 0, 0
		if nameNode := n.ChildByFieldName("name"); nameNode != nil {
			fnName = nameNode.Content(src)
			nameStart = int(nameNode.StartByte())
			nameEnd = int(nameNode.EndByte())
		}
		exported := n.Parent() != nil && n.Parent().Type() == "export_statement"
		isMethod := t == "method_definition" || hasAncestorType(n, "class_declaration")
		paramInfos := collectTSParams(n.ChildByFieldName("parameters"), src)
		params := paramNames(paramInfos)
		if fnName != "<anon>" {
			summary.Functions = append(summary.Functions, FunctionSig{
				File:          f.RelPath,
				Language:      f.Language,
				Name:          fnName,
				IsExported:    exported,
				IsMethod:      isMethod,
				Params:        params,
				NameStartByte: nameStart,
				NameEndByte:   nameEnd,
				StartByte:     int(n.StartByte()),
				EndByte:       int(n.EndByte()),
				Line:          int(n.StartPoint().Row) + 1,
			})
			if exported {
				summary.Advisories = append(summary.Advisories, AdvisoryItem{
					File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
				})
			}
		}
		body := n.ChildByFieldName("body")
		shorthandUsed := map[string]bool{}
		if body != nil {
			walkAST(body, func(c *sitter.Node) bool {
				ct := c.Type()
				if ct == "shorthand_property_identifier" || ct == "shorthand_property_identifier_pattern" {
					shorthandUsed[c.Content(src)] = true
				}
				return true
			})
		}
		scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
		locals := map[string]bool{}
		for _, p := range paramInfos {
			if shorthandUsed[p.name] {
				addScopeName(scopeID, p.name)
				continue
			}
			locals[p.name] = true
			addScopeName(scopeID, p.name)
			if p.node != nil {
				summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
					File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: p.name, Kind: "param",
					StartByte: int(p.node.StartByte()), EndByte: int(p.node.EndByte()), Line: int(p.node.StartPoint().Row) + 1,
				})
			}
		}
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
					addScopeName(scopeID, id)
					if !shorthandUsed[id] {
						locals[id] = true
					}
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
	pkgName := ""
	walkAST(root, func(n *sitter.Node) bool {
		switch n.Type() {
		case "package_clause":
			if pkgN := n.NamedChild(0); pkgN != nil {
				pkgName = pkgN.Content(src)
			}
			return false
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
			isMethod := n.Type() == "method_declaration"
			paramInfos := collectGoParams(n.ChildByFieldName("parameters"), src)
			params := paramNames(paramInfos)
			summary.Functions = append(summary.Functions, FunctionSig{
				File: f.RelPath, Language: f.Language, Package: pkgName, Name: fnName, IsExported: exported, IsMethod: isMethod, Params: params,
				NameStartByte: int(nameNode.StartByte()), NameEndByte: int(nameNode.EndByte()),
				StartByte: int(n.StartByte()), EndByte: int(n.EndByte()), Line: int(n.StartPoint().Row) + 1,
			})
			if exported {
				summary.Advisories = append(summary.Advisories, AdvisoryItem{
					File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
				})
			}
			scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
			locals := map[string]bool{}
			for _, p := range paramInfos {
				locals[p.name] = true
				addScopeName(scopeID, p.name)
				if p.node != nil {
					summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
						File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: p.name, Kind: "param",
						StartByte: int(p.node.StartByte()), EndByte: int(p.node.EndByte()), Line: int(p.node.StartPoint().Row) + 1,
					})
				}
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
		isMethod := hasAncestorType(n, "impl_item") || hasAncestorType(n, "trait_item")
		paramInfos := collectRustParams(n.ChildByFieldName("parameters"), src)
		params := paramNames(paramInfos)
		summary.Functions = append(summary.Functions, FunctionSig{
			File: f.RelPath, Language: f.Language, Name: fnName, IsExported: exported, IsMethod: isMethod, Params: params,
			NameStartByte: int(nameNode.StartByte()), NameEndByte: int(nameNode.EndByte()),
			StartByte: int(n.StartByte()), EndByte: int(n.EndByte()), Line: int(n.StartPoint().Row) + 1,
		})
		if exported {
			summary.Advisories = append(summary.Advisories, AdvisoryItem{
				File: f.RelPath, Name: fnName, Reason: "exported_api", Line: int(n.StartPoint().Row) + 1,
			})
		}
		scopeID := f.RelPath + ":" + fnName + ":" + itoa(int(n.StartByte()))
		locals := map[string]bool{}
		for _, p := range paramInfos {
			locals[p.name] = true
			addScopeName(scopeID, p.name)
			if p.node != nil {
				summary.LocalSymbols = append(summary.LocalSymbols, SymbolOccurrence{
					File: f.RelPath, Language: f.Language, ScopeID: scopeID, Name: p.name, Kind: "param",
					StartByte: int(p.node.StartByte()), EndByte: int(p.node.EndByte()), Line: int(p.node.StartPoint().Row) + 1,
				})
			}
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

type paramInfo struct {
	name string
	node *sitter.Node
}

func paramNames(infos []paramInfo) []string {
	if len(infos) == 0 {
		return nil
	}
	out := make([]string, len(infos))
	for i, p := range infos {
		out[i] = p.name
	}
	return out
}

func collectParams(paramsNode *sitter.Node, src []byte, simpleType string, wrappedTypes ...string) []paramInfo {
	if paramsNode == nil {
		return nil
	}
	wrapped := map[string]bool{}
	for _, w := range wrappedTypes {
		wrapped[w] = true
	}
	var out []paramInfo
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() == simpleType {
			out = append(out, paramInfo{name: ch.Content(src), node: ch})
			continue
		}
		if wrapped[ch.Type()] {
			if nameN := ch.ChildByFieldName("name"); nameN != nil {
				out = append(out, paramInfo{name: nameN.Content(src), node: nameN})
			} else if ch.NamedChildCount() > 0 && ch.NamedChild(0).Type() == simpleType {
				n0 := ch.NamedChild(0)
				out = append(out, paramInfo{name: n0.Content(src), node: n0})
			}
		}
	}
	return out
}

func collectTSParams(paramsNode *sitter.Node, src []byte) []paramInfo {
	if paramsNode == nil {
		return nil
	}
	var out []paramInfo
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if pat := ch.ChildByFieldName("pattern"); pat != nil && pat.Type() == "identifier" {
			out = append(out, paramInfo{name: pat.Content(src), node: pat})
		} else if ch.Type() == "identifier" {
			out = append(out, paramInfo{name: ch.Content(src), node: ch})
		}
	}
	return out
}

func collectGoParams(paramsNode *sitter.Node, src []byte) []paramInfo {
	if paramsNode == nil {
		return nil
	}
	var out []paramInfo
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() != "parameter_declaration" {
			continue
		}
		for j := 0; j < int(ch.NamedChildCount())-1; j++ {
			idN := ch.NamedChild(j)
			if idN.Type() == "identifier" {
				out = append(out, paramInfo{name: idN.Content(src), node: idN})
			}
		}
	}
	return out
}

func collectRustParams(paramsNode *sitter.Node, src []byte) []paramInfo {
	if paramsNode == nil {
		return nil
	}
	var out []paramInfo
	for i := 0; i < int(paramsNode.NamedChildCount()); i++ {
		ch := paramsNode.NamedChild(i)
		if ch.Type() != "parameter" {
			continue
		}
		if pat := ch.ChildByFieldName("pattern"); pat != nil && pat.Type() == "identifier" {
			out = append(out, paramInfo{name: pat.Content(src), node: pat})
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

func hasAncestorType(n *sitter.Node, nodeType string) bool {
	for p := n.Parent(); p != nil; p = p.Parent() {
		if p.Type() == nodeType {
			return true
		}
	}
	return false
}

func collectIdentRefs(f FileScanEntry, src []byte, root *sitter.Node) []IdentRef {
	var refs []IdentRef
	walkAST(root, func(c *sitter.Node) bool {
		ct := c.Type()
		switch ct {
		case "string", "template_string", "regex",
			"interpreted_string_literal", "raw_string_literal", "rune_literal",
			"string_literal", "char_literal",
			"comment", "line_comment", "block_comment":
			return false
		}
		if ct == "field_identifier" && f.Language == "go" {
			parent := c.Parent()
			if parent != nil && parent.Type() == "selector_expression" && sameNode(parent.ChildByFieldName("field"), c) {
				if op := parent.ChildByFieldName("operand"); op != nil && op.Type() == "identifier" {
					name := c.Content(src)
					if len(name) >= 2 {
						refs = append(refs, IdentRef{
							File:      f.RelPath,
							Language:  f.Language,
							Qualifier: op.Content(src),
							Name:      name,
							StartByte: int(c.StartByte()),
							EndByte:   int(c.EndByte()),
							Line:      int(c.StartPoint().Row) + 1,
						})
					}
				}
			}
			return true
		}
		if ct != "identifier" {
			return true
		}
		parent := c.Parent()
		inImport := false
		if parent != nil {
			pt := parent.Type()
			switch f.Language {
			case "python":
				if pt == "keyword_argument" && sameNode(parent.ChildByFieldName("name"), c) {
					return true
				}
				if pt == "attribute" && sameNode(parent.ChildByFieldName("attribute"), c) {
					return true
				}
				if pt == "aliased_import" && sameNode(parent.ChildByFieldName("alias"), c) {
					return true
				}
				inImport = hasAncestorType(c, "import_statement") || hasAncestorType(c, "import_from_statement")
			case "typescript", "tsx", "javascript":
				if (pt == "pair" && sameNode(parent.ChildByFieldName("key"), c)) ||
					pt == "shorthand_property_identifier" || pt == "property_identifier" {
					return true
				}
				if pt == "member_expression" && sameNode(parent.ChildByFieldName("property"), c) {
					return true
				}
				if pt == "import_specifier" && sameNode(parent.ChildByFieldName("alias"), c) {
					return true
				}
				inImport = hasAncestorType(c, "import_statement")
			case "go":
				if pt == "import_spec" || pt == "field_declaration" || pt == "type_spec" {
					return true
				}
				if pt == "selector_expression" && sameNode(parent.ChildByFieldName("field"), c) {
					return true
				}
				if pt == "keyed_element" && parent.NamedChildCount() > 0 && sameNode(parent.NamedChild(0), c) {
					return true
				}
			case "rust":
				if pt == "field_declaration" || pt == "struct_pattern" {
					return true
				}
				if pt == "field_expression" && sameNode(parent.ChildByFieldName("field"), c) {
					return true
				}
				if pt == "use_as_clause" && sameNode(parent.ChildByFieldName("alias"), c) {
					return true
				}
				inImport = hasAncestorType(c, "use_declaration")
			}
		}
		name := c.Content(src)
		if len(name) < 2 {
			return true
		}
		refs = append(refs, IdentRef{
			File:      f.RelPath,
			Language:  f.Language,
			Name:      name,
			StartByte: int(c.StartByte()),
			EndByte:   int(c.EndByte()),
			Line:      int(c.StartPoint().Row) + 1,
			IsImport:  inImport,
		})
		return true
	})
	return refs
}

func sameNode(a, b *sitter.Node) bool {
	return a != nil && b != nil && a.StartByte() == b.StartByte() && a.EndByte() == b.EndByte()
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
