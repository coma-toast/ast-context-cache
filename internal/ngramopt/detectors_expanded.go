package ngramopt

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
)

type byteSpan struct {
	start int
	end   int
}

var verbFamilies = [][]string{
	{"get", "fetch", "load", "read", "retrieve"},
	{"create", "make", "build", "new"},
	{"update", "set", "modify"},
	{"delete", "remove", "drop"},
	{"check", "verify", "validate"},
	{"parse", "decode", "unmarshal"},
	{"format", "encode", "marshal", "serialize"},
	{"find", "lookup", "search"},
}

var multiWordStemAliases = map[string]string{
	"usr":  "user",
	"tok":  "token",
	"mgr":  "manager",
	"svc":  "service",
	"idx":  "index",
	"cnt":  "count",
	"num":  "number",
	"len":  "length",
	"pos":  "position",
	"buf":  "buffer",
	"str":  "string",
	"dir":  "directory",
	"repo": "repository",
	"val":  "value",
	"err":  "error",
	"req":  "request",
	"resp": "response",
	"cfg":  "config",
	"ctx":  "context",
}

func styleFamily(lang string) string {
	switch lang {
	case "python", "rust":
		return "snake"
	default:
		return "camel"
	}
}

func isStyleMatch(name, family string) bool {
	if family == "snake" {
		return strings.Contains(name, "_") && name == strings.ToLower(name)
	}
	return !strings.Contains(name, "_")
}

func selectCanonicalForFamily(variants []VariantStat, cfg RepoOptConfig, tok Tokenizer, family string) string {
	for _, v := range variants {
		if override, ok := cfg.Canonical[v.Name]; ok && strings.TrimSpace(override) != "" {
			return strings.TrimSpace(override)
		}
	}
	if len(variants) == 0 {
		return ""
	}
	sorted := append([]VariantStat(nil), variants...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Count != sorted[j].Count {
			return sorted[i].Count > sorted[j].Count
		}
		mi := isStyleMatch(sorted[i].Name, family)
		mj := isStyleMatch(sorted[j].Name, family)
		if mi != mj {
			return mi
		}
		ci := tok.Count(sorted[i].Name)
		cj := tok.Count(sorted[j].Name)
		if ci != cj {
			return ci < cj
		}
		return sorted[i].Name < sorted[j].Name
	})
	return sorted[0].Name
}

func markUsedSpans(used map[string][]byteSpan, edits []ByteEdit) {
	for _, ed := range edits {
		used[ed.File] = append(used[ed.File], byteSpan{start: ed.StartByte, end: ed.EndByte})
	}
}

func overlapsUsed(used map[string][]byteSpan, file string, start, end int) bool {
	for _, sp := range used[file] {
		if start < sp.end && sp.start < end {
			return true
		}
	}
	return false
}

func dedupeNonOverlappingEdits(edits []ByteEdit) []ByteEdit {
	if len(edits) <= 1 {
		return edits
	}
	sorted := append([]ByteEdit(nil), edits...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].File != sorted[j].File {
			return sorted[i].File < sorted[j].File
		}
		if sorted[i].StartByte != sorted[j].StartByte {
			return sorted[i].StartByte < sorted[j].StartByte
		}
		return sorted[i].EndByte < sorted[j].EndByte
	})
	out := make([]ByteEdit, 0, len(sorted))
	for _, ed := range sorted {
		if ed.StartByte >= ed.EndByte {
			continue
		}
		if len(out) > 0 {
			prev := out[len(out)-1]
			if prev.File == ed.File && ed.StartByte < prev.EndByte {
				continue
			}
		}
		out = append(out, ed)
	}
	return out
}

func splitIdentWords(name string) []string {
	var words []string
	var cur []rune
	runes := []rune(name)
	flush := func() {
		if len(cur) > 0 {
			words = append(words, strings.ToLower(string(cur)))
			cur = cur[:0]
		}
	}
	for i, r := range runes {
		if r == '_' || r == '-' {
			flush()
			continue
		}
		if i > 0 && unicode.IsUpper(r) {
			prev := runes[i-1]
			nextLower := i+1 < len(runes) && unicode.IsLower(runes[i+1])
			if unicode.IsLower(prev) || unicode.IsDigit(prev) || (unicode.IsUpper(prev) && nextLower) {
				flush()
			}
		}
		cur = append(cur, r)
	}
	flush()
	return words
}

func namingDriftStemKey(name string) string {
	words := splitIdentWords(name)
	if len(words) == 0 {
		return ""
	}
	if len(words) == 1 {
		// Single-word casing drift only (e.g., UserID vs userid -> skip short names).
		return ""
	}
	norm := make([]string, len(words))
	for i, w := range words {
		if rep, ok := multiWordStemAliases[w]; ok {
			norm[i] = rep
		} else {
			norm[i] = w
		}
	}
	return strings.Join(norm, "")
}

func detectNamingDrift(res ExtractResult, cfg RepoOptConfig, tok Tokenizer, scopeSets map[string]map[string]bool, used map[string][]byteSpan) []CandidateCluster {
	byGroup := map[string][]SymbolOccurrence{}
	for _, occ := range res.LocalSymbols {
		if len(occ.Name) < 3 {
			continue
		}
		if overlapsUsed(used, occ.File, occ.StartByte, occ.EndByte) {
			continue
		}
		stem := namingDriftStemKey(occ.Name)
		if stem == "" {
			continue
		}
		fam := styleFamily(occ.Language)
		gKey := fam + ":" + stem
		byGroup[gKey] = append(byGroup[gKey], occ)
	}

	keys := make([]string, 0, len(byGroup))
	for k := range byGroup {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var out []CandidateCluster
	for _, gKey := range keys {
		occs := byGroup[gKey]
		counts := map[string]int{}
		for _, occ := range occs {
			counts[occ.Name]++
		}
		if len(counts) <= 1 {
			continue
		}
		variants := make([]VariantStat, 0, len(counts))
		for name, cnt := range counts {
			variants = append(variants, VariantStat{Name: name, Count: cnt})
		}
		parts := strings.SplitN(gKey, ":", 2)
		canonical := selectCanonicalForFamily(variants, cfg, tok, parts[0])
		if canonical == "" {
			continue
		}
		var edits []ByteEdit
		for _, occ := range occs {
			if occ.Name == canonical {
				continue
			}
			if scopeSet := scopeSets[occ.ScopeID]; scopeSet != nil && scopeSet[canonical] {
				continue
			}
			if overlapsUsed(used, occ.File, occ.StartByte, occ.EndByte) {
				continue
			}
			edits = append(edits, ByteEdit{
				File:      occ.File,
				StartByte: occ.StartByte,
				EndByte:   occ.EndByte,
				OldText:   occ.Name,
				NewText:   canonical,
				Line:      occ.Line,
			})
		}
		edits = dedupeNonOverlappingEdits(edits)
		if len(edits) == 0 {
			continue
		}
		markUsedSpans(used, edits)
		out = append(out, CandidateCluster{
			ID:            fmt.Sprintf("naming_%s_%s", parts[0], parts[1]),
			Kind:          ClusterNamingDrift,
			CanonicalName: canonical,
			Variants:      variants,
			Edits:         edits,
			Reason:        fmt.Sprintf("Unify %d naming/casing drift occurrences to canonical %q", len(edits), canonical),
		})
	}
	return out
}

func parseLeadingVerb(fnName string) (leadUnderscores, origVerb, verbLower, rest string, familyKey string, ok bool) {
	verbLookup := map[string]string{}
	for _, fam := range verbFamilies {
		fk := strings.Join(fam, "|")
		for _, v := range fam {
			verbLookup[v] = fk
		}
	}

	idx := 0
	for idx < len(fnName) && fnName[idx] == '_' {
		idx++
	}
	leadUnderscores = fnName[:idx]
	body := fnName[idx:]
	if body == "" {
		return "", "", "", "", "", false
	}
	words := splitIdentWords(body)
	if len(words) < 2 {
		return "", "", "", "", "", false
	}
	verbLower = words[0]
	fk, found := verbLookup[verbLower]
	if !found || len(body) <= len(verbLower) {
		return "", "", "", "", "", false
	}
	origVerb = body[:len(verbLower)]
	rest = body[len(verbLower):]
	if rest == "" || rest == "_" {
		return "", "", "", "", "", false
	}
	return leadUnderscores, origVerb, verbLower, rest, fk, true
}

func buildVerbRenamedName(leadUnderscores, origVerb, canonicalVerb, rest string) string {
	v := canonicalVerb
	if origVerb != "" {
		first := rune(origVerb[0])
		if unicode.IsUpper(first) && len(v) > 0 {
			r := []rune(v)
			r[0] = unicode.ToUpper(r[0])
			v = string(r)
		}
	}
	return leadUnderscores + v + rest
}

func detectSignatureDrift(res ExtractResult, cfg RepoOptConfig, tok Tokenizer, used map[string][]byteSpan) []CandidateCluster {
	allFuncNamesByLang := map[string]map[string]bool{}
	funcExportStateByLang := map[string]map[string]bool{}
	for _, fn := range res.Functions {
		if allFuncNamesByLang[fn.Language] == nil {
			allFuncNamesByLang[fn.Language] = map[string]bool{}
		}
		allFuncNamesByLang[fn.Language][fn.Name] = true
		if fn.IsExported {
			if funcExportStateByLang[fn.Language] == nil {
				funcExportStateByLang[fn.Language] = map[string]bool{}
			}
			funcExportStateByLang[fn.Language][fn.Name] = true
		}
	}

	allLocalNamesByLang := map[string]map[string]bool{}
	for _, occ := range res.LocalSymbols {
		if allLocalNamesByLang[occ.Language] == nil {
			allLocalNamesByLang[occ.Language] = map[string]bool{}
		}
		allLocalNamesByLang[occ.Language][occ.Name] = true
	}

	advisoryProtected := map[string]bool{}
	for _, adv := range res.Advisories {
		if adv.Reason != "exported_api" {
			advisoryProtected[adv.File+":"+adv.Name] = true
		}
	}

	type sigCandidate struct {
		fn        FunctionSig
		lead      string
		origVerb  string
		verbLower string
		rest      string
	}
	groups := map[string][]sigCandidate{}
	for _, fn := range res.Functions {
		if fn.IsMethod || fn.NameStartByte <= 0 || fn.NameEndByte <= fn.NameStartByte {
			continue
		}
		if fn.IsExported && !cfg.AllowPublicRenames {
			continue
		}
		if !cfg.AllowPublicRenames && funcExportStateByLang[fn.Language] != nil && funcExportStateByLang[fn.Language][fn.Name] {
			continue
		}
		lead, origVerb, verbLower, rest, fk, ok := parseLeadingVerb(fn.Name)
		if !ok {
			continue
		}
		gKey := styleFamily(fn.Language) + ":" + fk
		groups[gKey] = append(groups[gKey], sigCandidate{
			fn: fn, lead: lead, origVerb: origVerb, verbLower: verbLower, rest: rest,
		})
	}

	keys := make([]string, 0, len(groups))
	for k := range groups {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	refsByLangName := map[string][]IdentRef{}
	for _, r := range res.IdentRefs {
		k := r.Language + ":" + r.Name
		refsByLangName[k] = append(refsByLangName[k], r)
	}

	var out []CandidateCluster
	for _, gKey := range keys {
		cands := groups[gKey]
		verbCounts := map[string]int{}
		for _, c := range cands {
			verbCounts[c.verbLower]++
		}
		if len(verbCounts) <= 1 {
			continue
		}
		variants := make([]VariantStat, 0, len(verbCounts))
		for v, cnt := range verbCounts {
			variants = append(variants, VariantStat{Name: v, Count: cnt})
		}
		canonicalVerb := SelectCanonical(variants, cfg, tok)
		if canonicalVerb == "" {
			continue
		}

		// Track target names within each language/scope to avoid introducing collisions.
		plannedByLang := map[string]map[string]bool{}
		var edits []ByteEdit
		includesExported := false

		// Group candidate declarations by (language, fn.Name) so multi-file/overload matches stay consistent.
		type renameTarget struct {
			lang      string
			oldName   string
			newName   string
			exported  bool
			decls     []FunctionSig
		}
		byTargetKey := map[string]*renameTarget{}
		for _, c := range cands {
			newName := buildVerbRenamedName(c.lead, c.origVerb, canonicalVerb, c.rest)
			if newName == c.fn.Name {
				continue
			}
			tk := c.fn.Language + ":" + c.fn.Name
			rt := byTargetKey[tk]
			if rt == nil {
				rt = &renameTarget{lang: c.fn.Language, oldName: c.fn.Name, newName: newName}
				byTargetKey[tk] = rt
			}
			rt.decls = append(rt.decls, c.fn)
			if c.fn.IsExported {
				rt.exported = true
			}
		}

		tKeys := make([]string, 0, len(byTargetKey))
		for k := range byTargetKey {
			tKeys = append(tKeys, k)
		}
		sort.Strings(tKeys)

		for _, tk := range tKeys {
			rt := byTargetKey[tk]
			if allFuncNamesByLang[rt.lang] != nil && allFuncNamesByLang[rt.lang][rt.newName] {
				continue
			}
			if plannedByLang[rt.lang] != nil && plannedByLang[rt.lang][rt.newName] {
				continue
			}
			if allLocalNamesByLang[rt.lang] != nil && (allLocalNamesByLang[rt.lang][rt.oldName] || allLocalNamesByLang[rt.lang][rt.newName]) {
				continue
			}

			var candidateEdits []ByteEdit
			blocked := false
			for _, fn := range rt.decls {
				if advisoryProtected[fn.File+":"+fn.Name] {
					blocked = true
					break
				}
				if overlapsUsed(used, fn.File, fn.NameStartByte, fn.NameEndByte) {
					blocked = true
					break
				}
				candidateEdits = append(candidateEdits, ByteEdit{
					File:      fn.File,
					StartByte: fn.NameStartByte,
					EndByte:   fn.NameEndByte,
					OldText:   fn.Name,
					NewText:   rt.newName,
					Line:      fn.Line,
				})
			}
			if blocked {
				continue
			}

			refs := refsByLangName[tk]
			for _, ref := range refs {
				if !refMatchesFunctions(ref, rt.decls, cfg.AllowPublicRenames) {
					continue
				}
				if overlapsUsed(used, ref.File, ref.StartByte, ref.EndByte) {
					continue
				}
				candidateEdits = append(candidateEdits, ByteEdit{
					File:      ref.File,
					StartByte: ref.StartByte,
					EndByte:   ref.EndByte,
					OldText:   ref.Name,
					NewText:   rt.newName,
					Line:      ref.Line,
				})
			}

			candidateEdits = dedupeNonOverlappingEdits(candidateEdits)
			if len(candidateEdits) == 0 {
				continue
			}
			if plannedByLang[rt.lang] == nil {
				plannedByLang[rt.lang] = map[string]bool{}
			}
			plannedByLang[rt.lang][rt.newName] = true
			if rt.exported {
				includesExported = true
			}
			edits = append(edits, candidateEdits...)
		}

		edits = dedupeNonOverlappingEdits(edits)
		if len(edits) == 0 {
			continue
		}
		markUsedSpans(used, edits)
		parts := strings.SplitN(gKey, ":", 2)
		out = append(out, CandidateCluster{
			ID:               fmt.Sprintf("sig_verb_%s_%s", parts[0], canonicalVerb),
			Kind:             ClusterSignatureDrift,
			CanonicalName:    canonicalVerb,
			Variants:         variants,
			Edits:            edits,
			IncludesExported: includesExported,
			Reason:           fmt.Sprintf("Standardize verb prefix to %q across %d declarations/call-sites", canonicalVerb, len(edits)),
		})
	}
	return out
}

func refMatchesFunctions(ref IdentRef, decls []FunctionSig, allowPublic bool) bool {
	for _, fn := range decls {
		if ref.File == fn.File && ref.Qualifier == "" {
			return true
		}
		if ref.Language == "go" {
			if ref.Qualifier == "" && filepath.Dir(ref.File) == filepath.Dir(fn.File) {
				return true
			}
			if allowPublic && fn.IsExported && ref.Qualifier != "" {
				if (fn.Package != "" && ref.Qualifier == fn.Package) ||
					(filepath.Dir(fn.File) != "." && filepath.Base(filepath.Dir(fn.File)) == ref.Qualifier) {
					return true
				}
			}
			continue
		}
		if allowPublic && fn.IsExported && ref.Qualifier == "" {
			return true
		}
	}
	return false
}

func idiomEquivKey(lang, rawLine string) string {
	trimmed := strings.TrimSpace(rawLine)
	if trimmed == "" || strings.ContainsAny(trimmed, "\"'`") {
		return ""
	}
	var b strings.Builder
	b.Grow(len(trimmed) + len(lang) + 1)
	b.WriteString(lang)
	b.WriteByte(':')
	// Normalize inter-token punctuation spacing without merging adjacent identifiers.
	for i := 0; i < len(trimmed); i++ {
		ch := trimmed[i]
		if ch == ' ' || ch == '\t' {
			var prev, next byte
			if b.Len() > len(lang)+1 {
				prev = b.String()[b.Len()-1]
			}
			for i+1 < len(trimmed) && (trimmed[i+1] == ' ' || trimmed[i+1] == '\t') {
				i++
			}
			if i+1 < len(trimmed) {
				next = trimmed[i+1]
			}
			if isIdentByte(prev) && isIdentByte(next) {
				b.WriteByte(' ')
			}
			continue
		}
		b.WriteByte(ch)
	}
	return b.String()
}

func isIdentByte(ch byte) bool {
	return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'
}

func detectBoilerplateIdioms(res ExtractResult, cfg RepoOptConfig, tok Tokenizer, used map[string][]byteSpan) []CandidateCluster {
	byEquiv := map[string][]BoilerplateIdiom{}
	for _, idm := range res.Idioms {
		if idm.Language == "text" || idm.RawLine == "" || idm.StartByte >= idm.EndByte {
			continue
		}
		if overlapsUsed(used, idm.File, idm.StartByte, idm.EndByte) {
			continue
		}
		ek := idiomEquivKey(idm.Language, idm.RawLine)
		if ek == "" {
			continue
		}
		byEquiv[ek] = append(byEquiv[ek], idm)
	}

	keys := make([]string, 0, len(byEquiv))
	for k := range byEquiv {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var out []CandidateCluster
	idx := 0
	for _, ek := range keys {
		items := byEquiv[ek]
		counts := map[string]int{}
		for _, it := range items {
			counts[it.RawLine]++
		}
		if len(counts) <= 1 {
			continue
		}
		variants := make([]VariantStat, 0, len(counts))
		for raw, cnt := range counts {
			variants = append(variants, VariantStat{Name: raw, Count: cnt})
		}
		canonical := SelectCanonical(variants, cfg, tok)
		if canonical == "" {
			continue
		}
		var edits []ByteEdit
		for _, it := range items {
			if it.RawLine == canonical {
				continue
			}
			if overlapsUsed(used, it.File, it.StartByte, it.EndByte) {
				continue
			}
			edits = append(edits, ByteEdit{
				File:      it.File,
				StartByte: it.StartByte,
				EndByte:   it.EndByte,
				OldText:   it.RawLine,
				NewText:   canonical,
				Line:      it.Line,
			})
		}
		edits = dedupeNonOverlappingEdits(edits)
		if len(edits) == 0 {
			continue
		}
		markUsedSpans(used, edits)
		idx++
		out = append(out, CandidateCluster{
			ID:            fmt.Sprintf("idiom_fmt_%d", idx),
			Kind:          ClusterBoilerplateIdiom,
			CanonicalName: canonical,
			Variants:      variants,
			Edits:         edits,
			Reason:        fmt.Sprintf("Standardize %d repeated boilerplate formatting occurrences to %q", len(edits), canonical),
		})
	}
	return out
}
