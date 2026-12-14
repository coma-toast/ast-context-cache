package ngramopt

import (
	"fmt"
	"sort"
	"strings"
)

var defaultSynonymGroups = [][]string{
	{"cfg", "conf", "config", "configuration"},
	{"ctx", "context"},
	{"req", "request"},
	{"resp", "res", "response"},
	{"err", "error"},
	{"db", "conn", "database"},
	{"buf", "buffer"},
	{"idx", "index"},
	{"msg", "message"},
	{"val", "value"},
	{"opts", "options"},
	{"params", "parameters"},
}

// SelectCanonical picks the canonical identifier for a synonym family:
// explicit .ngram-opt.toml override > highest occurrence count > fewest BPE tokens > alphabetical.
func SelectCanonical(variants []VariantStat, cfg RepoOptConfig, tok Tokenizer) string {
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
		ci := tok.Count(sorted[i].Name)
		cj := tok.Count(sorted[j].Name)
		if ci != cj {
			return ci < cj
		}
		return sorted[i].Name < sorted[j].Name
	})
	return sorted[0].Name
}

// DetectClusters finds synonym_local, signature_drift, and boilerplate_idiom clusters.
func DetectClusters(res ExtractResult, cfg RepoOptConfig, tok Tokenizer, _ *AnalyticsContext) []CandidateCluster {
	var clusters []CandidateCluster

	// Build synonym lookup: member -> canonical group key.
	synGroups := map[string][]string{}
	addGroup := func(canonical string, members []string) {
		all := append([]string{canonical}, members...)
		for _, m := range all {
			synGroups[m] = all
		}
	}
	for _, grp := range defaultSynonymGroups {
		addGroup(grp[0], grp[1:])
	}
	for k, members := range cfg.Synonyms {
		addGroup(k, members)
	}
	for k, target := range cfg.Canonical {
		if _, ok := synGroups[k]; !ok {
			addGroup(target, []string{k})
		}
	}

	// Group local symbol occurrences by their synonym family.
	scopeSets := make(map[string]map[string]bool, len(res.ScopeNames))
	for scopeID, names := range res.ScopeNames {
		m := make(map[string]bool, len(names))
		for _, n := range names {
			m[n] = true
		}
		scopeSets[scopeID] = m
	}

	familyOccs := map[string][]SymbolOccurrence{}
	seenGroup := map[string]bool{}
	for _, occ := range res.LocalSymbols {
		grp, ok := synGroups[occ.Name]
		if !ok {
			continue
		}
		sorted := append([]string(nil), grp...)
		sort.Strings(sorted)
		gKey := strings.Join(sorted, "|")
		seenGroup[gKey] = true
		familyOccs[gKey] = append(familyOccs[gKey], occ)
	}

	groupKeys := make([]string, 0, len(seenGroup))
	for k := range seenGroup {
		groupKeys = append(groupKeys, k)
	}
	sort.Strings(groupKeys)

	for _, gKey := range groupKeys {
		occs := familyOccs[gKey]
		counts := map[string]int{}
		for _, occ := range occs {
			counts[occ.Name]++
		}
		variants := make([]VariantStat, 0, len(counts))
		for name, cnt := range counts {
			variants = append(variants, VariantStat{Name: name, Count: cnt})
		}
		canonical := SelectCanonical(variants, cfg, tok)
		if canonical == "" {
			continue
		}

		var edits []ByteEdit
		for _, occ := range occs {
			if occ.Name == canonical {
				continue
			}
			// Scope-collision guard: never rename into an identifier already declared in ScopeID.
			if scopeSet := scopeSets[occ.ScopeID]; scopeSet != nil && scopeSet[canonical] {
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
		if len(edits) == 0 {
			continue
		}
		clusters = append(clusters, CandidateCluster{
			ID:            fmt.Sprintf("syn_%s", canonical),
			Kind:          ClusterSynonymLocal,
			CanonicalName: canonical,
			Variants:      variants,
			Edits:         edits,
			Reason:        fmt.Sprintf("Unify %d local synonym occurrences to canonical %q", len(edits), canonical),
		})
	}

	// Detect boilerplate idioms by kind.
	idiomByKind := map[string]map[string]int{}
	for _, idm := range res.Idioms {
		if idiomByKind[idm.Kind] == nil {
			idiomByKind[idm.Kind] = map[string]int{}
		}
		idiomByKind[idm.Kind][idm.Normalized]++
	}
	for kind, counts := range idiomByKind {
		if len(counts) <= 1 {
			continue
		}
		var variants []VariantStat
		for norm, cnt := range counts {
			variants = append(variants, VariantStat{Name: norm, Count: cnt})
		}
		canonical := SelectCanonical(variants, cfg, tok)
		clusters = append(clusters, CandidateCluster{
			ID:            fmt.Sprintf("idiom_%s", kind),
			Kind:          ClusterBoilerplateIdiom,
			CanonicalName: canonical,
			Variants:      variants,
			Reason:        fmt.Sprintf("Standardize %s idiom variants toward %q", kind, canonical),
		})
	}

	return clusters
}
