package codec

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

// ConceptAlphabet selects the rune encoding scheme used by ConceptBook.
type ConceptAlphabet string

const (
	ConceptAlphabetGreekOpaque   ConceptAlphabet = "greek_opaque"
	ConceptAlphabetLogicMnemonic ConceptAlphabet = "logic_mnemonic"
	ConceptAlphabetCJKIdeograph  ConceptAlphabet = "cjk_ideograph"
)

// ConceptEmbedder is a minimal embedding interface so internal/codec can cluster
// arbitrary prose concepts without depending on internal/embedder or ONNX CGO flags.
type ConceptEmbedder interface {
	Embed(texts []string) ([][]float32, error)
}

// ConceptOptions controls embedding clustering and concept rune assignment.
type ConceptOptions struct {
	Alphabet            ConceptAlphabet
	SimilarityThreshold float64
	MinClusterSize      int
	MinPhraseTokens     int
	MaxPhraseTokens     int
	MaxConcepts         int
	MinNetSavings       int
	AmortizeTurns       int
	IncludeLogicOps     bool
}

// DefaultConceptOptions returns calibrated defaults for prose concept clustering.
func DefaultConceptOptions() ConceptOptions {
	return ConceptOptions{
		Alphabet:            ConceptAlphabetLogicMnemonic,
		SimilarityThreshold: 0.72,
		MinClusterSize:      2,
		MinPhraseTokens:     4,
		MaxPhraseTokens:     24,
		MaxConcepts:         48,
		MinNetSavings:       2,
		AmortizeTurns:       1,
		IncludeLogicOps:     false,
	}
}

func (o ConceptOptions) normalized() ConceptOptions {
	d := DefaultConceptOptions()
	if o.Alphabet == "" {
		o.Alphabet = d.Alphabet
	}
	if o.SimilarityThreshold <= 0 || o.SimilarityThreshold > 1 {
		o.SimilarityThreshold = d.SimilarityThreshold
	}
	if o.MinClusterSize <= 0 {
		o.MinClusterSize = d.MinClusterSize
	}
	if o.MinPhraseTokens <= 0 {
		o.MinPhraseTokens = d.MinPhraseTokens
	}
	if o.MaxPhraseTokens <= 0 {
		o.MaxPhraseTokens = d.MaxPhraseTokens
	}
	if o.MaxConcepts <= 0 {
		o.MaxConcepts = d.MaxConcepts
	}
	if o.AmortizeTurns <= 0 {
		o.AmortizeTurns = d.AmortizeTurns
	}
	return o
}

// ConceptSpan locates one non-code prose clause suitable for concept clustering.
type ConceptSpan struct {
	Start  int
	End    int
	Raw    string
	Norm   string
	Tokens int
}

// ConceptEntry is one clustered concept mapping in a ConceptBook.
type ConceptEntry struct {
	ID             int       `json:"id"`
	Rune           string    `json:"rune"`
	CanonicalLabel string    `json:"canonical_label"`
	Aliases        []string  `json:"aliases"`
	Centroid       []float32 `json:"centroid,omitempty"`
	SeenCount      int       `json:"seen_count"`
	AvgOrigTokens  int       `json:"avg_orig_tokens"`
	RuneTokens     int       `json:"rune_tokens"`
	Negated        bool      `json:"negated,omitempty"`
}

// ConceptSnapshot is the JSON-serializable state of a ConceptBook.
type ConceptSnapshot struct {
	Alphabet        ConceptAlphabet `json:"alphabet"`
	IncludeLogicOps bool            `json:"include_logic_ops"`
	Threshold       float64         `json:"threshold"`
	Entries         []ConceptEntry  `json:"entries"`
	EmittedCount    int             `json:"emitted_count"`
}

// ClusterMetrics measures paraphrase recall and distractor collision rate on labeled spans.
type ClusterMetrics struct {
	Threshold       float64 `json:"threshold"`
	TruePairsTotal  int     `json:"true_pairs_total"`
	TruePairsMerged int     `json:"true_pairs_merged"`
	FalseMerges     int     `json:"false_merges"`
	ClustersFormed  int     `json:"clusters_formed"`
	MinIntraSim     float64 `json:"min_intra_sim"`
	MaxInterSim     float64 `json:"max_inter_sim"`
}

// RecallPct returns the percentage of true paraphrase pairs merged into the same cluster.
func (m ClusterMetrics) RecallPct() float64 {
	if m.TruePairsTotal == 0 {
		return 0
	}
	return 100.0 * float64(m.TruePairsMerged) / float64(m.TruePairsTotal)
}

// LogicOpRunes lists single-token logic/math operators verified in o200k_base.
var LogicOpRunes = []string{
	"→", "⇒", "←", "¬", "∨", "∀", "≈", "±", "↑", "↓", "∞", "≤", "≥",
}

type cjkStemRule struct {
	runeChar string
	keywords []string
}

// All CJK stems and overflow glyphs below are verified to encode as 1 BPE token in o200k_base.
var cjkConceptStems = []cjkStemRule{
	{"禁", []string{"never", "forbid", "prohibit", "deny", "block", "disallow"}},
	{"审", []string{"pull", "request", "requests", "merge", "pr", "review", "branch", "approve"}},
	{"密", []string{"secret", "secrets", "redact", "redaction", "password", "1password", "credential", "credentials"}},
	{"权", []string{"auth", "authentication", "jwt", "bearer", "token", "rbac", "permission", "permissions"}},
	{"库", []string{"sqlite", "sql", "database", "db", "persist", "persistence", "store", "table", "disk", "storage"}},
	{"重", []string{"retry", "retries", "backoff", "exponential", "reattempt", "recover", "jitter"}},
	{"缓", []string{"cache", "cached", "caching", "offload", "offloading", "buffer", "memo", "virtual"}},
	{"检", []string{"validate", "verify", "verification", "check", "guard", "assert", "integrity", "audit"}},
	{"链", []string{"handoff", "handoffs", "delegate", "delegation", "subagent", "child", "tree", "pipeline"}},
	{"档", []string{"worktree", "wtg", "workspace", "checkout", "clone", "repo", "repository", "file", "path", "dir"}},
	{"洁", []string{}}, // unused placeholder replaced cleanly below
	{"配", []string{"config", "configuration", "flag", "flags", "setting", "settings", "env", "option", "options"}},
	{"流", []string{"stream", "streaming", "sse", "chunk", "chunks", "trie", "lag", "incremental"}},
	{"搜", []string{"search", "query", "retrieve", "retrieval", "fts", "bm25", "hybrid", "lookup"}},
	{"索", []string{"index", "indexer", "ast", "tree", "parse", "impact", "graph", "symbol", "symbols", "caller", "callers"}},
	{"记", []string{"memory", "memories", "fact", "facts", "rule", "rules", "recall", "preference", "preferences"}},
	{"概", []string{"summary", "summaries", "digest", "overview", "skeleton", "capsule", "compact", "compaction"}},
	{"网", []string{"http", "api", "endpoint", "proxy", "litellm", "mcp", "server", "remote", "route"}},
	{"写", []string{"write", "save", "insert", "update", "mutate", "edit", "modify"}},
	{"读", []string{"read", "fetch", "load", "get", "retrieve", "inspect"}},
	{"删", []string{"delete", "drop", "purge", "flush", "evict", "clear", "remove"}},
	{"锁", []string{"lock", "mutex", "lease", "claim", "exclusive", "deadlock"}},
	{"限", []string{"limit", "cap", "quota", "budget", "threshold", "gate", "break"}},
	{"迁", []string{"migrate", "migration", "schema", "upgrade", "version"}},
	{"测", []string{"test", "bench", "benchmark", "spec", "eval", "fixture"}},
	{"错", []string{"error", "errors", "fail", "failure", "panic", "fault", "exception", "timeout"}},
	{"异", []string{"async", "queue", "worker", "background", "watcher"}},
	{"触", []string{"hook", "hooks", "trigger", "event", "pretooluse"}},
	{"志", []string{"log", "logs", "trace", "metric", "metrics", "stat", "stats", "telemetry"}},
	{"压", []string{"compress", "compression", "encode", "encoded", "codec", "template", "macro"}},
	{"解", []string{"decode", "decoder", "expand", "restore", "uncompress"}},
	{"会", []string{"session", "sessions", "thread", "context", "conversation"}},
	{"向", []string{"vector", "vectors", "embed", "embedding", "cosine", "semantic", "onnx"}},
	{"规", []string{"policy", "policies", "guideline", "hygiene", "clean", "main", "base"}},
}

// All overflow CJK runes are verified 1 BPE token in o200k_base.
var cjkOverflowPool = []string{
	"建", "更", "合", "分", "转", "守", "判", "控", "效", "保",
	"令", "查", "存", "元", "体", "源", "端", "点", "环", "序",
	"组", "表", "格", "式", "态", "域", "层", "核", "基", "标",
	"签", "名", "值", "件", "发",
}

func init() {
	// Drop any stem entry without keywords (placeholder safety).
	cleaned := make([]cjkStemRule, 0, len(cjkConceptStems))
	for _, r := range cjkConceptStems {
		if len(r.keywords) > 0 {
			cleaned = append(cleaned, r)
		}
	}
	cjkConceptStems = cleaned
}

// CJKRunePool returns all verified 1-token CJK concept runes used by ConceptBook.
func CJKRunePool() []string {
	seen := make(map[string]bool)
	var out []string
	for _, s := range cjkConceptStems {
		if !seen[s.runeChar] {
			seen[s.runeChar] = true
			out = append(out, s.runeChar)
		}
	}
	for _, s := range cjkOverflowPool {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

// ConceptBook holds clustered semantic concept mappings for lossy prose compression.
type ConceptBook struct {
	opts         ConceptOptions
	entries      []ConceptEntry
	byRune       map[string]ConceptEntry
	byNormAlias  map[string]ConceptEntry
	emittedCount int
	opaqueIdx    int
	secIdx       int
}

// NewConceptBook creates an empty ConceptBook configured with opts.
func NewConceptBook(opts ConceptOptions) *ConceptBook {
	return &ConceptBook{
		opts:        opts.normalized(),
		byRune:      make(map[string]ConceptEntry),
		byNormAlias: make(map[string]ConceptEntry),
	}
}

// Entries returns a copy of registered concept entries.
func (cb *ConceptBook) Entries() []ConceptEntry {
	out := make([]ConceptEntry, len(cb.entries))
	copy(out, cb.entries)
	return out
}

// Legend returns the full legend mapping concept runes to their canonical English labels.
func (cb *ConceptBook) Legend() string {
	return formatConceptLegend(cb.entries)
}

// DeltaLegend returns the incremental legend for entries added since MarkEmitted.
func (cb *ConceptBook) DeltaLegend() (string, int) {
	if cb.emittedCount >= len(cb.entries) {
		return "", 0
	}
	delta := cb.entries[cb.emittedCount:]
	return formatConceptLegend(delta), len(delta)
}

// MarkEmitted advances the emitted cursor to len(entries).
func (cb *ConceptBook) MarkEmitted() {
	cb.emittedCount = len(cb.entries)
}

// Snapshot returns a serializable copy of the ConceptBook (without bulky centroids when unneeded).
func (cb *ConceptBook) Snapshot() ConceptSnapshot {
	clean := make([]ConceptEntry, len(cb.entries))
	for i, e := range cb.entries {
		e.Centroid = nil
		clean[i] = e
	}
	return ConceptSnapshot{
		Alphabet:        cb.opts.Alphabet,
		IncludeLogicOps: cb.opts.IncludeLogicOps,
		Threshold:       cb.opts.SimilarityThreshold,
		Entries:         clean,
		EmittedCount:    cb.emittedCount,
	}
}

func formatConceptLegend(entries []ConceptEntry) string {
	if len(entries) == 0 {
		return ""
	}
	parts := make([]string, 0, len(entries))
	for _, e := range entries {
		parts = append(parts, e.Rune+"="+e.CanonicalLabel)
	}
	return "[concepts: " + strings.Join(parts, " | ") + "]\n"
}

type observedPhrase struct {
	norm    string
	raw     string
	tokens  int
	negated bool
	freq    int
	vec     []float32
}

type phraseCluster struct {
	negated   bool
	members   []*observedPhrase
	sumVec    []float32
	centroid  []float32
	totalSeen int
}

// ObserveTexts extracts non-code prose concepts from texts, embeds unique normalized phrases
// in a single batch, clusters semantically equivalent phrases via cosine similarity, and
// assigns BPE-profitable concept runes for clusters meeting MinClusterSize.
func (cb *ConceptBook) ObserveTexts(texts []string, emb ConceptEmbedder) error {
	if len(texts) == 0 || emb == nil || len(cb.entries) >= cb.opts.MaxConcepts {
		return nil
	}
	uniqueMap := make(map[string]*observedPhrase)
	var unique []*observedPhrase
	for _, t := range texts {
		for _, sp := range ExtractConceptSpans(t, cb.opts.MinPhraseTokens, cb.opts.MaxPhraseTokens) {
			if _, exists := cb.byNormAlias[sp.Norm]; exists {
				continue
			}
			op, ok := uniqueMap[sp.Norm]
			if !ok {
				op = &observedPhrase{
					norm:    sp.Norm,
					raw:     sp.Raw,
					tokens:  sp.Tokens,
					negated: isNegatedPhrase(sp.Norm),
				}
				uniqueMap[sp.Norm] = op
				unique = append(unique, op)
			} else if len(sp.Raw) < len(op.raw) {
				op.raw = sp.Raw
			}
			op.freq++
		}
	}
	if len(unique) == 0 {
		return nil
	}

	sort.Slice(unique, func(i, j int) bool {
		if unique[i].freq != unique[j].freq {
			return unique[i].freq > unique[j].freq
		}
		if len(unique[i].norm) != len(unique[j].norm) {
			return len(unique[i].norm) < len(unique[j].norm)
		}
		return unique[i].norm < unique[j].norm
	})

	batchTexts := make([]string, len(unique))
	for i, op := range unique {
		batchTexts[i] = op.raw
	}
	vecs, err := emb.Embed(batchTexts)
	if err != nil {
		return err
	}
	if len(vecs) != len(unique) {
		return fmt.Errorf("concept embedder returned %d vectors for %d spans", len(vecs), len(unique))
	}
	for i := range unique {
		unique[i].vec = normalizeL2Copy(vecs[i])
	}

	// First try attaching unmatched phrases to existing ConceptBook entries.
	var unattached []*observedPhrase
	for _, op := range unique {
		bestIdx := -1
		bestSim := cb.opts.SimilarityThreshold - 1e-9
		for i := range cb.entries {
			e := &cb.entries[i]
			if e.Negated != op.negated || len(e.Centroid) == 0 {
				continue
			}
			sim := cosineSimNormalized(op.vec, e.Centroid)
			if sim >= cb.opts.SimilarityThreshold && sim > bestSim {
				bestSim = sim
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			cb.attachAliasToEntry(bestIdx, op)
		} else {
			unattached = append(unattached, op)
		}
	}

	clusters := clusterPhrases(unattached, cb.opts.SimilarityThreshold)
	// Sort clusters by potential token savings descending, then canonical tie-breaker.
	type scoredCluster struct {
		cluster *phraseCluster
		canon   string
		avgTok  int
		score   int
	}
	var ranked []scoredCluster
	for _, cl := range clusters {
		if cl.totalSeen < cb.opts.MinClusterSize {
			continue
		}
		canon := pickCanonicalLabel(cl)
		tokSum := 0
		for _, m := range cl.members {
			tokSum += m.tokens * m.freq
		}
		avgTok := (tokSum + cl.totalSeen/2) / cl.totalSeen
		ranked = append(ranked, scoredCluster{
			cluster: cl,
			canon:   canon,
			avgTok:  avgTok,
			score:   cl.totalSeen * avgTok,
		})
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].score != ranked[j].score {
			return ranked[i].score > ranked[j].score
		}
		return ranked[i].canon < ranked[j].canon
	})

	for _, rc := range ranked {
		if len(cb.entries) >= cb.opts.MaxConcepts {
			break
		}
		r := cb.allocateConceptRune(rc.canon, rc.cluster.negated)
		if r == "" {
			continue
		}
		rTok := tokens.Count(r)
		legCost := tokens.Count(" " + r + "=" + rc.canon + " |")
		grossSaved := 0
		for _, m := range rc.cluster.members {
			diff := m.tokens - rTok
			if diff > 0 {
				grossSaved += m.freq * diff
			}
		}
		net := grossSaved*cb.opts.AmortizeTurns - legCost
		if net < cb.opts.MinNetSavings {
			continue
		}
		aliases := make([]string, len(rc.cluster.members))
		for i, m := range rc.cluster.members {
			aliases[i] = m.raw
		}
		entry := ConceptEntry{
			ID:             len(cb.entries) + 1,
			Rune:           r,
			CanonicalLabel: rc.canon,
			Aliases:        aliases,
			Centroid:       normalizeL2Copy(rc.cluster.centroid),
			SeenCount:      rc.cluster.totalSeen,
			AvgOrigTokens:  rc.avgTok,
			RuneTokens:     rTok,
			Negated:        rc.cluster.negated,
		}
		cb.entries = append(cb.entries, entry)
		cb.byRune[r] = entry
		for _, m := range rc.cluster.members {
			cb.byNormAlias[m.norm] = entry
		}
	}
	return nil
}

func (cb *ConceptBook) attachAliasToEntry(idx int, op *observedPhrase) {
	e := &cb.entries[idx]
	e.SeenCount += op.freq
	for _, a := range e.Aliases {
		if normalizePhrase(a) == op.norm {
			cb.byNormAlias[op.norm] = *e
			return
		}
	}
	e.Aliases = append(e.Aliases, op.raw)
	cb.byNormAlias[op.norm] = *e
}

func clusterPhrases(items []*observedPhrase, threshold float64) []*phraseCluster {
	var clusters []*phraseCluster
	for _, op := range items {
		bestIdx := -1
		bestSim := threshold - 1e-9
		for i, cl := range clusters {
			if cl.negated != op.negated {
				continue
			}
			sim := cosineSimNormalized(op.vec, cl.centroid)
			if sim >= threshold && sim > bestSim {
				bestSim = sim
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			sum := make([]float32, len(op.vec))
			copy(sum, op.vec)
			clusters = append(clusters, &phraseCluster{
				negated:   op.negated,
				members:   []*observedPhrase{op},
				sumVec:    sum,
				centroid:  normalizeL2Copy(sum),
				totalSeen: op.freq,
			})
			continue
		}
		cl := clusters[bestIdx]
		cl.members = append(cl.members, op)
		cl.totalSeen += op.freq
		for i := range cl.sumVec {
			if i < len(op.vec) {
				cl.sumVec[i] += op.vec[i]
			}
		}
		cl.centroid = normalizeL2Copy(cl.sumVec)
	}
	return clusters
}

func pickCanonicalLabel(cl *phraseCluster) string {
	best := cl.members[0].raw
	bestScore := -1e9
	for _, m := range cl.members {
		sim := cosineSimNormalized(m.vec, cl.centroid)
		score := sim - 0.0025*float64(len(m.raw))
		if score > bestScore || (math.Abs(score-bestScore) < 1e-9 && m.raw < best) {
			bestScore = score
			best = m.raw
		}
	}
	return best
}

func (cb *ConceptBook) allocateConceptRune(canonical string, negated bool) string {
	switch cb.opts.Alphabet {
	case ConceptAlphabetGreekOpaque:
		for cb.opaqueIdx < len(singleTokenPool) {
			g := singleTokenPool[cb.opaqueIdx]
			cb.opaqueIdx++
			if negated {
				cand := "¬" + g
				if _, used := cb.byRune[cand]; !used {
					return cand
				}
			} else if _, used := cb.byRune[g]; !used {
				return g
			}
		}
		return cb.nextConceptSection("c", negated)

	case ConceptAlphabetCJKIdeograph:
		stem := cb.pickCJKStem(canonical, negated)
		if negated {
			cand := "禁" + stem
			if _, used := cb.byRune[cand]; !used {
				return cand
			}
		} else if _, used := cb.byRune[stem]; !used {
			return stem
		}
		for _, g := range cjkOverflowPool {
			cand := g
			if negated {
				cand = "禁" + g
			}
			if _, used := cb.byRune[cand]; !used {
				return cand
			}
		}
		return cb.nextConceptSection(canonical, negated)

	default: // ConceptAlphabetLogicMnemonic
		return cb.nextConceptSection(canonical, negated)
	}
}

func (cb *ConceptBook) pickCJKStem(canonical string, negated bool) string {
	words := conceptKeywords(canonical)
	type stemHit struct {
		r     string
		score int
	}
	var hits []stemHit
	for _, rule := range cjkConceptStems {
		if negated && rule.runeChar == "禁" {
			continue
		}
		sc := 0
		for _, kw := range rule.keywords {
			for wi, w := range words {
				if w == kw {
					sc += 3
					if wi < 3 {
						sc++
					}
				}
			}
		}
		if sc > 0 {
			hits = append(hits, stemHit{r: rule.runeChar, score: sc})
		}
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].score != hits[j].score {
			return hits[i].score > hits[j].score
		}
		return hits[i].r < hits[j].r
	})
	for _, h := range hits {
		probe := h.r
		if negated {
			probe = "禁" + h.r
		}
		if _, used := cb.byRune[probe]; !used {
			return h.r
		}
	}
	for _, g := range cjkOverflowPool {
		probe := g
		if negated {
			probe = "禁" + g
		}
		if _, used := cb.byRune[probe]; !used {
			return g
		}
	}
	return ""
}

func (cb *ConceptBook) nextConceptSection(canonical string, negated bool) string {
	words := conceptKeywords(canonical)
	var codes []string
	seen := make(map[string]bool)
	add := func(a, b byte) {
		if a < 'a' || a > 'z' || !((b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')) {
			return
		}
		code := string([]byte{a, b})
		if !seen[code] {
			seen[code] = true
			codes = append(codes, code)
		}
	}
	if len(words) >= 2 {
		add(words[0][0], words[1][0])
		if len(words) >= 3 {
			add(words[0][0], words[2][0])
			add(words[1][0], words[2][0])
		}
	}
	for _, w := range words {
		if len(w) >= 2 {
			for i := 1; i < len(w); i++ {
				if !isVowel(w[i]) {
					add(w[0], w[i])
				}
			}
			for i := 1; i < len(w); i++ {
				add(w[0], w[i])
			}
		}
	}
	prefix := ""
	if negated {
		prefix = "¬"
	}
	for _, c := range codes {
		sym := prefix + escapeSigil + c
		if _, used := cb.byRune[sym]; !used {
			return sym
		}
	}
	const alphaNum = "abcdefghijklmnopqrstuvwxyz0123456789"
	for a := byte('a'); a <= 'z'; a++ {
		for i := 0; i < len(alphaNum); i++ {
			sym := prefix + escapeSigil + string([]byte{a, alphaNum[i]})
			if _, used := cb.byRune[sym]; !used {
				return sym
			}
		}
	}
	return ""
}

// EncodeProse rewrites matching non-code prose spans in text using cb's concept runes while
// leaving fenced code blocks and inline backticks verbatim.
func (cb *ConceptBook) EncodeProse(text string, emb ConceptEmbedder) (string, error) {
	if text == "" || (len(cb.entries) == 0 && !cb.opts.IncludeLogicOps) {
		return text, nil
	}
	spans := ExtractConceptSpans(text, cb.opts.MinPhraseTokens, cb.opts.MaxPhraseTokens)
	type replacement struct {
		start int
		end   int
		rune  string
	}
	var reps []replacement
	var needEmbed []ConceptSpan
	for _, sp := range spans {
		if e, ok := cb.byNormAlias[sp.Norm]; ok {
			reps = append(reps, replacement{start: sp.Start, end: sp.End, rune: e.Rune})
			continue
		}
		if emb != nil && len(cb.entries) > 0 {
			needEmbed = append(needEmbed, sp)
		}
	}
	if len(needEmbed) > 0 && emb != nil {
		raws := make([]string, len(needEmbed))
		for i, sp := range needEmbed {
			raws[i] = sp.Raw
		}
		vecs, err := emb.Embed(raws)
		if err != nil {
			return "", err
		}
		if len(vecs) == len(needEmbed) {
			for i, sp := range needEmbed {
				nv := normalizeL2Copy(vecs[i])
				neg := isNegatedPhrase(sp.Norm)
				bestIdx := -1
				bestSim := cb.opts.SimilarityThreshold - 1e-9
				for ei := range cb.entries {
					e := &cb.entries[ei]
					if e.Negated != neg || len(e.Centroid) == 0 {
						continue
					}
					sim := cosineSimNormalized(nv, e.Centroid)
					if sim >= cb.opts.SimilarityThreshold && sim > bestSim {
						bestSim = sim
						bestIdx = ei
					}
				}
				if bestIdx >= 0 {
					reps = append(reps, replacement{
						start: sp.Start,
						end:   sp.End,
						rune:  cb.entries[bestIdx].Rune,
					})
				}
			}
		}
	}

	sort.Slice(reps, func(i, j int) bool {
		if reps[i].start != reps[j].start {
			return reps[i].start < reps[j].start
		}
		return reps[i].end > reps[j].end
	})

	// Apply non-overlapping replacements and optionally fold logic operators on unmatched prose gaps.
	segs := splitCodeSegments(text)
	var b strings.Builder
	b.Grow(len(text))
	repIdx := 0
	for _, seg := range segs {
		if seg.isCode {
			for repIdx < len(reps) && reps[repIdx].start < seg.end {
				repIdx++
			}
			b.WriteString(text[seg.start:seg.end])
			continue
		}
		pos := seg.start
		for repIdx < len(reps) && reps[repIdx].start < seg.end {
			r := reps[repIdx]
			repIdx++
			if r.start < pos || r.end > seg.end {
				continue
			}
			b.WriteString(cb.maybeFoldLogic(text[pos:r.start]))
			b.WriteString(r.rune)
			pos = r.end
		}
		if pos < seg.end {
			b.WriteString(cb.maybeFoldLogic(text[pos:seg.end]))
		}
	}
	return b.String(), nil
}

func (cb *ConceptBook) maybeFoldLogic(s string) string {
	if !cb.opts.IncludeLogicOps || s == "" {
		return s
	}
	return foldLogicOps(s)
}

var logicFoldReplacer = strings.NewReplacer(
	" must not ", " ¬",
	" should not ", " ¬",
	" requires ", " ⇒ ",
	" implies ", " ⇒ ",
	" produces ", " → ",
	" leads to ", " → ",
	" at most ", " ≤ ",
	" at least ", " ≥ ",
	" approximately ", " ≈ ",
)

func foldLogicOps(s string) string {
	return logicFoldReplacer.Replace(s)
}

// DecodeCanonical expands every registered concept rune back to its CanonicalLabel.
func (cb *ConceptBook) DecodeCanonical(text string) string {
	if text == "" || len(cb.entries) == 0 {
		return text
	}
	// Replace longer runes first (e.g. ¬§pm or 禁审 before §pm or 审).
	entries := make([]ConceptEntry, len(cb.entries))
	copy(entries, cb.entries)
	sort.Slice(entries, func(i, j int) bool {
		if len(entries[i].Rune) != len(entries[j].Rune) {
			return len(entries[i].Rune) > len(entries[j].Rune)
		}
		return entries[i].Rune < entries[j].Rune
	})
	pairs := make([]string, 0, len(entries)*2)
	for _, e := range entries {
		pairs = append(pairs, e.Rune, e.CanonicalLabel)
	}
	return strings.NewReplacer(pairs...).Replace(text)
}

// EvaluateClustering evaluates clustering recall and false-merge rate across labeled phrases.
func EvaluateClustering(labeled map[string]string, emb ConceptEmbedder, threshold float64) (ClusterMetrics, error) {
	phrases := make([]string, 0, len(labeled))
	for p := range labeled {
		phrases = append(phrases, p)
	}
	sort.Strings(phrases)
	if len(phrases) == 0 || emb == nil {
		return ClusterMetrics{Threshold: threshold}, nil
	}

	vecs, err := emb.Embed(phrases)
	if err != nil {
		return ClusterMetrics{}, err
	}
	if len(vecs) != len(phrases) {
		return ClusterMetrics{}, fmt.Errorf("embedder returned %d vectors for %d phrases", len(vecs), len(phrases))
	}

	items := make([]*observedPhrase, len(phrases))
	for i, p := range phrases {
		norm := normalizePhrase(p)
		items[i] = &observedPhrase{
			norm:    norm,
			raw:     p,
			tokens:  tokens.Count(p),
			negated: isNegatedPhrase(norm),
			freq:    1,
			vec:     normalizeL2Copy(vecs[i]),
		}
	}

	clusters := clusterPhrases(items, threshold)
	clusterOf := make(map[string]int, len(phrases))
	for cid, cl := range clusters {
		for _, m := range cl.members {
			clusterOf[m.raw] = cid
		}
	}

	metrics := ClusterMetrics{
		Threshold:      threshold,
		ClustersFormed: len(clusters),
		MinIntraSim:    1.0,
		MaxInterSim:    -1.0,
	}
	hasIntra := false
	hasInter := false
	for i := 0; i < len(items); i++ {
		for j := i + 1; j < len(items); j++ {
			sim := cosineSimNormalized(items[i].vec, items[j].vec)
			sameTruth := labeled[items[i].raw] == labeled[items[j].raw]
			sameCluster := clusterOf[items[i].raw] == clusterOf[items[j].raw]
			if sameTruth {
				metrics.TruePairsTotal++
				if sameCluster {
					metrics.TruePairsMerged++
				}
				if !hasIntra || sim < metrics.MinIntraSim {
					metrics.MinIntraSim = sim
					hasIntra = true
				}
			} else {
				if sameCluster {
					metrics.FalseMerges++
				}
				if !hasInter || sim > metrics.MaxInterSim {
					metrics.MaxInterSim = sim
					hasInter = true
				}
			}
		}
	}
	if !hasIntra {
		metrics.MinIntraSim = 0
	}
	if !hasInter {
		metrics.MaxInterSim = 0
	}
	return metrics, nil
}

type textSegment struct {
	start  int
	end    int
	isCode bool
}

func splitCodeSegments(text string) []textSegment {
	var segs []textSegment
	n := len(text)
	pos := 0
	proseStart := 0
	flushProse := func(end int) {
		if end > proseStart {
			segs = append(segs, textSegment{start: proseStart, end: end, isCode: false})
		}
	}

	for pos < n {
		// Fenced code block ```...``` at start of line or anywhere.
		if strings.HasPrefix(text[pos:], "```") {
			closeRel := strings.Index(text[pos+3:], "```")
			if closeRel >= 0 {
				flushProse(pos)
				end := pos + 3 + closeRel + 3
				segs = append(segs, textSegment{start: pos, end: end, isCode: true})
				pos = end
				proseStart = pos
				continue
			}
		}
		// Single-line inline backtick span `...`.
		if text[pos] == '`' {
			closeRel := strings.IndexByte(text[pos+1:], '`')
			if closeRel >= 0 && !strings.ContainsRune(text[pos+1:pos+1+closeRel], '\n') {
				flushProse(pos)
				end := pos + 1 + closeRel + 1
				segs = append(segs, textSegment{start: pos, end: end, isCode: true})
				pos = end
				proseStart = pos
				continue
			}
		}
		pos++
	}
	flushProse(n)
	return segs
}

// ExtractConceptSpans extracts non-code prose clauses whose o200k_base token length lies in
// [minTokens, maxTokens].
func ExtractConceptSpans(text string, minTokens, maxTokens int) []ConceptSpan {
	if minTokens <= 0 {
		minTokens = 4
	}
	if maxTokens <= 0 {
		maxTokens = 24
	}
	var out []ConceptSpan
	for _, seg := range splitCodeSegments(text) {
		if seg.isCode {
			continue
		}
		collectSegmentSpans(text, seg.start, seg.end, minTokens, maxTokens, &out)
	}
	return out
}

func collectSegmentSpans(text string, start, end, minTok, maxTok int, out *[]ConceptSpan) {
	pos := start
	for pos < end {
		nl := strings.IndexByte(text[pos:end], '\n')
		lineEnd := end
		nextPos := end
		if nl >= 0 {
			lineEnd = pos + nl
			nextPos = lineEnd + 1
		}
		ls, le := trimBulletAndSpace(text, pos, lineEnd)
		if ls < le {
			splitPunctAndClauses(text, ls, le, minTok, maxTok, out)
		}
		pos = nextPos
	}
}

func splitPunctAndClauses(text string, start, end, minTok, maxTok int, out *[]ConceptSpan) {
	// Strong punctuation delimiters first.
	seps := []string{". ", "; ", " — ", " -> ", ": "}
	type rawRange struct{ s, e int }
	ranges := []rawRange{{start, end}}
	for _, sep := range seps {
		var next []rawRange
		for _, r := range ranges {
			cur := r.s
			for cur < r.e {
				idx := strings.Index(text[cur:r.e], sep)
				if idx < 0 {
					next = append(next, rawRange{cur, r.e})
					break
				}
				splitEnd := cur + idx
				if splitEnd > cur {
					next = append(next, rawRange{cur, splitEnd})
				}
				cur = splitEnd + len(sep)
			}
		}
		ranges = next
	}

	// Weak clause splitters only divide a span if BOTH sides satisfy minTok.
	weakSeps := []string{", ", " and ", " but "}
	for _, sep := range weakSeps {
		var next []rawRange
		for _, r := range ranges {
			s, e := trimPunctBounds(text, r.s, r.e)
			if s >= e {
				continue
			}
			didSplit := false
			cur := s
			for cur < e {
				idx := strings.Index(text[cur:e], sep)
				if idx < 0 {
					break
				}
				leftEnd := cur + idx
				rightStart := leftEnd + len(sep)
				ls, le := trimPunctBounds(text, s, leftEnd)
				rs, re := trimPunctBounds(text, rightStart, e)
				if ls < le && rs < re && tokens.Count(text[ls:le]) >= minTok && tokens.Count(text[rs:re]) >= minTok {
					next = append(next, rawRange{ls, le})
					s = rs
					cur = rs
					didSplit = true
					continue
				}
				cur = rightStart
			}
			if didSplit {
				if s < e {
					next = append(next, rawRange{s, e})
				}
			} else {
				next = append(next, r)
			}
		}
		ranges = next
	}

	for _, r := range ranges {
		s, e := trimPunctBounds(text, r.s, r.e)
		if s >= e {
			continue
		}
		raw := text[s:e]
		// Skip headings/labels or strings that contain replacement runes already.
		if strings.HasPrefix(raw, "#") || strings.Contains(raw, escapeSigil) {
			continue
		}
		tok := tokens.Count(raw)
		if tok < minTok || tok > maxTok {
			continue
		}
		*out = append(*out, ConceptSpan{
			Start:  s,
			End:    e,
			Raw:    raw,
			Norm:   normalizePhrase(raw),
			Tokens: tok,
		})
	}
}

func trimBulletAndSpace(s string, start, end int) (int, int) {
	for start < end && (s[start] == ' ' || s[start] == '\t') {
		start++
	}
	for end > start && (s[end-1] == ' ' || s[end-1] == '\t' || s[end-1] == '\r') {
		end--
	}
	if end-start >= 2 && (strings.HasPrefix(s[start:end], "- ") || strings.HasPrefix(s[start:end], "* ")) {
		start += 2
	} else {
		// Check numbered list like "1. "
		i := start
		for i < end && s[i] >= '0' && s[i] <= '9' {
			i++
		}
		if i > start && i+1 < end && s[i] == '.' && s[i+1] == ' ' {
			start = i + 2
		}
	}
	for start < end && (s[start] == ' ' || s[start] == '\t') {
		start++
	}
	return start, end
}

func trimPunctBounds(s string, start, end int) (int, int) {
	for start < end && (s[start] == ' ' || s[start] == '\t' || s[start] == ',' || s[start] == ';' || s[start] == ':') {
		start++
	}
	for end > start && (s[end-1] == ' ' || s[end-1] == '\t' || s[end-1] == '.' || s[end-1] == ',' || s[end-1] == ';') {
		end--
	}
	return start, end
}

func normalizePhrase(s string) string {
	return strings.ToLower(strings.Join(strings.Fields(s), " "))
}

var negationMarkers = []string{
	"never ", "do not ", "don't ", "must not ", "mustn't ", "cannot ", "can't ",
	"forbid", "prohibit", "disallow", "never-", "not allow", "avoid ", "without ",
}

func isNegatedPhrase(norm string) bool {
	padded := " " + norm + " "
	if strings.HasPrefix(norm, "no ") {
		return true
	}
	for _, m := range negationMarkers {
		if strings.Contains(padded, m) {
			return true
		}
	}
	return false
}

var stopWords = map[string]bool{
	"the": true, "a": true, "an": true, "to": true, "of": true, "for": true,
	"in": true, "on": true, "at": true, "by": true, "with": true, "from": true,
	"and": true, "or": true, "not": true, "do": true, "be": true, "is": true,
	"are": true, "never": true, "always": true, "must": true, "before": true,
}

func conceptKeywords(s string) []string {
	parts := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	var out []string
	for _, p := range parts {
		if p != "" && !stopWords[p] {
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		for _, p := range parts {
			if p != "" {
				out = append(out, p)
			}
		}
	}
	return out
}

func normalizeL2Copy(v []float32) []float32 {
	out := make([]float32, len(v))
	copy(out, v)
	var sum float64
	for _, x := range out {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return out
	}
	inv := float32(1.0 / math.Sqrt(sum))
	for i := range out {
		out[i] *= inv
	}
	return out
}

func cosineSimNormalized(a, b []float32) float64 {
	n := min(len(a), len(b))
	var dot float64
	for i := 0; i < n; i++ {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}
