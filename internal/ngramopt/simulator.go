package ngramopt

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
)

// ClusterKind identifies the optimization family of a CandidateCluster.
type ClusterKind string

const (
	ClusterSynonymLocal     ClusterKind = "synonym_local"
	ClusterNamingDrift      ClusterKind = "naming_drift"
	ClusterSignatureDrift   ClusterKind = "signature_drift"
	ClusterBoilerplateIdiom ClusterKind = "boilerplate_idiom"
)

// VariantStat records a symbol/idiom variant and its occurrence count.
type VariantStat struct {
	Name  string `json:"name"`
	Count int    `json:"count"`
}

// ByteEdit is a single UTF-8 byte-range replacement in a file.
type ByteEdit struct {
	File      string `json:"file"`
	StartByte int    `json:"start_byte"`
	EndByte   int    `json:"end_byte"`
	OldText   string `json:"old_text"`
	NewText   string `json:"new_text"`
	Line      int    `json:"line"`
}

// SimDelta reports before/after N-gram simulation metrics for a cluster.
type SimDelta struct {
	BeforeSteps      int     `json:"before_steps"`
	AfterSteps       int     `json:"after_steps"`
	SavedDecodeSteps int     `json:"saved_decode_steps"`
	BeforeHitRate    float64 `json:"before_hit_rate"`
	AfterHitRate     float64 `json:"after_hit_rate"`
}

// CandidateCluster is a ranked, actionable refactor cluster.
type CandidateCluster struct {
	ID               string        `json:"id"`
	Kind             ClusterKind   `json:"kind"`
	CanonicalName    string        `json:"canonical_name"`
	Variants         []VariantStat `json:"variants"`
	Edits            []ByteEdit    `json:"edits"`
	Score            float64       `json:"score"`
	SimDelta         SimDelta      `json:"sim_delta"`
	Reason           string        `json:"reason"`
	IncludesExported bool          `json:"includes_exported,omitempty"`
}

// AnalyticsContext carries optional trail hotness and live Engine N-gram telemetry.
type AnalyticsContext struct {
	HotFiles    map[string]float64
	EngineStats *engineclient.StatsResponse
}

// OptReport is the ranked result of analyzing and simulating a repository.
type OptReport struct {
	RepoRoot        string             `json:"repo_root"`
	TokenizerMode   string             `json:"tokenizer_mode"`
	Clusters        []CandidateCluster `json:"clusters"`
	Advisories      []AdvisoryItem     `json:"advisories,omitempty"`
	SuppressedCount int                `json:"suppressed_count"`
	TotalSavedSteps int                `json:"total_saved_steps"`
}

type simEntry struct {
	ctx  []int
	cand []int
	hits int
	occ  int
}

// SimNgramTable is an in-memory Go port of omlx's dynamic 3..8-gram table.
type SimNgramTable struct {
	minOrder int
	maxOrder int
	entries  map[uint64]*simEntry
}

// NewSimNgramTable constructs a simulated N-gram table for orders [minOrder, maxOrder].
func NewSimNgramTable(minOrder, maxOrder int) *SimNgramTable {
	if minOrder < 2 {
		minOrder = 2
	}
	if maxOrder < minOrder {
		maxOrder = minOrder
	}
	return &SimNgramTable{
		minOrder: minOrder,
		maxOrder: maxOrder,
		entries:  make(map[uint64]*simEntry),
	}
}

func hashIDs(ids []int) uint64 {
	const offset64 = 14695981039346656037
	const prime64 = 1099511628211
	h := uint64(offset64)
	for _, id := range ids {
		h ^= uint64(id)
		h *= prime64
	}
	return h ^ (uint64(len(ids)) * prime64)
}

func keyFromIDs(ids []int) uint64 {
	return hashIDs(ids)
}

// Ingest populates the N-gram table from a token sequence.
func (t *SimNgramTable) Ingest(ids []int) {
	if len(ids) < t.minOrder {
		return
	}
	for order := t.minOrder; order <= t.maxOrder; order++ {
		if len(ids) < order+1 {
			continue
		}
		for i := 0; i <= len(ids)-order-1; i++ {
			ctx := ids[i : i+order]
			next := ids[i+order : min(len(ids), i+order+3)]
			k := keyFromIDs(ctx)
			e, ok := t.entries[k]
			if !ok {
				e = &simEntry{ctx: append([]int(nil), ctx...), cand: append([]int(nil), next...)}
				t.entries[k] = e
			}
			e.occ++
		}
	}
}

// Match looks up the longest matching N-gram suffix in [minOrder, maxOrder].
func (t *SimNgramTable) Match(prefix []int) []int {
	for order := min(t.maxOrder, len(prefix)); order >= t.minOrder; order-- {
		k := keyFromIDs(prefix[len(prefix)-order:])
		if e, ok := t.entries[k]; ok && len(e.cand) > 0 {
			e.hits++
			return e.cand
		}
	}
	return nil
}

// SimMetrics summarizes a simulated autoregressive replay over token sequences.
type SimMetrics struct {
	SavedDecodeSteps int
	HitRate          float64
	AcceptedTokens   int
	ProposedTokens   int
	TotalEntries     int
}

// Replay simulates online streaming N-gram learning and speculative lookahead across sequences.
func (t *SimNgramTable) Replay(sequences [][]int) SimMetrics {
	var m SimMetrics
	for _, seq := range sequences {
		for pos := t.minOrder; pos < len(seq)-1; {
			cand := t.Match(seq[:pos])
			if len(cand) == 0 {
				t.ingestAt(seq, pos)
				pos++
				continue
			}
			m.ProposedTokens += len(cand)
			matched := 0
			for j := 0; j < len(cand) && pos+j < len(seq); j++ {
				if cand[j] == seq[pos+j] {
					matched++
				} else {
					break
				}
			}
			m.AcceptedTokens += matched
			if matched > 0 {
				m.SavedDecodeSteps += matched
				for k := 0; k < matched; k++ {
					t.ingestAt(seq, pos+k)
				}
				pos += matched
			} else {
				t.ingestAt(seq, pos)
				pos++
			}
		}
	}
	m.TotalEntries = len(t.entries)
	if m.ProposedTokens > 0 {
		m.HitRate = float64(m.AcceptedTokens) / float64(m.ProposedTokens)
	}
	return m
}

func (t *SimNgramTable) ingestAt(seq []int, pos int) {
	for order := t.minOrder; order <= t.maxOrder; order++ {
		start := pos - order
		if start < 0 || pos >= len(seq) {
			continue
		}
		ctx := seq[start:pos]
		next := seq[pos:min(len(seq), pos+3)]
		k := keyFromIDs(ctx)
		e, ok := t.entries[k]
		if !ok {
			e = &simEntry{ctx: append([]int(nil), ctx...), cand: append([]int(nil), next...)}
			t.entries[k] = e
		}
		e.occ++
	}
}

// ApplyEditsToBytes applies non-overlapping ByteEdits in reverse byte order.
func ApplyEditsToBytes(src []byte, edits []ByteEdit) ([]byte, error) {
	if len(edits) == 0 {
		return src, nil
	}
	sorted := append([]ByteEdit(nil), edits...)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].StartByte > sorted[j].StartByte
	})
	out := append([]byte(nil), src...)
	for _, ed := range sorted {
		if ed.StartByte < 0 || ed.EndByte > len(out) || ed.StartByte > ed.EndByte {
			return nil, fmt.Errorf("invalid byte range [%d:%d] in %s (len %d)", ed.StartByte, ed.EndByte, ed.File, len(out))
		}
		if string(out[ed.StartByte:ed.EndByte]) != ed.OldText {
			return nil, fmt.Errorf("source mismatch in %s at [%d:%d]: got %q want %q", ed.File, ed.StartByte, ed.EndByte, string(out[ed.StartByte:ed.EndByte]), ed.OldText)
		}
		next := make([]byte, 0, len(out)-(ed.EndByte-ed.StartByte)+len(ed.NewText))
		next = append(next, out[:ed.StartByte]...)
		next = append(next, ed.NewText...)
		next = append(next, out[ed.EndByte:]...)
		out = next
	}
	return out, nil
}

// ScoreAndRank simulates every CandidateCluster and returns positive-gain clusters
// weighted by hot files and Dragonfly Engine per-order weakness.
func ScoreAndRank(clusters []CandidateCluster, res ExtractResult, tok Tokenizer, analytics *AnalyticsContext) OptReport {
	report := OptReport{
		RepoRoot:      res.RepoRoot,
		TokenizerMode: tok.Mode(),
		Advisories:    res.Advisories,
	}
	fileContents := make(map[string][]byte, len(res.Files))
	baseSeqs := make(map[string][][]int, len(res.Files))
	allSeqs := make([][]int, 0, len(res.Files))
	for _, f := range res.Files {
		abs := f.AbsPath
		if abs == "" && res.RepoRoot != "" {
			abs = filepath.Join(res.RepoRoot, f.RelPath)
		}
		raw, err := os.ReadFile(abs)
		if err != nil {
			continue
		}
		fileContents[f.RelPath] = raw
		seq := tok.Encode(string(raw))
		baseSeqs[f.RelPath] = [][]int{seq}
		allSeqs = append(allSeqs, seq)
	}

	baseTbl := NewSimNgramTable(3, 8)
	before := baseTbl.Replay(allSeqs)

	orderBoost := 1.0
	if analytics != nil && analytics.EngineStats != nil {
		for _, repo := range analytics.EngineStats.Repos {
			if byOrder, ok := repo["by_order"].(map[string]any); ok {
				for _, v := range byOrder {
					if ord, ok := v.(map[string]any); ok {
						prop, _ := ord["proposed_tokens"].(float64)
						accRate, _ := ord["acceptance_rate"].(float64)
						if prop > 0 && accRate < 0.4 {
							orderBoost += (0.4 - accRate)
						}
					}
				}
			}
		}
	}

	for _, c := range clusters {
		if len(c.Edits) == 0 {
			report.SuppressedCount++
			continue
		}
		byFile := map[string][]ByteEdit{}
		hotWeight := 1.0
		for _, ed := range c.Edits {
			byFile[ed.File] = append(byFile[ed.File], ed)
			if analytics != nil && analytics.HotFiles[ed.File] > hotWeight {
				hotWeight = analytics.HotFiles[ed.File]
			}
		}

		afterSeqs := make([][]int, 0, len(res.Files))
		valid := true
		for _, f := range res.Files {
			raw, ok := fileContents[f.RelPath]
			if !ok {
				continue
			}
			eds := byFile[f.RelPath]
			if len(eds) == 0 {
				afterSeqs = append(afterSeqs, baseSeqs[f.RelPath][0])
				continue
			}
			patched, err := ApplyEditsToBytes(raw, eds)
			if err != nil {
				valid = false
				break
			}
			afterSeqs = append(afterSeqs, tok.Encode(string(patched)))
		}
		if !valid {
			report.SuppressedCount++
			continue
		}
		afterTbl := NewSimNgramTable(3, 8)
		after := afterTbl.Replay(afterSeqs)
		saved := after.SavedDecodeSteps - before.SavedDecodeSteps
		if saved <= 0 {
			report.SuppressedCount++
			continue
		}
		c.SimDelta = SimDelta{
			BeforeSteps:      before.SavedDecodeSteps,
			AfterSteps:       after.SavedDecodeSteps,
			SavedDecodeSteps: saved,
			BeforeHitRate:    before.HitRate,
			AfterHitRate:     after.HitRate,
		}
		c.Score = float64(saved) * hotWeight * orderBoost
		report.TotalSavedSteps += saved
		report.Clusters = append(report.Clusters, c)
	}

	sort.Slice(report.Clusters, func(i, j int) bool {
		if report.Clusters[i].Score != report.Clusters[j].Score {
			return report.Clusters[i].Score > report.Clusters[j].Score
		}
		return report.Clusters[i].ID < report.Clusters[j].ID
	})
	return report
}
