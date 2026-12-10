package codec

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

// fakeConceptEmbedder is a pure-Go offline semantic embedder for unit tests inside internal/codec
// (keeping internal/codec free of ONNX CGO dependencies).
type fakeConceptEmbedder struct {
	buckets map[string][]string
}

func newFakeConceptEmbedder() *fakeConceptEmbedder {
	return &fakeConceptEmbedder{
		buckets: map[string][]string{
			"auth_jwt":     {"jwt", "bearer", "authenticate", "credentials", "auth"},
			"sqlite_store": {"sqlite", "database", "persist", "records", "table"},
			"no_pr_merge":  {"merge", "pull", "request", "pr"},
			"worktree":     {"worktree", "wtg", "isolated", "branch", "clone"},
			"retry":        {"retry", "retries", "backoff", "exponential"},
			"compaction":   {"offload", "compaction", "context", "bulky"},
			"unrelated":    {"timeout", "latency", "deadline", "socket"},
		},
	}
}

func (f *fakeConceptEmbedder) Embed(texts []string) ([][]float32, error) {
	order := []string{"auth_jwt", "sqlite_store", "no_pr_merge", "worktree", "retry", "compaction", "unrelated"}
	out := make([][]float32, len(texts))
	for i, t := range texts {
		vec := make([]float32, len(order)+8)
		words := conceptKeywords(t)
		wordSet := make(map[string]bool, len(words))
		for _, w := range words {
			wordSet[w] = true
		}
		for bi, b := range order {
			for _, kw := range f.buckets[b] {
				if wordSet[kw] {
					vec[bi] += 1.0
				}
			}
		}
		// Add small lexical spread so completely unknown phrases stay orthogonal.
		for _, w := range words {
			h := int(w[0]) % 8
			vec[len(order)+h] += 0.1
		}
		out[i] = normalizeL2Copy(vec)
	}
	return out, nil
}

func TestConceptRunePoolsSingleToken(t *testing.T) {
	for _, op := range LogicOpRunes {
		assert.Equal(t, 1, tokens.Count(op), "logic operator %q must be 1 BPE token", op)
	}
	for _, r := range CJKRunePool() {
		assert.Equal(t, 1, tokens.Count(r), "CJK rune %q must be 1 BPE token", r)
	}
}

func TestConceptBookClusteringAndEncodeDecode(t *testing.T) {
	emb := newFakeConceptEmbedder()
	corpus := []string{
		"- Verify JWT bearer token credentials before processing incoming work",
		"- Authenticate incoming requests using JWT bearer auth credentials",
		"- Validate JWT bearer credentials on incoming requests",
		"- Persist session codebook records into SQLite database storage",
		"- Save codebook entries inside the SQLite database table",
		"- Write session codebook records to SQLite database",
		"- Never merge pull requests automatically on behalf of the user",
		"- Do not merge pull requests without explicit human action",
		"- Never merge any pull request automatically in CI or agent loops",
	}

	for _, alpha := range []ConceptAlphabet{
		ConceptAlphabetGreekOpaque,
		ConceptAlphabetLogicMnemonic,
		ConceptAlphabetCJKIdeograph,
	} {
		t.Run(string(alpha), func(t *testing.T) {
			opts := DefaultConceptOptions()
			opts.Alphabet = alpha
			opts.SimilarityThreshold = 0.70
			opts.IncludeLogicOps = true

			cb := NewConceptBook(opts)
			require.NoError(t, cb.ObserveTexts(corpus, emb))
			entries := cb.Entries()
			require.GreaterOrEqual(t, len(entries), 3, "expected 3 concept clusters")

			leg := cb.Legend()
			assert.Contains(t, leg, "[concepts:")
			assert.Equal(t, len(entries), func() int { _, n := cb.DeltaLegend(); return n }())
			cb.MarkEmitted()
			_, nAfter := cb.DeltaLegend()
			assert.Equal(t, 0, nAfter)

			// Negated concept must stay distinct and preserve negation prefix.
			hasNegated := false
			for _, e := range entries {
				if e.Negated {
					hasNegated = true
				}
			}
			assert.True(t, hasNegated)

			// Inline code / fenced code blocks must stay untouched verbatim.
			sample := "Rule: Verify JWT bearer token credentials before processing incoming work and persist session codebook records into SQLite database storage. Code: `auth_token := jwt_verify()`."
			encoded, err := cb.EncodeProse(sample, emb)
			require.NoError(t, err)
			assert.Less(t, tokens.Count(encoded), tokens.Count(sample))
			assert.Contains(t, encoded, "`auth_token := jwt_verify()`")

			decoded := cb.DecodeCanonical(encoded)
			assert.Contains(t, decoded, "`auth_token := jwt_verify()`")
			assert.NotContains(t, decoded, "§")
		})
	}
}

func TestConceptPolarityGuardPreventsMergingOppositeMeanings(t *testing.T) {
	emb := newFakeConceptEmbedder()
	labeled := map[string]string{
		"Never merge pull requests automatically":      "forbid_merge",
		"Do not merge pull requests on user behalf":    "forbid_merge",
		"Always merge pull requests after checks pass": "allow_merge",
		"Automatically merge pull requests when green": "allow_merge",
	}
	metrics, err := EvaluateClustering(labeled, emb, 0.70)
	require.NoError(t, err)
	assert.Equal(t, 2, metrics.TruePairsTotal)
	assert.Equal(t, 2, metrics.TruePairsMerged)
	assert.Equal(t, 0, metrics.FalseMerges)
}
