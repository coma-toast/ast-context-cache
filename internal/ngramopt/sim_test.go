package ngramopt

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
)

func TestSelectCanonicalAndCollisionGuard(t *testing.T) {
	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)
	assert.Equal(t, TokenizerModeOfflineFallback, tok.Mode())

	ids := tok.Encode("func buildConfig() {}")
	assert.NotEmpty(t, ids)

	// Override in .ngram-opt.toml wins over majority.
	cfg := RepoOptConfig{
		Canonical: map[string]string{
			"cfg": "settings",
		},
	}
	variants := []VariantStat{
		{Name: "cfg", Count: 10},
		{Name: "config", Count: 2},
	}
	assert.Equal(t, "settings", SelectCanonical(variants, cfg, tok))

	// Without override: majority wins.
	cfgEmpty := RepoOptConfig{}
	assert.Equal(t, "cfg", SelectCanonical(variants, cfgEmpty, tok))

	// Tie on frequency: fewest BPE tokens wins.
	tied := []VariantStat{
		{Name: "configuration_object_wrapper", Count: 4},
		{Name: "ctx", Count: 4},
	}
	assert.Equal(t, "ctx", SelectCanonical(tied, cfgEmpty, tok))

	// Collision guard: renaming cfg -> config in a scope that already declares config is skipped.
	res := ExtractResult{
		RepoRoot: "/tmp/repo",
		Config: RepoOptConfig{
			Canonical: map[string]string{"cfg": "config"},
			Synonyms:  map[string][]string{"config": {"cfg"}},
		},
		LocalSymbols: []SymbolOccurrence{
			{File: "a.go", Language: "go", ScopeID: "fn:a.go:1", Name: "cfg", Kind: "local", StartByte: 10, EndByte: 13, Line: 2},
			{File: "a.go", Language: "go", ScopeID: "fn:a.go:1", Name: "config", Kind: "local", StartByte: 20, EndByte: 26, Line: 3},
			{File: "b.go", Language: "go", ScopeID: "fn:b.go:1", Name: "cfg", Kind: "local", StartByte: 10, EndByte: 13, Line: 2},
		},
		ScopeNames: map[string][]string{
			"fn:a.go:1": {"cfg", "config"},
			"fn:b.go:1": {"cfg"},
		},
	}
	clusters := DetectClusters(res, res.Config, tok, nil)
	var syn *CandidateCluster
	for i := range clusters {
		if clusters[i].Kind == ClusterSynonymLocal {
			syn = &clusters[i]
			break
		}
	}
	require.NotNil(t, syn)
	for _, ed := range syn.Edits {
		assert.NotEqual(t, "a.go", ed.File, "collision scope a.go must be skipped")
	}
	require.Len(t, syn.Edits, 1)
	assert.Equal(t, "b.go", syn.Edits[0].File)
}

func TestSimNgramTableAndAnalyticsRanker(t *testing.T) {
	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)

	// Build a fixture with repeated synonym drift across files:
	// hot.go (hot in trail) uses `cfg` repeatedly; cold.go uses `conf` once;
	// neutral.go has identical single-token occurrences with zero gain.
	tmpDir := t.TempDir()
	hotSrc := []byte("package p\nfunc f1(config int) int { return config + config }\nfunc f2(config int) int { return config + 1 }\n")
	coldSrc := []byte("package p\nfunc g1(cfg int) int { return cfg + cfg }\nfunc g2(conf int) int { return conf + 1 }\n")
	require.NoError(t, os.WriteFile(filepath.Join(tmpDir, "hot.go"), hotSrc, 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(tmpDir, "cold.go"), coldSrc, 0o644))

	res := ExtractResult{
		RepoRoot: tmpDir,
		Config: RepoOptConfig{
			Canonical: map[string]string{"cfg": "config", "conf": "config"},
			Synonyms:  map[string][]string{"config": {"cfg", "conf"}},
		},
		Files: []FileScanEntry{
			{RelPath: "hot.go", AbsPath: filepath.Join(tmpDir, "hot.go"), Language: "go"},
			{RelPath: "cold.go", AbsPath: filepath.Join(tmpDir, "cold.go"), Language: "go"},
		},
		LocalSymbols: []SymbolOccurrence{
			{File: "hot.go", Language: "go", ScopeID: "fn:hot:1", Name: "config", Kind: "param", StartByte: 18, EndByte: 24, Line: 2},
			{File: "cold.go", Language: "go", ScopeID: "fn:cold:1", Name: "cfg", Kind: "param", StartByte: 18, EndByte: 21, Line: 2},
			{File: "cold.go", Language: "go", ScopeID: "fn:cold:1", Name: "cfg", Kind: "local", StartByte: 40, EndByte: 43, Line: 2},
			{File: "cold.go", Language: "go", ScopeID: "fn:cold:1", Name: "cfg", Kind: "local", StartByte: 46, EndByte: 49, Line: 2},
			{File: "cold.go", Language: "go", ScopeID: "fn:cold:2", Name: "conf", Kind: "param", StartByte: 60, EndByte: 64, Line: 3},
			{File: "cold.go", Language: "go", ScopeID: "fn:cold:2", Name: "conf", Kind: "local", StartByte: 83, EndByte: 87, Line: 3},
		},
		ScopeNames: map[string][]string{
			"fn:hot:1":  {"config"},
			"fn:cold:1": {"cfg"},
			"fn:cold:2": {"conf"},
		},
	}

	analytics := &AnalyticsContext{
		HotFiles: map[string]float64{"hot.go": 3.0},
		EngineStats: &engineclient.StatsResponse{
			Connected: true,
			Mode:      "dynamic",
			Repos: []map[string]any{
				{
					"repo_id": "sim",
					"by_order": map[string]any{
						"4": map[string]any{"entries": 10.0, "hits": 2.0, "proposed_tokens": 20.0, "accepted_tokens": 4.0, "acceptance_rate": 0.2},
					},
				},
			},
		},
	}

	// Simulate table directly on 3..8-grams.
	tbl := NewSimNgramTable(3, 8)
	ids := tok.Encode(string(hotSrc))
	tbl.Ingest(ids)
	assert.NotEmpty(t, tbl.Match(ids[:4]))

	// ScoreAndRank returns positive-gain clusters, suppresses zero/negative gain, and labels offline_fallback.
	zeroCluster := CandidateCluster{
		ID:            "zero_gain",
		Kind:          ClusterSynonymLocal,
		CanonicalName: "noop",
		Edits: []ByteEdit{
			{File: "cold.go", StartByte: 0, EndByte: 0, OldText: "", NewText: ""},
		},
	}
	clusters := DetectClusters(res, res.Config, tok, analytics)
	clusters = append(clusters, zeroCluster)

	report := ScoreAndRank(clusters, res, tok, analytics)
	assert.Equal(t, TokenizerModeOfflineFallback, report.TokenizerMode)
	require.NotEmpty(t, report.Clusters)
	for _, c := range report.Clusters {
		assert.Greater(t, c.SimDelta.SavedDecodeSteps, 0)
		assert.NotEqual(t, "zero_gain", c.ID)
	}
	assert.GreaterOrEqual(t, report.SuppressedCount, 1)
}
