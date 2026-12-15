package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/ngramopt"
)

func TestOptimizeRepoAndGetDraftContextMCPTools(t *testing.T) {
	for _, f := range flags.All() {
		t.Setenv(f.Env, "")
	}
	t.Cleanup(flags.Reload)
	dbtest.Init(t)
	flags.Reload()

	// get_draft_context is gated off by default; optimize_repo is always available.
	cfg := ServerConfig{ActiveTier: TierComplete, CodeMode: true}
	hasOpt := false
	hasDraft := false
	for _, tool := range FilterTools(cfg) {
		if tool.Name == "optimize_repo" {
			hasOpt = true
		}
		if tool.Name == "get_draft_context" {
			hasDraft = true
		}
	}
	assert.True(t, hasOpt, "optimize_repo should be registered in GetTools standalone without Engine")
	assert.False(t, hasDraft, "get_draft_context must be gated off when feature_dragonfly_engine is false")

	// Turning feature_ngram_optimizer off hides optimize_repo while Engine flag remains independent.
	require.NoError(t, flags.Set(flags.KeyNgramOptimizer, false))
	hasOptDisabled := false
	for _, tool := range FilterTools(cfg) {
		if tool.Name == "optimize_repo" {
			hasOptDisabled = true
		}
	}
	assert.False(t, hasOptDisabled, "optimize_repo must be hidden when feature_ngram_optimizer is false")
	require.NoError(t, flags.Set(flags.KeyNgramOptimizer, true))

	require.NoError(t, db.SetSetting(flags.KeyDragonflyEngine, "true"))
	flags.Reload()
	hasDraftEnabled := false
	for _, tool := range FilterTools(cfg) {
		if tool.Name == "get_draft_context" {
			hasDraftEnabled = true
		}
	}
	assert.True(t, hasDraftEnabled, "get_draft_context should be enabled when feature_dragonfly_engine is true")

	// Run handleOptimizeRepo on a fixture repo and verify tokenizer_mode + conventions output.
	repo := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(repo, "a.go"), []byte("package p\nfunc f1(config int) int { return config + config }\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(repo, "b.go"), []byte("package p\nfunc f2(cfg int) int { return cfg + cfg }\nfunc f3(conf int) int { return conf + 1 }\n"), 0o644))

	raw := handleOptimizeRepo(repo, "", false)
	var out ngramopt.OptReport
	require.NoError(t, json.Unmarshal([]byte(raw), &out))
	assert.Equal(t, ngramopt.TokenizerModeOfflineFallback, out.TokenizerMode)

	conv := ngramopt.GenerateConventions(out)
	assert.Contains(t, conv.TomlSnippet, "[canonical]")
	assert.Contains(t, conv.AgentsSnippet, "N-gram")

	// Exported signature unification requires opt-in includeExported=true.
	pubRepo := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(pubRepo, "pub.go"), []byte(`package p
func GetAccount(id string) string { return id }
func GetSession(id string) string { return id }
func FetchUser(id string) string { return id }
func FetchOrder(id string) string { return id }
func Run() string {
	return GetAccount("a") + GetSession("a") + FetchUser("a") + FetchUser("a") + FetchOrder("a") + FetchOrder("a")
}
`), 0o644))
	rawDefault := handleOptimizeRepo(pubRepo, "", false)
	var repDefault ngramopt.OptReport
	require.NoError(t, json.Unmarshal([]byte(rawDefault), &repDefault))
	for _, c := range repDefault.Clusters {
		assert.False(t, c.IncludesExported)
	}
	rawOptIn := handleOptimizeRepo(pubRepo, "", true)
	var repOptIn ngramopt.OptReport
	require.NoError(t, json.Unmarshal([]byte(rawOptIn), &repOptIn))
	foundExported := false
	for _, c := range repOptIn.Clusters {
		if c.IncludesExported {
			foundExported = true
		}
	}
	assert.True(t, foundExported)
}
