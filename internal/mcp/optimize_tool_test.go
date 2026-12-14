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
	assert.True(t, hasOpt, "optimize_repo should be registered in GetTools")
	assert.False(t, hasDraft, "get_draft_context must be gated off when feature_dragonfly_engine is false")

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

	raw := handleOptimizeRepo(repo, "")
	var out ngramopt.OptReport
	require.NoError(t, json.Unmarshal([]byte(raw), &out))
	assert.Equal(t, ngramopt.TokenizerModeOfflineFallback, out.TokenizerMode)

	conv := ngramopt.GenerateConventions(out)
	assert.Contains(t, conv.TomlSnippet, "[canonical]")
	assert.Contains(t, conv.AgentsSnippet, "N-gram")
}
