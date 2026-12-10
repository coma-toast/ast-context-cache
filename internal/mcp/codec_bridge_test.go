package mcp

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/codec"
	astcontext "github.com/coma-toast/ast-context-cache/internal/context"
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/embedder"
	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/handoff"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/search"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

func setupMultiFileCodecMCPTest(t *testing.T) string {
	t.Helper()
	t.Setenv("AST_MCP_TIER", "complete")
	origCfg := GetConfig()
	SetConfig(DefaultConfig())
	t.Cleanup(func() { SetConfig(origCfg) })
	setFlagEnvs(t, map[string]string{"AST_FEATURE_SYMBOL_CODEC": "false"})

	project := t.TempDir()
	subDir := filepath.Join(project, "internal", "dashboard", "components")
	require.NoError(t, os.MkdirAll(subDir, 0o755))

	past := time.Now().Add(-time.Hour)
	for i := 0; i < 10; i++ {
		file := filepath.Join(subDir, fmt.Sprintf("widget_%d.go", i))
		src := fmt.Sprintf(`package components

import (
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
)

// RenderWidget%d computes dashboard widget state safely.
func RenderWidget%d(id string) (string, error) {
	if id == "" {
		return "", errs.WrapMessage("missing widget identifier for dashboard", db.ErrNotFound)
	}
	if len(id) > 64 {
		return "", errs.WrapMessage("widget identifier exceeds limit", db.ErrNotFound)
	}
	return "ok:" + id, nil
}
`, i, i)
		require.NoError(t, os.WriteFile(file, []byte(src), 0o644))
		require.NoError(t, os.Chtimes(file, past, past))
	}

	_, err := indexer.IndexDirectory(project, project)
	require.NoError(t, err)
	t.Cleanup(func() { watcher.DeleteWatcher(project) })
	t.Cleanup(db.FlushWriteBuffers)

	emb := embedder.NewHashEmbedder(search.VectorDims)
	prevEmb, prevCtxEmb := GetEmbedder(), astcontext.Emb
	SetEmbedder(emb)
	astcontext.Emb = emb
	t.Cleanup(func() {
		SetEmbedder(prevEmb)
		astcontext.Emb = prevCtxEmb
	})
	indexer.EmbedDirectorySymbols(emb, project, project)
	return project
}

func TestMCPSymbolCodecEndToEnd(t *testing.T) {
	project := setupMultiFileCodecMCPTest(t)

	// Disabled by default: output stays completely raw.
	require.False(t, flags.Enabled(flags.KeySymbolCodec))
	rawRes := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget",
		"project_path": project,
		"session_id":   "codec-off-s1",
		"limit":        10,
		"token_budget": 4000,
	})
	require.False(t, rawRes.isErr)
	assert.NotContains(t, rawRes.text, "[codec:")
	assert.Contains(t, rawRes.text, "internal/dashboard/components/widget_")

	// Enable feature_symbol_codec via env + flags.Reload so TestMain's shared DB stays clean.
	setFlagEnvs(t, map[string]string{"AST_FEATURE_SYMBOL_CODEC": "true"})

	// Turn 1 (skeleton): emits [codec: ...] delta legend + symbol-encoded body, with stats in _meta.
	enc1 := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget",
		"project_path": project,
		"session_id":   "codec-on-s1",
		"mode":         "skeleton",
		"limit":        15,
		"token_budget": 6000,
	})
	require.False(t, enc1.isErr)
	assert.Contains(t, enc1.text, "[codec:")
	statsMeta, ok := enc1.meta[metaStatsKey].(map[string]any)
	require.True(t, ok, "expected stats in _meta")
	assert.Greater(t, statsMeta["codec_entries"], float64(0))
	assert.Greater(t, statsMeta["codec_delta_entries"], float64(0))

	dec1, changed1, err := codec.DefaultStore.DecodeForSession("codec-on-s1", enc1.text)
	require.NoError(t, err)
	assert.True(t, changed1)
	assert.Contains(t, dec1, "internal/dashboard/components/widget_")

	// Turn 2 (new query in same session so dedup doesn't empty results): already-emitted
	// legend entries must NOT be re-emitted.
	enc2 := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget9",
		"project_path": project,
		"session_id":   "codec-on-s1",
		"limit":        10,
		"token_budget": 4000,
	})
	require.False(t, enc2.isErr)
	stats2, ok := enc2.meta[metaStatsKey].(map[string]any)
	require.True(t, ok)
	if deltaCount, _ := stats2["codec_delta_entries"].(float64); deltaCount == 0 {
		assert.NotContains(t, enc2.text, "[codec:")
	}

	// Symbol-native input: pass encoded path to get_file_context!
	snap, hasEntries, err := codec.DefaultStore.SnapshotForSession("codec-on-s1")
	require.NoError(t, err)
	require.True(t, hasEntries)
	cb := codec.LoadSnapshot(snap)
	symPath := cb.EncodePath("internal/dashboard/components/widget_0.go")
	require.NotEqual(t, "internal/dashboard/components/widget_0.go", symPath, "expected directory prefix to be encoded")
	fc := callCodeTool(t, "get_file_context", map[string]any{
		"file":         symPath,
		"project_path": project,
		"session_id":   "codec-on-s1",
		"mode":         "full",
	})
	require.False(t, fc.isErr, "get_file_context with symbol path %q failed: %s", symPath, fc.text)
	decFC, _, err := codec.DefaultStore.DecodeForSession("codec-on-s1", fc.text)
	require.NoError(t, err)
	assert.Contains(t, decFC, "RenderWidget0")

	// output=json must NOT be symbol-encoded (preserves execute_code compatibility).
	jsonRes := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget",
		"project_path": project,
		"session_id":   "codec-json-s1",
		"output":       "json",
		"limit":        5,
	})
	require.False(t, jsonRes.isErr)
	assert.NotContains(t, jsonRes.text, "[codec:")
	assert.Contains(t, jsonRes.text, `"results"`)
}

func TestMCPSymbolCodecRepoManifestEndToEnd(t *testing.T) {
	t.Setenv("AST_MCP_TIER", "complete")
	origCfg := GetConfig()
	SetConfig(DefaultConfig())
	t.Cleanup(func() { SetConfig(origCfg) })
	setFlagEnvs(t, map[string]string{"AST_FEATURE_SYMBOL_CODEC": "true"})

	project := t.TempDir()
	manifestYAML := `version: 1
patterns:
  - symbol: "网"
    template: "func $1(w http.ResponseWriter, r *http.Request)"
  - symbol: "标"
    template: "\tw.Header().Set(\"Content-Type\", \"application/json\")"
`
	require.NoError(t, os.WriteFile(filepath.Join(project, ".ast-codec.yaml"), []byte(manifestYAML), 0o644))

	apiFile := filepath.Join(project, "api.go")
	apiSrc := `package demo

import (
	"encoding/json"
	"net/http"
)

func handleAlpha(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"ep": "alpha"})
}

func handleBeta(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"ep": "beta"})
}
`
	require.NoError(t, os.WriteFile(apiFile, []byte(apiSrc), 0o644))
	past := time.Now().Add(-time.Hour)
	require.NoError(t, os.Chtimes(apiFile, past, past))

	_, err := indexer.IndexDirectory(project, project)
	require.NoError(t, err)
	t.Cleanup(func() { watcher.DeleteWatcher(project) })
	t.Cleanup(db.FlushWriteBuffers)

	emb := embedder.NewHashEmbedder(search.VectorDims)
	prevEmb, prevCtxEmb := GetEmbedder(), astcontext.Emb
	SetEmbedder(emb)
	astcontext.Emb = emb
	t.Cleanup(func() {
		SetEmbedder(prevEmb)
		astcontext.Emb = prevCtxEmb
	})
	indexer.EmbedDirectorySymbols(emb, project, project)

	res := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "handleAlpha handleBeta ResponseWriter",
		"project_path": project,
		"session_id":   "codec-manifest-mcp-1",
		"mode":         "full",
		"limit":        10,
		"token_budget": 4000,
	})
	require.False(t, res.isErr)
	assert.Contains(t, res.text, "网($1)=")
	assert.Contains(t, res.text, "网(handleAlpha)")

	dec, changed, err := codec.DefaultStore.DecodeForSession("codec-manifest-mcp-1", res.text)
	require.NoError(t, err)
	assert.True(t, changed)
	assert.Contains(t, dec, "func handleAlpha(w http.ResponseWriter, r *http.Request)")
}

func TestMCPSymbolCodecHandoffChildReceivesLegend(t *testing.T) {
	project := setupMultiFileCodecMCPTest(t)
	setFlagEnvs(t, map[string]string{
		"AST_FEATURE_SYMBOL_CODEC": "true",
		"AST_FEATURE_HANDOFF":      "true",
	})
	ctx, cancel := context.WithCancel(context.Background())
	prevHandoff := handoff.Default()
	handoff.Start(ctx, nil)
	t.Cleanup(func() {
		cancel()
		handoff.SetDefault(prevHandoff)
	})

	parentSID := "codec-parent-handoff-1"
	parentRes := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget",
		"project_path": project,
		"session_id":   parentSID,
		"mode":         "skeleton",
		"limit":        8,
		"token_budget": 4000,
	})
	require.False(t, parentRes.isErr)
	require.Contains(t, parentRes.text, "[codec:")
	parentStats, _ := parentRes.meta[metaStatsKey].(map[string]any)
	seededTotal, _ := parentStats["codec_entries"].(float64)
	require.Greater(t, seededTotal, float64(0))

	created := mustCall(t, toolHandoff, map[string]any{
		"action":       "create",
		"session_id":   parentSID,
		"project_path": project,
		"brief":        "Implement RenderWidget extension",
	})
	hofRef, _ := created["handoff"].(string)
	require.NotEmpty(t, hofRef)

	opened := mustCall(t, toolOpenHandoff, map[string]any{
		"handoff":      hofRef,
		"project_path": project,
	})
	childSID, _ := opened["session_id"].(string)
	require.NotEmpty(t, childSID)
	codecLegend, _ := opened["codec_legend"].(string)
	assert.Contains(t, codecLegend, "[codec:")
	// Extract seeded symbols from open_handoff's legend (e.g. "①=...").
	trimmedLeg := strings.TrimSuffix(strings.TrimPrefix(codecLegend, "[codec: "), "]")
	var seededDefs []string
	for _, part := range strings.Split(trimmedLeg, " | ") {
		if eq := strings.IndexByte(part, '='); eq > 0 {
			seededDefs = append(seededDefs, part[:eq+1])
		}
	}
	require.NotEmpty(t, seededDefs)

	// Child's next code tool call must not re-emit any entry already seeded on open_handoff.
	childRes := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "RenderWidget",
		"project_path": project,
		"session_id":   childSID,
		"mode":         "skeleton",
		"limit":        8,
		"token_budget": 4000,
	})
	require.False(t, childRes.isErr)
	childStats, _ := childRes.meta[metaStatsKey].(map[string]any)
	childTotal, _ := childStats["codec_entries"].(float64)
	childDelta, _ := childStats["codec_delta_entries"].(float64)
	assert.Equal(t, childTotal-seededTotal, childDelta)
	for _, defPrefix := range seededDefs {
		assert.NotContains(t, childRes.text, defPrefix)
	}
	// A follow-up call inside the child that introduces no new repeatable patterns emits
	// zero delta entries and omits the [codec:] header, while symbols remain decodable.
	childRes2 := callCodeTool(t, "get_context_capsule", map[string]any{
		"query":        "nonexistent_xyz_no_match",
		"project_path": project,
		"session_id":   childSID,
		"mode":         "skeleton",
		"limit":        8,
		"token_budget": 4000,
	})
	require.False(t, childRes2.isErr)
	childStats2, _ := childRes2.meta[metaStatsKey].(map[string]any)
	assert.Equal(t, float64(0), childStats2["codec_delta_entries"])
	assert.NotContains(t, childRes2.text, "[codec:")

	decChild, _, err := codec.DefaultStore.DecodeForSession(codec.DefaultStore.ResolveSessionKey(childSID), childRes.text)
	require.NoError(t, err)
	assert.Contains(t, decChild, "internal/dashboard/components/widget_0.go")
}
