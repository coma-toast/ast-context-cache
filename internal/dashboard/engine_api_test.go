package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/trail"
)

// No t.Parallel: mutates db globals, flags snapshot, and engine prewarm hook state.

func TestEngineStatsAndDraftContextStandaloneAndConnected(t *testing.T) {
	h := setupFlagsAPI(t)

	// 1. Standalone (feature_dragonfly_engine=false): zero errors, enabled=false.
	req := httptest.NewRequest(http.MethodGet, "/api/engine/stats", nil)
	req.Host = "127.0.0.1:7830"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	var disabledStats engineStatsAPIResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &disabledStats))
	assert.False(t, disabledStats.Enabled)
	assert.False(t, disabledStats.Connected)

	reqDraft := httptest.NewRequest(http.MethodGet, "/api/engine/draft-context?session_id=s1", nil)
	reqDraft.Host = "127.0.0.1:7830"
	recDraft := httptest.NewRecorder()
	h.ServeHTTP(recDraft, reqDraft)
	require.Equal(t, http.StatusOK, recDraft.Code)

	var disabledDraft engineDraftContextResponse
	require.NoError(t, json.Unmarshal(recDraft.Body.Bytes(), &disabledDraft))
	assert.False(t, disabledDraft.Enabled)
	assert.Empty(t, disabledDraft.ASTDraftTexts)

	// 2. Connected mock Dragonfly Engine + feature_dragonfly_engine=true.
	var mu sync.Mutex
	var prewarmPayloads []map[string]any
	mockEngine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/admin/api/ngram/stats":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"enabled": true,
				"mode":    "dynamic",
				"totals": map[string]any{
					"entries":            42,
					"hits":               18,
					"accepted_tokens":    64,
					"proposed_tokens":    80,
					"saved_decode_steps": 22,
					"hit_rate":           0.8,
				},
				"loaded_vocabs": map[string]string{"qwen4": "vk_abc"},
			})
		case r.Method == http.MethodPost && r.URL.Path == "/admin/api/ngram/prewarm":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			prewarmPayloads = append(prewarmPayloads, body)
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status":           "ok",
				"entries_added":    2,
				"ingested_entries": 2,
				"total_entries":    44,
			})
		case r.Method == http.MethodPost && r.URL.Path == "/admin/api/ngram/stats/reset":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status":       "ok",
				"tables_reset": 1,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockEngine.Close()

	require.NoError(t, db.SetSetting("dragonfly_engine_url", mockEngine.URL))
	require.NoError(t, db.SetSetting(flags.KeyDragonflyEngine, "true"))
	flags.Reload()

	// Seed indexed project + session trail.
	projDir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(projDir, ".gitignore"), []byte("ignored.go\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(projDir, ".env"), []byte("SECRET_KEY=hunter2\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(projDir, "ignored.go"), []byte("package main\nfunc ignoredSecretHelper() {}\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(projDir, "main.go"), []byte("package main\n\nfunc buildSessionContext() string {\n\treturn \"ok\"\n}\n"), 0o644))

	_, err := db.IndexDB.Exec(
		`INSERT INTO symbols (project_path, file, name, kind, skeleton, start_line, end_line) VALUES (?, ?, ?, ?, ?, ?, ?)`,
		projDir, "main.go", "buildSessionContext", "function", "func buildSessionContext() string", 3, 5,
	)
	require.NoError(t, err)
	trail.Record(trail.Entry{
		SessionID:   "s1",
		Tool:        "capsule",
		Query:       "session context",
		ProjectPath: projDir,
		HitCount:    1,
		TopHits:     []string{trail.HitRef("main.go", "buildSessionContext", 3)},
		At:          time.Now(),
	})

	// Query /api/engine/stats.
	req2 := httptest.NewRequest(http.MethodGet, "/api/engine/stats", nil)
	req2.Host = "127.0.0.1:7830"
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	require.Equal(t, http.StatusOK, rec2.Code)

	var statsResp engineStatsAPIResponse
	require.NoError(t, json.Unmarshal(rec2.Body.Bytes(), &statsResp))
	assert.True(t, statsResp.Enabled)
	assert.True(t, statsResp.Connected)
	assert.Equal(t, "connected", statsResp.Mode)
	assert.Equal(t, "vk_abc", statsResp.LoadedVocabs["qwen4"])

	// Query /api/engine/draft-context.
	reqDraft2 := httptest.NewRequest(http.MethodGet, "/api/engine/draft-context?session_id=s1&project_path="+projDir, nil)
	reqDraft2.Host = "127.0.0.1:7830"
	recDraft2 := httptest.NewRecorder()
	h.ServeHTTP(recDraft2, reqDraft2)
	require.Equal(t, http.StatusOK, recDraft2.Code)

	var draftResp engineDraftContextResponse
	require.NoError(t, json.Unmarshal(recDraft2.Body.Bytes(), &draftResp))
	assert.True(t, draftResp.Enabled)
	assert.NotEmpty(t, draftResp.NgramRepoID)
	require.NotEmpty(t, draftResp.ASTDraftTexts)
	assert.Contains(t, strings.Join(draftResp.ASTDraftTexts, "\n"), "buildSessionContext")

	// 3. Debounced watcher prewarm push excludes .env and .gitignore files.
	restoreDebounce := setEnginePrewarmDebounceForTest(20 * time.Millisecond)
	defer restoreDebounce()
	RegisterEnginePrewarmHook()

	indexer.NotifyIndexCommittedForTest(projDir)
	indexer.NotifyIndexCommittedForTest(projDir)

	require.Eventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(prewarmPayloads) == 1
	}, 2*time.Second, 20*time.Millisecond)

	mu.Lock()
	pushed := prewarmPayloads[0]
	mu.Unlock()
	rawJSON, _ := json.Marshal(pushed)
	joined := string(rawJSON)
	assert.Contains(t, joined, "buildSessionContext")
	assert.NotContains(t, joined, "hunter2")
	assert.NotContains(t, joined, "ignoredSecretHelper")

	// 4. Stats with project_path populates project_repo_id + engine_url, prewarm + reset endpoints work.
	reqProjStats := httptest.NewRequest(http.MethodGet, "/api/engine/stats?project_path="+projDir, nil)
	reqProjStats.Host = "127.0.0.1:7830"
	recProjStats := httptest.NewRecorder()
	h.ServeHTTP(recProjStats, reqProjStats)
	require.Equal(t, http.StatusOK, recProjStats.Code)
	var projStatsResp engineStatsAPIResponse
	require.NoError(t, json.Unmarshal(recProjStats.Body.Bytes(), &projStatsResp))
	assert.Equal(t, mockEngine.URL, projStatsResp.EngineURL)
	assert.Equal(t, safeRepoSlug(projDir), projStatsResp.ProjectRepoID)

	reqPrewarm := httptest.NewRequest(http.MethodPost, "/api/engine/prewarm", strings.NewReader(`{"project_path":`+mustJSON(t, projDir)+`}`))
	reqPrewarm.Host = "127.0.0.1:7830"
	recPrewarm := httptest.NewRecorder()
	h.ServeHTTP(recPrewarm, reqPrewarm)
	require.Equal(t, http.StatusOK, recPrewarm.Code)
	var prewarmResp enginePrewarmAPIResponse
	require.NoError(t, json.Unmarshal(recPrewarm.Body.Bytes(), &prewarmResp))
	assert.Equal(t, "ok", prewarmResp.Status)
	assert.True(t, prewarmResp.Connected)
	assert.Equal(t, 44, prewarmResp.TotalEntries)
	assert.GreaterOrEqual(t, prewarmResp.TextsSent, 1)

	reqReset := httptest.NewRequest(http.MethodPost, "/api/engine/reset", strings.NewReader(`{"repo_id":"demo","clear_entries":true}`))
	reqReset.Host = "127.0.0.1:7830"
	recReset := httptest.NewRecorder()
	h.ServeHTTP(recReset, reqReset)
	require.Equal(t, http.StatusOK, recReset.Code)
	var resetResp engineResetResponse
	require.NoError(t, json.Unmarshal(recReset.Body.Bytes(), &resetResp))
	assert.Equal(t, "ok", resetResp.Status)
	assert.True(t, resetResp.Connected)
	assert.Equal(t, 1, resetResp.TablesReset)
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	require.NoError(t, err)
	return string(b)
}
