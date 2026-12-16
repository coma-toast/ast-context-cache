package dashboard

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/flags"
	"github.com/coma-toast/dragonfly/internal/indexer"
	"github.com/coma-toast/dragonfly/internal/trail"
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

func serverPortFromURL(t *testing.T, rawURL string) int {
	t.Helper()
	u, err := url.Parse(rawURL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)
	return port
}

func writeTempOMLXSettings(t *testing.T, port int, apiKey string, tlsEnabled bool) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "settings.json")
	payload := map[string]any{
		"server": map[string]any{"port": port},
		"tls":    map[string]any{"enabled": tlsEnabled, "port": 8443},
		"auth":   map[string]any{"api_key": apiKey},
	}
	b, err := json.Marshal(payload)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, b, 0o600))
	return path
}

func TestEngineAutofillEndpoint(t *testing.T) {
	h := setupFlagsAPI(t)

	const secretKey = "omlx-super-secret-token-xyz"
	var mu sync.Mutex
	statusCode := http.StatusOK
	var seenAuthHeader string

	mockEngine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		code := statusCode
		seenAuthHeader = r.Header.Get("Authorization")
		mu.Unlock()
		w.WriteHeader(code)
	}))
	defer mockEngine.Close()

	port := serverPortFromURL(t, mockEngine.URL)
	settingsPath := writeTempOMLXSettings(t, port, secretKey, false)
	t.Setenv("OMLX_SETTINGS_PATH", settingsPath)
	expectedURL := fmt.Sprintf("http://127.0.0.1:%d", port)

	// 1. Unsupported HTTP method returns 405.
	reqMethod := httptest.NewRequest(http.MethodDelete, "/api/engine/autofill", nil)
	reqMethod.Host = "127.0.0.1:7830"
	recMethod := httptest.NewRecorder()
	h.ServeHTTP(recMethod, reqMethod)
	assert.Equal(t, http.StatusMethodNotAllowed, recMethod.Code)

	// 2. GET is read-only: detects running engine and key without writing DB.
	reqGet := httptest.NewRequest(http.MethodGet, "/api/engine/autofill", nil)
	reqGet.Host = "127.0.0.1:7830"
	recGet := httptest.NewRecorder()
	h.ServeHTTP(recGet, reqGet)
	require.Equal(t, http.StatusOK, recGet.Code)
	assert.NotContains(t, recGet.Body.String(), secretKey)

	var getResp engineAutofillResponse
	require.NoError(t, json.Unmarshal(recGet.Body.Bytes(), &getResp))
	assert.True(t, getResp.Detected)
	assert.True(t, getResp.Running)
	assert.Equal(t, expectedURL, getResp.EngineURL)
	assert.True(t, getResp.HasAPIKey)
	assert.False(t, getResp.FilledURL)
	assert.False(t, getResp.FilledAPIKey)
	assert.Equal(t, "omlx_settings", getResp.Source)
	assert.Empty(t, db.GetSetting("dragonfly_engine_url", ""))
	assert.Empty(t, db.GetSetting("dragonfly_engine_api_key", ""))

	mu.Lock()
	assert.Equal(t, "Bearer "+secretKey, seenAuthHeader)
	mu.Unlock()

	// 3. POST when running (200) fills empty url + api_key without leaking api_key.
	reqPost := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", strings.NewReader(`{}`))
	reqPost.Host = "127.0.0.1:7830"
	recPost := httptest.NewRecorder()
	h.ServeHTTP(recPost, reqPost)
	require.Equal(t, http.StatusOK, recPost.Code)
	assert.NotContains(t, recPost.Body.String(), secretKey)

	var postResp engineAutofillResponse
	require.NoError(t, json.Unmarshal(recPost.Body.Bytes(), &postResp))
	assert.True(t, postResp.Detected)
	assert.True(t, postResp.Running)
	assert.Equal(t, expectedURL, postResp.EngineURL)
	assert.True(t, postResp.HasAPIKey)
	assert.True(t, postResp.FilledURL)
	assert.True(t, postResp.FilledAPIKey)
	assert.Equal(t, expectedURL, db.GetSetting("dragonfly_engine_url", ""))
	assert.Equal(t, secretKey, db.GetSetting("dragonfly_engine_api_key", ""))

	// 4. POST with force=false preserves existing settings; 401 still counts as running.
	require.NoError(t, db.SetSetting("dragonfly_engine_url", "http://127.0.0.1:9999"))
	require.NoError(t, db.SetSetting("dragonfly_engine_api_key", "existing-user-key"))
	mu.Lock()
	statusCode = http.StatusUnauthorized
	mu.Unlock()

	reqNoForce := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", strings.NewReader(`{"force":false}`))
	reqNoForce.Host = "127.0.0.1:7830"
	recNoForce := httptest.NewRecorder()
	h.ServeHTTP(recNoForce, reqNoForce)
	require.Equal(t, http.StatusOK, recNoForce.Code)
	assert.NotContains(t, recNoForce.Body.String(), secretKey)

	var noForceResp engineAutofillResponse
	require.NoError(t, json.Unmarshal(recNoForce.Body.Bytes(), &noForceResp))
	assert.True(t, noForceResp.Detected)
	assert.True(t, noForceResp.Running)
	assert.False(t, noForceResp.FilledURL)
	assert.False(t, noForceResp.FilledAPIKey)
	assert.Equal(t, "http://127.0.0.1:9999", db.GetSetting("dragonfly_engine_url", ""))
	assert.Equal(t, "existing-user-key", db.GetSetting("dragonfly_engine_api_key", ""))

	// 5. POST with force=true overwrites existing settings (also test 403 treated as running).
	mu.Lock()
	statusCode = http.StatusForbidden
	mu.Unlock()

	reqForce := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", strings.NewReader(`{"force":true}`))
	reqForce.Host = "127.0.0.1:7830"
	recForce := httptest.NewRecorder()
	h.ServeHTTP(recForce, reqForce)
	require.Equal(t, http.StatusOK, recForce.Code)
	assert.NotContains(t, recForce.Body.String(), secretKey)

	var forceResp engineAutofillResponse
	require.NoError(t, json.Unmarshal(recForce.Body.Bytes(), &forceResp))
	assert.True(t, forceResp.Detected)
	assert.True(t, forceResp.Running)
	assert.True(t, forceResp.FilledURL)
	assert.True(t, forceResp.FilledAPIKey)
	assert.Equal(t, expectedURL, db.GetSetting("dragonfly_engine_url", ""))
	assert.Equal(t, secretKey, db.GetSetting("dragonfly_engine_api_key", ""))

	// 6. POST when not running does not write settings (even with force=true).
	mockEngine.Close()
	require.NoError(t, db.SetSetting("dragonfly_engine_url", ""))
	require.NoError(t, db.SetSetting("dragonfly_engine_api_key", ""))

	reqDown := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", strings.NewReader(`{"force":true}`))
	reqDown.Host = "127.0.0.1:7830"
	recDown := httptest.NewRecorder()
	h.ServeHTTP(recDown, reqDown)
	require.Equal(t, http.StatusOK, recDown.Code)
	assert.NotContains(t, recDown.Body.String(), secretKey)

	var downResp engineAutofillResponse
	require.NoError(t, json.Unmarshal(recDown.Body.Bytes(), &downResp))
	assert.True(t, downResp.Detected)
	assert.False(t, downResp.Running)
	assert.True(t, downResp.HasAPIKey)
	assert.False(t, downResp.FilledURL)
	assert.False(t, downResp.FilledAPIKey)
	assert.Empty(t, db.GetSetting("dragonfly_engine_url", ""))
	assert.Empty(t, db.GetSetting("dragonfly_engine_api_key", ""))
}

func TestEngineAutofillFallbackWhenSettingsAbsent(t *testing.T) {
	h := setupFlagsAPI(t)

	missingPath := filepath.Join(t.TempDir(), "does-not-exist.json")
	t.Setenv("OMLX_SETTINGS_PATH", missingPath)

	fallbackSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		http.NotFound(w, r)
	}))
	defer fallbackSrv.Close()

	restoreFallback := setLocalEngineFallbackURLForTest(fallbackSrv.URL)
	defer restoreFallback()

	// Fallback running (401) saves URL on POST.
	req := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", nil)
	req.Host = "127.0.0.1:7830"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	var resp engineAutofillResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	assert.True(t, resp.Detected)
	assert.True(t, resp.Running)
	assert.Equal(t, fallbackSrv.URL, resp.EngineURL)
	assert.False(t, resp.HasAPIKey)
	assert.True(t, resp.FilledURL)
	assert.False(t, resp.FilledAPIKey)
	assert.Equal(t, "fallback", resp.Source)
	assert.Equal(t, fallbackSrv.URL, db.GetSetting("dragonfly_engine_url", ""))

	// Fallback stopped -> detected=false, running=false, nothing saved.
	fallbackSrv.Close()
	require.NoError(t, db.SetSetting("dragonfly_engine_url", ""))

	req2 := httptest.NewRequest(http.MethodPost, "/api/engine/autofill", nil)
	req2.Host = "127.0.0.1:7830"
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	require.Equal(t, http.StatusOK, rec2.Code)

	var resp2 engineAutofillResponse
	require.NoError(t, json.Unmarshal(rec2.Body.Bytes(), &resp2))
	assert.False(t, resp2.Detected)
	assert.False(t, resp2.Running)
	assert.Empty(t, resp2.EngineURL)
	assert.False(t, resp2.FilledURL)
	assert.Empty(t, db.GetSetting("dragonfly_engine_url", ""))

	// Default port 8000 when settings.json has port <= 0.
	zeroPortSettings := writeTempOMLXSettings(t, 0, "", false)
	det := detectLocalEngineWith(context.Background(), zeroPortSettings, fallbackSrv.URL)
	assert.True(t, det.Detected)
	assert.Equal(t, "http://127.0.0.1:8000", det.EngineURL)
}
