package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/embedder"
	"github.com/coma-toast/dragonfly/internal/hostdisk"
	"github.com/coma-toast/dragonfly/internal/instance"
	"github.com/coma-toast/dragonfly/internal/memory"
	"github.com/coma-toast/dragonfly/internal/realtime"
)

type batchResponse struct {
	Status   string            `json:"status"`
	Values   map[string]string `json:"values"`
	Reloaded bool              `json:"reloaded"`
	Error    string            `json:"error"`
	Field    string            `json:"field"`
	Errors   map[string]string `json:"errors"`
}

// setupSettingsBatch opens a fresh database with no embed env overrides, AST_INSTANCE_NAME set
// to instanceEnv, and counts embedder reloads instead of building one.
func setupSettingsBatch(t *testing.T, instanceEnv string) (http.Handler, *int) {
	t.Helper()
	for _, k := range embedder.SettingKeys() {
		if v, ok := os.LookupEnv(k); ok {
			t.Cleanup(func() { _ = os.Setenv(k, v) })
			os.Unsetenv(k)
		}
	}
	reloads, prev := 0, reloadEmbedder
	reloadEmbedder = func() error {
		reloads++
		return nil
	}
	t.Cleanup(func() { reloadEmbedder = prev })
	return setupInstanceAPI(t, instanceEnv), &reloads
}

func postBatch(t *testing.T, h http.Handler, method, body string) (int, batchResponse) {
	t.Helper()
	req := httptest.NewRequest(method, "/api/settings/batch", strings.NewReader(body))
	req.Host = "127.0.0.1:7830"
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	var out batchResponse
	require.NoError(t, json.Unmarshal(rr.Body.Bytes(), &out), rr.Body.String())
	return rr.Code, out
}

func TestSettingsBatch(t *testing.T) {
	tests := []struct {
		name        string
		instanceEnv string
		method      string
		body        string
		wantCode    int
		wantValues  map[string]string
		wantErrors  []string
		wantStored  map[string]string
		wantReloads int
	}{
		{
			name:       "all valid keys are normalized and stored",
			body:       `{"settings":{"idle_unload_minutes":" 5 ","context_max_notes_session":"10","handoff_max_depth":"3"}}`,
			wantCode:   http.StatusOK,
			wantValues: map[string]string{"idle_unload_minutes": "5", "context_max_notes_session": "10", "handoff_max_depth": "3"},
			wantStored: map[string]string{"idle_unload_minutes": "5", "context_max_notes_session": "10", "handoff_max_depth": "3"},
		},
		{
			name:       "one invalid key writes nothing",
			body:       `{"settings":{"idle_unload_minutes":"7","embed_worker_max":"0"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{"embed_worker_max"},
			wantStored: map[string]string{"idle_unload_minutes": "", "embed_worker_max": ""},
		},
		{
			name:       "every invalid key is reported",
			body:       `{"settings":{"idle_unload_minutes":"-1","watcher_ignore_globs":"not json","index_log_files":"yes","EMBED_BACKEND":"nope"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{"EMBED_BACKEND", "idle_unload_minutes", "index_log_files", "watcher_ignore_globs"},
			wantStored: map[string]string{"idle_unload_minutes": "", "watcher_ignore_globs": "", "index_log_files": "", "EMBED_BACKEND": ""},
		},
		{
			name:        "embed keys reload the embedder once",
			body:        `{"settings":{"EMBED_BACKEND":"http","EMBED_HTTP_URL":"http://batch.example/embed","EMBED_HTTP_BEARER":"s3cret"}}`,
			wantCode:    http.StatusOK,
			wantValues:  map[string]string{"EMBED_BACKEND": "http", "EMBED_HTTP_URL": "http://batch.example/embed", "EMBED_HTTP_BEARER": ""},
			wantStored:  map[string]string{"EMBED_BACKEND": "http", "EMBED_HTTP_URL": "http://batch.example/embed", "EMBED_HTTP_BEARER": "s3cret"},
			wantReloads: 1,
		},
		{
			name:        "embedding device, timeout and dimensions are normalized, stored and reload once",
			body:        `{"settings":{"EMBED_ONNX_PROVIDER":" CPU ","EMBED_REMOTE_TIMEOUT":" 90s ","EMBED_OPENAI_DIMENSIONS":" 1024 ","EMBED_DOCKER_DIMENSIONS":""}}`,
			wantCode:    http.StatusOK,
			wantValues:  map[string]string{"EMBED_ONNX_PROVIDER": "cpu", "EMBED_REMOTE_TIMEOUT": "90s", "EMBED_OPENAI_DIMENSIONS": "1024", "EMBED_DOCKER_DIMENSIONS": ""},
			wantStored:  map[string]string{"EMBED_ONNX_PROVIDER": "cpu", "EMBED_REMOTE_TIMEOUT": "90s", "EMBED_OPENAI_DIMENSIONS": "1024", "EMBED_DOCKER_DIMENSIONS": ""},
			wantReloads: 1,
		},
		{
			name:        "the remote timeout alone rebuilds the embedder",
			body:        `{"settings":{"EMBED_REMOTE_TIMEOUT":"2m"}}`,
			wantCode:    http.StatusOK,
			wantValues:  map[string]string{"EMBED_REMOTE_TIMEOUT": "2m"},
			wantStored:  map[string]string{"EMBED_REMOTE_TIMEOUT": "2m"},
			wantReloads: 1,
		},
		{
			name:       "a bad device, timeout or dimension is refused and nothing is written",
			body:       `{"settings":{"EMBED_ONNX_PROVIDER":"quantum","EMBED_REMOTE_TIMEOUT":"soon","EMBED_OPENAI_DIMENSIONS":"-3","EMBED_DOCKER_DIMENSIONS":"big","OLLAMA_HOST":"http://ollama.example:11434"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{"EMBED_DOCKER_DIMENSIONS", "EMBED_ONNX_PROVIDER", "EMBED_OPENAI_DIMENSIONS", "EMBED_REMOTE_TIMEOUT"},
			wantStored: map[string]string{"EMBED_ONNX_PROVIDER": "", "EMBED_REMOTE_TIMEOUT": "", "OLLAMA_HOST": ""},
		},
		{
			name:       "primary workers are stored and checked against the max in the same batch",
			body:       `{"settings":{"embed_worker_max":"8","EMBED_WORKERS":" 6 "}}`,
			wantCode:   http.StatusOK,
			wantValues: map[string]string{"embed_worker_max": "8", "EMBED_WORKERS": "6"},
			wantStored: map[string]string{"embed_worker_max": "8", "EMBED_WORKERS": "6"},
		},
		{
			name:       "primary workers above the max are refused",
			body:       `{"settings":{"embed_worker_max":"4","EMBED_WORKERS":"6"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{"EMBED_WORKERS"},
			wantStored: map[string]string{"embed_worker_max": "", "EMBED_WORKERS": ""},
		},
		{
			name:       "aux workers checked against the max in the same batch",
			body:       `{"settings":{"embed_aux_worker_max":"4","EMBED_AUX_WORKERS":"6"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{"EMBED_AUX_WORKERS"},
			wantStored: map[string]string{"embed_aux_worker_max": ""},
		},
		{
			name:        "env-locked name is a conflict",
			instanceEnv: "fromenv",
			body:        `{"settings":{"instance_name":"dash"}}`,
			wantCode:    http.StatusConflict,
			wantErrors:  []string{instance.SettingKey},
			wantStored:  map[string]string{instance.SettingKey: ""},
		},
		{
			name:        "override in the same batch unlocks the name",
			instanceEnv: "fromenv",
			body:        `{"settings":{"instance_name":"dash","instance_name_override":"true"}}`,
			wantCode:    http.StatusOK,
			wantValues:  map[string]string{instance.SettingKey: "dash", instance.OverrideKey: "true"},
			wantStored:  map[string]string{instance.SettingKey: "dash", instance.OverrideKey: "true"},
		},
		{
			name:       "host disk health URL is trimmed and stored",
			body:       `{"settings":{"host_disk_health_url":" http://192.168.1.10:9633/metrics "}}`,
			wantCode:   http.StatusOK,
			wantValues: map[string]string{hostdisk.SettingKey: "http://192.168.1.10:9633/metrics"},
			wantStored: map[string]string{hostdisk.SettingKey: "http://192.168.1.10:9633/metrics"},
		},
		{
			name:       "host disk health URL with credentials is refused",
			body:       `{"settings":{"host_disk_health_url":"http://root:hunter2@pve:9633/metrics"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{hostdisk.SettingKey},
			wantStored: map[string]string{hostdisk.SettingKey: ""},
		},
		{
			name:       "host disk health URL must be http or https",
			body:       `{"settings":{"host_disk_health_url":"pve:9633/metrics"}}`,
			wantCode:   http.StatusBadRequest,
			wantErrors: []string{hostdisk.SettingKey},
			wantStored: map[string]string{hostdisk.SettingKey: ""},
		},
		{name: "empty batch", body: `{"settings":{}}`, wantCode: http.StatusBadRequest},
		{name: "bad JSON", body: `{"settings":`, wantCode: http.StatusBadRequest},
		{name: "GET not allowed", method: http.MethodGet, wantCode: http.StatusMethodNotAllowed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h, reloads := setupSettingsBatch(t, tt.instanceEnv)
			method := tt.method
			if method == "" {
				method = http.MethodPost
			}
			code, out := postBatch(t, h, method, tt.body)
			require.Equal(t, tt.wantCode, code, out.Error)
			if tt.wantCode == http.StatusOK {
				assert.Equal(t, "ok", out.Status)
				assert.Equal(t, tt.wantValues, out.Values)
			} else {
				assert.NotEmpty(t, out.Error)
			}
			if tt.wantErrors != nil {
				assert.ElementsMatch(t, tt.wantErrors, keys(out.Errors), out.Errors)
				assert.Equal(t, tt.wantErrors[0], out.Field)
			}
			for k, want := range tt.wantStored {
				assert.Equal(t, want, db.GetSetting(k, ""), k)
			}
			assert.Equal(t, tt.wantReloads, *reloads)
			assert.Equal(t, tt.wantReloads > 0, out.Reloaded)
		})
	}
}

func keys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func TestSettingsSingleKeyRejectsWith4xx(t *testing.T) {
	tests := []struct {
		name, key, value string
		wantCode         int
		wantErr          string
	}{
		{name: "missing key", key: "", value: "x", wantCode: http.StatusBadRequest, wantErr: "key required"},
		{name: "worker max out of range", key: "embed_worker_max", value: "0", wantCode: http.StatusBadRequest, wantErr: "embed_worker_max must be 1–"},
		{name: "probe interval out of range", key: embedder.ProbeIntervalSettingKey, value: "1", wantCode: http.StatusBadRequest, wantErr: "must be 5–600"},
		{name: "host disk URL without scheme", key: hostdisk.SettingKey, value: "pve:9633", wantCode: http.StatusBadRequest, wantErr: "http:// or https://"},
		{name: "host disk URL clears", key: hostdisk.SettingKey, value: "", wantCode: http.StatusOK},
		{name: "valid key saves", key: "query_retention_max_age_days", value: "30", wantCode: http.StatusOK},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h, _ := setupSettingsBatch(t, "")
			code, out := postSetting(t, h, tt.key, tt.value)
			require.Equal(t, tt.wantCode, code, out)
			if tt.wantErr != "" {
				assert.Contains(t, out["error"], tt.wantErr)
				assert.Equal(t, tt.key, out["field"])
				return
			}
			assert.Equal(t, tt.key, out["key"])
			assert.Equal(t, tt.value, out["value"])
		})
	}
}

func TestDashboardSettingsRedactsEmbedSecrets(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_OPENAI_API_KEY":"sk-batch"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	req := httptest.NewRequest(http.MethodGet, "/api/dashboard/settings", nil)
	req.Host = "127.0.0.1:7830"
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	require.Equal(t, http.StatusOK, rr.Code)
	assert.NotContains(t, rr.Body.String(), "sk-batch")
	var data map[string]interface{}
	require.NoError(t, json.Unmarshal(rr.Body.Bytes(), &data))
	assert.Equal(t, true, data["EmbedOpenAIAPIKeySet"])
	assert.Equal(t, false, data["EmbedHTTPBearerSet"])
	assert.Equal(t, "", data["EmbedOpenAIAPIKey"])
}

func TestDashboardSettingsReportsEmbedDeviceAndTimeout(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_ONNX_PROVIDER":"cpu","EMBED_REMOTE_TIMEOUT":"45s","EMBED_DOCKER_DIMENSIONS":"512"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	req := httptest.NewRequest(http.MethodGet, "/api/dashboard/settings", nil)
	req.Host = "127.0.0.1:7830"
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	require.Equal(t, http.StatusOK, rr.Code)
	var data map[string]interface{}
	require.NoError(t, json.Unmarshal(rr.Body.Bytes(), &data))
	assert.Equal(t, "cpu", data["EmbedOnnxProvider"])
	assert.Equal(t, "45s", data["EmbedRemoteTimeout"])
	assert.Equal(t, "512", data["EmbedDockerDimensions"])
}

// swapAuxReload counts aux embedder rebuilds instead of building one.
func swapAuxReload(t *testing.T) *int {
	t.Helper()
	n, prev := 0, reloadAuxEmbedder
	reloadAuxEmbedder = func() error {
		n++
		return nil
	}
	t.Cleanup(func() { reloadAuxEmbedder = prev })
	return &n
}

func TestSettingsBatchRebuildsSecondEmbedderOnce(t *testing.T) {
	tests := []struct {
		name string
		body string
		want int
	}{
		{"its backend and that backend's fields together", `{"settings":{"EMBED_AUX_BACKEND":"ollama","OLLAMA_HOST":"http://big-box:11434","OLLAMA_EMBED_MODEL":"nomic-embed-text"}}`, 1},
		{"its device alone", `{"settings":{"EMBED_AUX_ONNX_PROVIDER":"cpu"}}`, 1},
		{"a field of another backend", `{"settings":{"EMBED_HTTP_URL":"http://x.example/embed"}}`, 0},
		{"only its worker count", `{"settings":{"EMBED_AUX_WORKERS":"2"}}`, 0},
		{"the model directory", `{"settings":{"MODEL_DIR":"/models"}}`, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h, _ := setupSettingsBatch(t, "")
			reloads := swapAuxReload(t)
			code, out := postBatch(t, h, http.MethodPost, tt.body)
			require.Equal(t, http.StatusOK, code, out.Error)
			assert.Equal(t, tt.want, *reloads)
		})
	}
}

func TestSettingsBatchSavesSecondEmbedderProfile(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_AUX_BACKEND":"ollama","OLLAMA_HOST":"http://big-box:11434"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	assert.Equal(t, "http://big-box:11434", loadEmbedProfiles()["ollama"]["OLLAMA_HOST"])
	code, out = postBatch(t, h, http.MethodPost, `{"settings":{"OLLAMA_HOST":"http://bigger-box:11434"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	assert.Equal(t, "http://bigger-box:11434", loadEmbedProfiles()["ollama"]["OLLAMA_HOST"], "a later edit must reach the profile the aux embedder is built from")
}

func TestDashboardSettingsReportsPrimaryWorkers(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	req := httptest.NewRequest(http.MethodGet, "/api/dashboard/settings", nil)
	req.Host = "127.0.0.1:7830"
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	require.Equal(t, http.StatusOK, rr.Code)
	var data map[string]interface{}
	require.NoError(t, json.Unmarshal(rr.Body.Bytes(), &data))
	assert.Contains(t, data, "EmbedWorkers")
}

func TestRedactSecret(t *testing.T) {
	tests := []struct{ name, key, value, msg, want string }{
		{"secret value removed", "EMBED_OPENAI_API_KEY", " sk-1 ", "bad key sk-1 here", "bad key [redacted] here"},
		{"plain key kept", "idle_unload_minutes", "x", "x is bad", "x is bad"},
		{"empty secret kept", "EMBED_HTTP_BEARER", "", "bearer required", "bearer required"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, redactSecret(tt.key, tt.value, tt.msg))
		})
	}
}

func TestSettingsBatchAutoLogsConfigChangeAndMasksSecrets(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	rawSecret := "sk-supersecret-never-leak-987654321"

	// 1. Initial save: non-secret and secret keys both record config_change; secret is masked.
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"idle_unload_minutes":"5","EMBED_OPENAI_API_KEY":"`+rawSecret+`"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)

	res, err := memory.QueryKB(memory.KBQueryInput{
		Kinds:   []memory.Kind{memory.KindConfigChange},
		Scope:   memory.ScopeGlobal,
		Status:  "all",
		PerPage: 50,
	})
	require.NoError(t, err)
	require.Len(t, res.Entries, 2)

	byTarget := map[string]memory.Entry{}
	for _, e := range res.Entries {
		byTarget[e.Target] = e
		assert.Equal(t, "dashboard", e.Actor)
		assert.Equal(t, memory.ScopeGlobal, e.Scope)
		assert.Equal(t, defaultConfigChangeReason, e.Reason)
	}
	assert.Equal(t, "", byTarget["idle_unload_minutes"].BeforeValue)
	assert.Equal(t, "5", byTarget["idle_unload_minutes"].AfterValue)
	assert.Equal(t, "(unset)", byTarget["EMBED_OPENAI_API_KEY"].BeforeValue)
	assert.Equal(t, "(updated)", byTarget["EMBED_OPENAI_API_KEY"].AfterValue)

	var leakCount int
	require.NoError(t, db.ContextDB.QueryRow(
		`SELECT COUNT(*) FROM structured_memory WHERE before_value LIKE ? OR after_value LIKE ? OR body LIKE ? OR reason LIKE ?`,
		"%"+rawSecret+"%", "%"+rawSecret+"%", "%"+rawSecret+"%", "%"+rawSecret+"%",
	).Scan(&leakCount))
	assert.Zero(t, leakCount, "raw secret must never be persisted in structured_memory")

	// 2. Unchanged non-secret value (even with whitespace) must not log another entry.
	code, out = postBatch(t, h, http.MethodPost, `{"settings":{"idle_unload_minutes":" 5 "}}`)
	require.Equal(t, http.StatusOK, code, out.Error)

	req := httptest.NewRequest(http.MethodPost, "/api/settings/batch", nil)
	applied, _, err := applySettings(httptest.NewRecorder(), req, map[string]string{"idle_unload_minutes": "5"})
	require.NoError(t, err)
	assert.Zero(t, applied.notify&realtime.KnowledgeBase, "unchanged setting must not notify KnowledgeBase")

	res, err = memory.QueryKB(memory.KBQueryInput{
		Kinds:   []memory.Kind{memory.KindConfigChange},
		Scope:   memory.ScopeGlobal,
		Status:  "all",
		PerPage: 50,
	})
	require.NoError(t, err)
	require.Len(t, res.Entries, 2)

	// 3. Update non-secret and clear secret: records before -> after and (set) -> (cleared), and notifies KnowledgeBase.
	applied, _, err = applySettings(httptest.NewRecorder(), req, map[string]string{
		"idle_unload_minutes":  "10",
		"EMBED_OPENAI_API_KEY": "",
	})
	require.NoError(t, err)
	assert.NotZero(t, applied.notify&realtime.KnowledgeBase, "changed settings must notify KnowledgeBase")

	histIdle, err := memory.History(memory.HistoryInput{Ref: byTarget["idle_unload_minutes"].Ref})
	require.NoError(t, err)
	require.Len(t, histIdle.Entries, 2)
	assert.Equal(t, "5", histIdle.Entries[1].BeforeValue)
	assert.Equal(t, "10", histIdle.Entries[1].AfterValue)
	assert.Equal(t, histIdle.Entries[1].Ref, histIdle.Entries[0].SupersededBy)

	histKey, err := memory.History(memory.HistoryInput{Ref: byTarget["EMBED_OPENAI_API_KEY"].Ref})
	require.NoError(t, err)
	require.Len(t, histKey.Entries, 2)
	assert.Equal(t, "(set)", histKey.Entries[1].BeforeValue)
	assert.Equal(t, "(cleared)", histKey.Entries[1].AfterValue)
	assert.Equal(t, histKey.Entries[1].Ref, histKey.Entries[0].SupersededBy)

	// 4. Clearing an already unset secret must not log.
	applied, _, err = applySettings(httptest.NewRecorder(), req, map[string]string{"EMBED_OPENAI_API_KEY": ""})
	require.NoError(t, err)
	assert.Zero(t, applied.notify&realtime.KnowledgeBase)

	histKeyAfter, err := memory.History(memory.HistoryInput{Ref: byTarget["EMBED_OPENAI_API_KEY"].Ref})
	require.NoError(t, err)
	assert.Len(t, histKeyAfter.Entries, 2)
}

func TestBuildMemoryScopedCounts(t *testing.T) {
	_, _ = setupSettingsBatch(t, "")

	_, err := memory.Store(memory.StoreInput{
		Kind:        memory.KindFact,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/a",
		Subject:     "api",
		Predicate:   "uses",
		Object:      "rest",
	})
	require.NoError(t, err)
	_, err = memory.Store(memory.StoreInput{
		Kind:        memory.KindProcedure,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/a",
		Rule:        "always run go test",
	})
	require.NoError(t, err)
	_, err = memory.Store(memory.StoreInput{
		Kind:   memory.KindPreference,
		Scope:  memory.ScopeGlobal,
		Object: "concise output",
	})
	require.NoError(t, err)
	_, err = memory.Store(memory.StoreInput{
		Kind:        memory.KindEvent,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/a",
		Title:       "deployed v1",
	})
	require.NoError(t, err)
	_, err = memory.Store(memory.StoreInput{
		Kind:       memory.KindConfigChange,
		Scope:      memory.ScopeGlobal,
		Target:     "idle_unload_minutes",
		AfterValue: "5",
	})
	require.NoError(t, err)
	_, err = memory.Store(memory.StoreInput{
		Kind:        memory.KindDiscovery,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/a",
		Title:       "cache warm",
	})
	require.NoError(t, err)
	// Different project entry should be excluded when filtering to /proj/a.
	_, err = memory.Store(memory.StoreInput{
		Kind:        memory.KindFact,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/b",
		Subject:     "other",
		Predicate:   "uses",
		Object:      "grpc",
	})
	require.NoError(t, err)
	// Quarantined entry in /proj/a should count in QuarantinedCount, not ActiveFacts.
	qRes, err := memory.Store(memory.StoreInput{
		Kind:        memory.KindFact,
		Scope:       memory.ScopeProject,
		ProjectPath: "/proj/a",
		Subject:     "q",
		Predicate:   "is",
		Object:      "pending",
	})
	require.NoError(t, err)
	_, err = db.ContextDB.Exec(`UPDATE structured_memory SET quarantined = 1 WHERE ref = ?`, qRes.Ref)
	require.NoError(t, err)

	scoped := buildMemory("/proj/a", 1)
	assert.Equal(t, 1, scoped.ActiveFacts)
	assert.Equal(t, 1, scoped.ActiveProcedures)
	assert.Equal(t, 1, scoped.ActivePreferences)
	assert.Equal(t, 1, scoped.ActiveEvents)
	assert.Equal(t, 1, scoped.ActiveConfigChanges)
	assert.Equal(t, 1, scoped.ActiveDiscoveries)
	assert.Equal(t, 1, scoped.QuarantinedCount)
	assert.Greater(t, scoped.StructuredMemoryTokens, 0)
	assert.Equal(t, 6, scoped.MemoryOrphanCount)

	all := buildMemory("", 1)
	assert.Equal(t, 2, all.ActiveFacts)
	assert.Greater(t, all.StructuredMemoryTokens, scoped.StructuredMemoryTokens)
}

func TestDragonflyEngineSettingsValidationAndRedaction(t *testing.T) {
	t.Run("rejects invalid URLs with 400 and leaves batch unwritten", func(t *testing.T) {
		badURLs := []struct {
			name, url, wantErr string
		}{
			{name: "missing scheme", url: "127.0.0.1:8000", wantErr: "http:// or https://"},
			{name: "bad scheme", url: "ftp://127.0.0.1:8000", wantErr: "http:// or https://"},
			{name: "missing host", url: "http://:8000", wantErr: "needs a host"},
			{name: "embedded credentials", url: "http://user:pass@127.0.0.1:8000", wantErr: "user name or password"},
		}
		for _, tc := range badURLs {
			t.Run(tc.name, func(t *testing.T) {
				h, _ := setupSettingsBatch(t, "")
				body, err := json.Marshal(map[string]map[string]string{
					"settings": {
						"dragonfly_engine_url":     tc.url,
						"dragonfly_engine_api_key": "df-secret-not-saved",
					},
				})
				require.NoError(t, err)
				code, out := postBatch(t, h, http.MethodPost, string(body))
				assert.Equal(t, http.StatusBadRequest, code)
				assert.Contains(t, out.Errors["dragonfly_engine_url"], tc.wantErr)
				assert.Equal(t, "", db.GetSetting("dragonfly_engine_url", ""))
				assert.Equal(t, "", db.GetSetting("dragonfly_engine_api_key", ""))
			})
		}
	})

	t.Run("batch save trims and redacts across GET /api/settings and GET /api/dashboard/settings", func(t *testing.T) {
		h, _ := setupSettingsBatch(t, "")

		// Initially unset: set markers should be false.
		reqInit := httptest.NewRequest(http.MethodGet, "/api/dashboard/settings", nil)
		reqInit.Host = "127.0.0.1:7830"
		rrInit := httptest.NewRecorder()
		h.ServeHTTP(rrInit, reqInit)
		require.Equal(t, http.StatusOK, rrInit.Code)
		var initDash map[string]interface{}
		require.NoError(t, json.Unmarshal(rrInit.Body.Bytes(), &initDash))
		assert.Equal(t, "", initDash["DragonflyEngineURL"])
		assert.Equal(t, "", initDash["DragonflyEngineAPIKey"])
		assert.Equal(t, false, initDash["DragonflyEngineAPIKeySet"])

		// Save valid URL and key with surrounding whitespace.
		code, out := postBatch(t, h, http.MethodPost, `{"settings":{"dragonfly_engine_url":"  https://engine.example.com:8080/v1  ","dragonfly_engine_api_key":"  df-eng-secret  "}}`)
		require.Equal(t, http.StatusOK, code, out.Error)
		assert.Equal(t, "https://engine.example.com:8080/v1", out.Values["dragonfly_engine_url"])
		assert.Equal(t, "", out.Values["dragonfly_engine_api_key"], "batch response must redact API key")
		assert.Equal(t, "https://engine.example.com:8080/v1", db.GetSetting("dragonfly_engine_url", ""))
		assert.Equal(t, "df-eng-secret", db.GetSetting("dragonfly_engine_api_key", ""))

		// GET /api/settings redacts dragonfly_engine_api_key and sets dragonfly_engine_api_key_set.
		reqSettings := httptest.NewRequest(http.MethodGet, "/api/settings", nil)
		reqSettings.Host = "127.0.0.1:7830"
		rrSettings := httptest.NewRecorder()
		h.ServeHTTP(rrSettings, reqSettings)
		require.Equal(t, http.StatusOK, rrSettings.Code)
		assert.NotContains(t, rrSettings.Body.String(), "df-eng-secret")
		var generic map[string]string
		require.NoError(t, json.Unmarshal(rrSettings.Body.Bytes(), &generic))
		assert.Equal(t, "https://engine.example.com:8080/v1", generic["dragonfly_engine_url"])
		assert.Equal(t, "", generic["dragonfly_engine_api_key"])
		assert.Equal(t, "true", generic["dragonfly_engine_api_key_set"])

		// GET /api/dashboard/settings returns DragonflyEngineURL, blank DragonflyEngineAPIKey, and DragonflyEngineAPIKeySet=true.
		reqDash := httptest.NewRequest(http.MethodGet, "/api/dashboard/settings", nil)
		reqDash.Host = "127.0.0.1:7830"
		rrDash := httptest.NewRecorder()
		h.ServeHTTP(rrDash, reqDash)
		require.Equal(t, http.StatusOK, rrDash.Code)
		assert.NotContains(t, rrDash.Body.String(), "df-eng-secret")
		var dash map[string]interface{}
		require.NoError(t, json.Unmarshal(rrDash.Body.Bytes(), &dash))
		assert.Equal(t, "https://engine.example.com:8080/v1", dash["DragonflyEngineURL"])
		assert.Equal(t, "", dash["DragonflyEngineAPIKey"])
		assert.Equal(t, true, dash["DragonflyEngineAPIKeySet"])

		// Clearing URL and key succeeds and flips set markers back to false.
		code, out = postBatch(t, h, http.MethodPost, `{"settings":{"dragonfly_engine_url":"   ","dragonfly_engine_api_key":""}}`)
		require.Equal(t, http.StatusOK, code, out.Error)
		assert.Equal(t, "", db.GetSetting("dragonfly_engine_url", ""))
		assert.Equal(t, "", db.GetSetting("dragonfly_engine_api_key", ""))

		rrSettings2 := httptest.NewRecorder()
		h.ServeHTTP(rrSettings2, reqSettings)
		require.Equal(t, http.StatusOK, rrSettings2.Code)
		var generic2 map[string]string
		require.NoError(t, json.Unmarshal(rrSettings2.Body.Bytes(), &generic2))
		assert.Equal(t, "false", generic2["dragonfly_engine_api_key_set"])

		rrDash2 := httptest.NewRecorder()
		h.ServeHTTP(rrDash2, reqDash)
		require.Equal(t, http.StatusOK, rrDash2.Code)
		var dash2 map[string]interface{}
		require.NoError(t, json.Unmarshal(rrDash2.Body.Bytes(), &dash2))
		assert.Equal(t, "", dash2["DragonflyEngineURL"])
		assert.Equal(t, false, dash2["DragonflyEngineAPIKeySet"])
	})

	t.Run("redactSecret masks dragonfly_engine_api_key", func(t *testing.T) {
		assert.Equal(t, "bad [redacted]", redactSecret("dragonfly_engine_api_key", "df-secret-val", "bad df-secret-val"))
	})
}
