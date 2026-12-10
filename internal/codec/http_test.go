package codec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
)

func TestHTTPCodecEndpoints(t *testing.T) {
	dbtest.Init(t)
	store := NewStore()
	enabled := false
	mux := http.NewServeMux()
	RegisterStoreHTTP(mux, store, func() bool { return enabled })

	// Stats with empty store and disabled flag.
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/codec/stats", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	var statsBody map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &statsBody))
	assert.Equal(t, false, statsBody["enabled"])
	assert.Equal(t, float64(0), statsBody["active_sessions"])

	// Seed a session.
	paths := make([]string, 0, 12)
	for i := 0; i < 12; i++ {
		paths = append(paths, fmt.Sprintf("internal/contextnotes/f%d.go", i))
	}
	doc := strings.Join([]string{
		"internal/contextnotes/f0.go",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"bad\", err)\n\t}",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"bad\", err)\n\t}",
	}, "\n")
	enc, delta, _, err := store.ObserveAndEncode("http-sess", "/tmp/proj", paths, doc)
	require.NoError(t, err)
	bodyOnly := strings.TrimPrefix(enc, delta)

	enabled = true

	// GET /api/codec/snapshot
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/codec/snapshot?session_id=http-sess", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	var snapResp struct {
		Enabled    bool     `json:"enabled"`
		SessionID  string   `json:"session_id"`
		HasEntries bool     `json:"has_entries"`
		Snapshot   Snapshot `json:"snapshot"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &snapResp))
	assert.True(t, snapResp.Enabled)
	assert.True(t, snapResp.HasEntries)
	assert.NotEmpty(t, snapResp.Snapshot.Entries)

	// POST /api/codec/decode (text + nested JSON)
	cb := LoadSnapshot(snapResp.Snapshot)
	symPath := cb.EncodePath("internal/contextnotes/f0.go")
	decodeReq, _ := json.Marshal(map[string]any{
		"session_id": "http-sess",
		"text":       bodyOnly,
		"json": map[string]any{
			"file_path": symPath,
			"nested":    []any{bodyOnly},
		},
	})
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/decode", bytes.NewReader(decodeReq)))
	require.Equal(t, http.StatusOK, rec.Code)
	var decResp struct {
		Text    string         `json:"text"`
		JSON    map[string]any `json:"json"`
		Changed bool           `json:"changed"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &decResp))
	assert.True(t, decResp.Changed)
	assert.Equal(t, doc, decResp.Text)
	assert.Equal(t, "internal/contextnotes/f0.go", decResp.JSON["file_path"])
	assert.Equal(t, []any{doc}, decResp.JSON["nested"])

	// Method & bad JSON errors
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/snapshot", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)

	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/codec/decode", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)

	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/decode", strings.NewReader("{bad")))
	assert.Equal(t, http.StatusBadRequest, rec.Code)

	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/stats", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)

	// Stats now reflect active session and entries.
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/codec/stats", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &statsBody))
	assert.Equal(t, true, statsBody["enabled"])
	assert.Equal(t, float64(1), statsBody["active_sessions"])
	assert.Greater(t, statsBody["total_entries"].(float64), float64(0))
}

func TestHTTPCodecEncodeEndpoint(t *testing.T) {
	dbtest.Init(t)
	store := NewStore()
	mux := http.NewServeMux()

	var enabled bool
	RegisterStoreHTTP(mux, store, func() bool { return enabled })

	const sid = "encode-sess"
	projectPath := "/tmp/encode-proj"
	text := strings.Join([]string{
		"func handleHealth(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n}",
		"func handleStatus(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n}",
	}, "\n")
	decodeBody := func(sessionID, txt string) map[string]any {
		req, _ := json.Marshal(map[string]any{"session_id": sessionID, "text": txt})
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/decode", bytes.NewReader(req)))
		require.Equal(t, http.StatusOK, rec.Code)
		var out struct {
			Text    string `json:"text"`
			Changed bool   `json:"changed"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
		return map[string]any{"text": out.Text, "changed": out.Changed}
	}

	// Disabled pass-through: codec does not touch text and reports changed=false even once seeded.
	enabled = false
	encReq, _ := json.Marshal(map[string]any{
		"session_id":   sid,
		"project_path": projectPath,
		"text":         text,
	})
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/encode", bytes.NewReader(encReq)))
	require.Equal(t, http.StatusOK, rec.Code)
	var disabledResp struct {
		Enabled bool   `json:"enabled"`
		Text    string `json:"text"`
		Changed bool   `json:"changed"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &disabledResp))
	assert.False(t, disabledResp.Enabled)
	assert.False(t, disabledResp.Changed)
	assert.Equal(t, text, disabledResp.Text)

	// Seeding a session while disabled must not mine or compress anything.
	assert.Equal(t, text, decodeBody(sid, text)["text"])

	// Enabled: default templates_only=true mines balanced KindTemplate entries across repeated
	// Go handler-shaped text and reports a non-zero delta legend + stats on first encode.
	enabled = true
	encReq, _ = json.Marshal(map[string]any{
		"session_id":   sid,
		"project_path": projectPath,
		"text":         text,
	})
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/encode", bytes.NewReader(encReq)))
	require.Equal(t, http.StatusOK, rec.Code)
	var enabledResp struct {
		Enabled     bool        `json:"enabled"`
		Text        string      `json:"text"`
		DeltaLegend string      `json:"delta_legend"`
		Stats       EncodeStats `json:"stats"`
		Changed     bool        `json:"changed"`
		SessionID   string      `json:"session_id"`
		ResolvedID  string      `json:"resolved_session_id"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &enabledResp))
	assert.True(t, enabledResp.Enabled)
	assert.Equal(t, sid, enabledResp.SessionID)
	assert.Equal(t, sid, enabledResp.ResolvedID)
	assert.True(t, enabledResp.Changed)
	assert.NotEmpty(t, enabledResp.DeltaLegend)
	assert.GreaterOrEqual(t, enabledResp.Stats.EntriesTotal, 1)
	assert.GreaterOrEqual(t, enabledResp.Stats.DeltaEntries, 1)

	bodyOnly := strings.TrimPrefix(enabledResp.Text, enabledResp.DeltaLegend)
	if enabledResp.DeltaLegend != "" {
		assert.True(t, strings.HasPrefix(enabledResp.Text, enabledResp.DeltaLegend))
	} else {
		bodyOnly = enabledResp.Text
	}

	decResp := decodeBody(sid, bodyOnly)
	assert.Equal(t, text, decResp["text"])
	assert.Equal(t, true, decResp["changed"])

	// Second encode with the same text emits no new delta legend (entries already emitted).
	rec = httptest.NewRecorder()
	encReq, _ = json.Marshal(map[string]any{"session_id": sid, "project_path": projectPath, "text": text})
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/encode", bytes.NewReader(encReq)))
	require.Equal(t, http.StatusOK, rec.Code)
	var secondResp struct {
		Text        string      `json:"text"`
		DeltaLegend string      `json:"delta_legend"`
		Stats       EncodeStats `json:"stats"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &secondResp))
	assert.Empty(t, secondResp.DeltaLegend)
	assert.Equal(t, 0, secondResp.Stats.DeltaEntries)
	assert.Equal(t, bodyOnly, secondResp.Text)

	// Method not allowed on non-POST.
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/codec/encode", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)

	// Bad JSON body -> 400.
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/codec/encode", strings.NewReader("{bad")))
	assert.Equal(t, http.StatusBadRequest, rec.Code)
}
