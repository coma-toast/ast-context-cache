package codec

import (
	"encoding/json"
	"net/http"
	"strings"
)

// RegisterHTTP mounts the symbol codec inspection and decoding endpoints onto mux.
// Passing enabledFn avoids coupling internal/codec to internal/flags.
func RegisterHTTP(mux *http.ServeMux, enabledFn func() bool) {
	RegisterStoreHTTP(mux, DefaultStore, enabledFn)
}

// RegisterStoreHTTP mounts the /api/codec/* endpoints backed by store.
func RegisterStoreHTTP(mux *http.ServeMux, store *Store, enabledFn func() bool) {
	if store == nil {
		store = DefaultStore
	}
	isEnabled := func() bool {
		return enabledFn != nil && enabledFn()
	}

	mux.HandleFunc("/api/codec/snapshot", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		sid := strings.TrimSpace(r.URL.Query().Get("session_id"))
		resolved := store.ResolveSessionKey(sid)
		snap, hasEntries, err := store.SnapshotForSession(resolved)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"enabled":             isEnabled(),
			"session_id":          sid,
			"resolved_session_id": resolved,
			"has_entries":         hasEntries,
			"snapshot":            snap,
		})
	})

	mux.HandleFunc("/api/codec/decode", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			SessionID string `json:"session_id"`
			Text      string `json:"text"`
			JSON      any    `json:"json"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid json body")
			return
		}
		resolved := store.ResolveSessionKey(strings.TrimSpace(req.SessionID))
		snap, hasEntries, err := store.SnapshotForSession(resolved)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}

		changed := false
		outText := req.Text
		outJSON := req.JSON
		if hasEntries || strings.Contains(req.Text, escapeSigil) {
			cb := LoadSnapshot(snap)
			if req.Text != "" {
				dec := cb.Decode(req.Text)
				if dec != req.Text {
					changed = true
				}
				outText = dec
			}
			if req.JSON != nil {
				decJSON, jChanged := DecodeJSONValue(cb, req.JSON)
				if jChanged {
					changed = true
				}
				outJSON = decJSON
			}
		}

		resp := map[string]any{
			"session_id":          req.SessionID,
			"resolved_session_id": resolved,
			"text":                outText,
			"changed":             changed,
		}
		if req.JSON != nil {
			resp["json"] = outJSON
		}
		writeJSON(w, http.StatusOK, resp)
	})

	mux.HandleFunc("/api/codec/encode", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			SessionID     string   `json:"session_id"`
			ProjectPath   string   `json:"project_path"`
			Paths         []string `json:"paths"`
			Text          string   `json:"text"`
			TemplatesOnly *bool    `json:"templates_only"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid json body")
			return
		}
		tmplOnly := true
		if req.TemplatesOnly != nil {
			tmplOnly = *req.TemplatesOnly
		}
		resolved := store.ResolveSessionKey(strings.TrimSpace(req.SessionID))
		if !isEnabled() {
			writeJSON(w, http.StatusOK, map[string]any{
				"enabled":             false,
				"session_id":          req.SessionID,
				"resolved_session_id": resolved,
				"text":                req.Text,
				"changed":             false,
			})
			return
		}
		enc, deltaLeg, st, err := store.ObserveAndEncodeForCallerWithOptions(
			strings.TrimSpace(req.SessionID), resolved, req.ProjectPath, req.Paths, req.Text,
			ObserveOptions{TemplatesOnly: tmplOnly},
		)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"enabled":             true,
			"session_id":          req.SessionID,
			"resolved_session_id": resolved,
			"text":                enc,
			"delta_legend":        deltaLeg,
			"stats":               st,
			"changed":             enc != req.Text,
		})
	})

	mux.HandleFunc("/api/codec/stats", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		st := store.Stats()
		writeJSON(w, http.StatusOK, map[string]any{
			"enabled":            isEnabled(),
			"alphabet":           st.Alphabet,
			"active_sessions":    st.ActiveSessions,
			"total_entries":      st.TotalEntries,
			"total_tokens_saved": st.TotalTokensSaved,
		})
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
