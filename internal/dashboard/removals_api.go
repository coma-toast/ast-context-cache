package dashboard

import (
	"encoding/json"
	"net/http"

	"github.com/coma-toast/ast-context-cache/internal/purge"
)

// handleRemovals reports index removals: the ones queued or running, with their
// phase and row counts, and the most recent finished ones. The dashboard polls it
// the way it polls /api/prune/status, so progress survives a page reload.
//
//	GET -> {"active": [...], "recent": [...]}
func handleRemovals(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		json.NewEncoder(w).Encode(map[string]string{"error": "GET required"})
		return
	}
	json.NewEncoder(w).Encode(purge.Removals())
}
