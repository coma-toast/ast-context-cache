package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/purge"
)

func getRemovals(t *testing.T) purge.RemovalsSnapshot {
	t.Helper()
	rec := httptest.NewRecorder()
	handleRemovals(rec, httptest.NewRequest(http.MethodGet, "/api/removals", nil))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	var snap purge.RemovalsSnapshot
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &snap))
	return snap
}

// The dashboard delete answers at once with the queued removal, and
// /api/removals lists it while it runs and after it finishes.
func TestDeleteIsQueuedAndListedByTheRemovalsEndpoint(t *testing.T) {
	home := dbtest.Init(t)
	purge.ResetRemovalsForTest()
	t.Cleanup(func() {
		purge.WaitForRemovals()
		purge.ResetRemovalsForTest()
	})
	p := filepath.Join(home, "git", "deleteme")
	_, err := db.IndexDB.Exec(`INSERT INTO symbols (name, kind, file, start_line, end_line, project_path) VALUES ('X','function',?,1,1,?)`, filepath.Join(p, "a.go"), p)
	require.NoError(t, err)

	empty := getRemovals(t)
	assert.Equal(t, "[]", strings.TrimSpace(mustJSON(t, empty.Active)), "an empty list, not null, for the UI")
	assert.Empty(t, empty.Recent)

	rec := httptest.NewRecorder()
	handleDeleteProject(rec, httptest.NewRequest(http.MethodPost, "/api/delete", strings.NewReader(`{"project_path":"`+p+`"}`)))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	var resp map[string]string
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	assert.Equal(t, purge.StateQueued, resp["status"])
	require.NotEmpty(t, resp["removal_id"])

	purge.WaitForRemovals()
	snap := getRemovals(t)
	assert.Empty(t, snap.Active)
	require.Len(t, snap.Recent, 1)
	done := snap.Recent[0]
	assert.Equal(t, resp["removal_id"], done.ID)
	assert.Equal(t, purge.ReasonDeleted, done.Reason)
	assert.Equal(t, purge.ScopeEverything, done.Scope)
	assert.Equal(t, purge.StateDone, done.State)
	assert.EqualValues(t, 1, done.RowsRemoved)
}

func TestRemovalsEndpointIsReadOnly(t *testing.T) {
	rec := httptest.NewRecorder()
	handleRemovals(rec, httptest.NewRequest(http.MethodPost, "/api/removals", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	require.NoError(t, err)
	return string(b)
}
