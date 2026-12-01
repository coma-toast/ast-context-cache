package dashboard

import (
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
)

// No t.Parallel: the db pools and the move state are package globals.

type moveStatusBody struct {
	Active        bool                     `json:"active"`
	Done          bool                     `json:"done"`
	Error         string                   `json:"error"`
	NeedsDecision bool                     `json:"needs_decision"`
	Conflicts     []db.DataDirMoveConflict `json:"conflicts"`
	Replaced      []db.DataDirMoveBackup   `json:"replaced"`
}

func postMove(t *testing.T, body string) (int, map[string]any) {
	t.Helper()
	rec := httptest.NewRecorder()
	handleDataDirMove(rec, httptest.NewRequest(http.MethodPost, "/api/data-dir/move", strings.NewReader(body)))
	var out map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
	return rec.Code, out
}

func waitMoveStatus(t *testing.T) moveStatusBody {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		rec := httptest.NewRecorder()
		handleDataDirStatus(rec, httptest.NewRequest(http.MethodGet, "/api/data-dir/status", nil))
		var st moveStatusBody
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &st))
		if !st.Active {
			return st
		}
		require.True(t, time.Now().Before(deadline), "move did not finish in time")
		time.Sleep(10 * time.Millisecond)
	}
}

// The two-step flow every caller uses: the first call reports what is in the way and
// copies nothing; a second call carries the choice.
func TestDataDirMoveAPIAsksThenReplaces(t *testing.T) {
	// A finished move writes the location override under $HOME; keep it off the real one.
	t.Setenv("HOME", t.TempDir())
	dbtest.Init(t)
	t.Cleanup(func() { db.CancelDataDirMoveDecision() })

	target := t.TempDir()
	conn, err := sql.Open("sqlite3", filepath.Join(target, "context.db"))
	require.NoError(t, err)
	_, err = conn.Exec(`CREATE TABLE only_at_target (id INTEGER PRIMARY KEY); INSERT INTO only_at_target VALUES (1)`)
	require.NoError(t, err)
	require.NoError(t, conn.Close())
	req, err := json.Marshal(map[string]string{"target": target})
	require.NoError(t, err)

	code, out := postMove(t, string(req))
	require.Equal(t, http.StatusOK, code, out)
	st := waitMoveStatus(t)
	require.True(t, st.NeedsDecision, "status: %+v", st)
	assert.False(t, st.Done)
	require.Len(t, st.Conflicts, 1)
	assert.Equal(t, "context.db", st.Conflicts[0].File)
	assert.NotEmpty(t, st.Conflicts[0].Reason)
	assert.NoFileExists(t, filepath.Join(target, "index.db"), "nothing is copied before the choice")

	code, out = postMove(t, `{"on_conflict":"cancel"}`)
	require.Equal(t, http.StatusOK, code)
	assert.Equal(t, true, out["cancelled"])
	assert.False(t, waitMoveStatus(t).NeedsDecision)

	code, out = postMove(t, `{"target":"/tmp/x","on_conflict":"overwrite"}`)
	assert.Equal(t, http.StatusConflict, code)
	assert.Contains(t, out["error"], "on_conflict")

	req, err = json.Marshal(map[string]string{"target": target, "on_conflict": "replace"})
	require.NoError(t, err)
	code, out = postMove(t, string(req))
	require.Equal(t, http.StatusOK, code, out)
	st = waitMoveStatus(t)
	require.True(t, st.Done, "status: %+v", st)
	require.Len(t, st.Replaced, 1)
	assert.Equal(t, "context.db", st.Replaced[0].File)
	assert.FileExists(t, st.Replaced[0].Path)
	assert.FileExists(t, filepath.Join(target, "index.db"))
}

// Against the real schema (virtual tables, their shadow tables, tables without rowid):
// moving twice to the same place refreshes all three files without asking.
func TestDataDirMoveAPIRefreshesOnRepeatWithRealSchema(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	dbtest.Init(t)
	t.Cleanup(func() { db.CancelDataDirMoveDecision() })
	_, err := db.DB.Exec(`INSERT OR REPLACE INTO settings (key, value) VALUES ('move_test', 'before')`)
	require.NoError(t, err)

	target := t.TempDir()
	req, err := json.Marshal(map[string]string{"target": target})
	require.NoError(t, err)
	code, out := postMove(t, string(req))
	require.Equal(t, http.StatusOK, code, out)
	st := waitMoveStatus(t)
	require.True(t, st.Done, "first move: %+v", st)

	_, err = db.DB.Exec(`UPDATE settings SET value = 'after' WHERE key = 'move_test'`)
	require.NoError(t, err)

	code, out = postMove(t, string(req))
	require.Equal(t, http.StatusOK, code, out)
	rec := httptest.NewRecorder()
	st = waitMoveStatus(t)
	require.True(t, st.Done, "second move: %+v", st)
	handleDataDirStatus(rec, httptest.NewRequest(http.MethodGet, "/api/data-dir/status", nil))
	var full struct {
		Refreshed []string `json:"refreshed"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &full))
	assert.ElementsMatch(t, []string{"index.db", "context.db", "usage.db"}, full.Refreshed)

	conn, err := sql.Open("sqlite3", filepath.Join(target, "usage.db"))
	require.NoError(t, err)
	defer conn.Close()
	var v string
	require.NoError(t, conn.QueryRow(`SELECT value FROM settings WHERE key = 'move_test'`).Scan(&v))
	assert.Equal(t, "after", v)
}
