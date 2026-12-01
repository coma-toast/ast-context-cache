package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/contextnotes"
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/purge"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// apiProjectPaths is what GET /api/projects lists.
func apiProjectPaths(t *testing.T) []string {
	t.Helper()
	rec := httptest.NewRecorder()
	handleProjects(rec, httptest.NewRequest(http.MethodGet, "/api/projects", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	var rows []map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &rows))
	paths := []string{}
	for _, r := range rows {
		paths = append(paths, r["path"].(string))
	}
	return paths
}

// settingsProjectPaths is what the Settings and Overview project lists show.
func settingsProjectPaths() []string {
	paths := []string{}
	for _, p := range loadProjectsFresh() {
		paths = append(paths, p.Path)
	}
	return paths
}

func logQuery(t *testing.T, projectPath string) {
	t.Helper()
	_, err := db.DB.Exec(`INSERT INTO queries (timestamp, tool_name, project_path) VALUES ('2026-11-20T10:00:00Z', 'get_file_context', ?)`, projectPath)
	require.NoError(t, err)
}

// A space deleted from disk drops out of the project lists once its index is
// gone. Its note and memory stay and are still found by its old path. If the
// folder comes back the project is listed again.
func TestDeletedSpaceLeavesTheProjectListAndKeepsItsNotes(t *testing.T) {
	home, kept := retentionAPI(t, 1)
	t.Setenv("WTG_CONFIG", filepath.Join(home, "no-wtg-config.toml"))
	purge.ResetRemovalsForTest()
	t.Cleanup(func() {
		purge.WaitForRemovals()
		purge.ResetRemovalsForTest()
	})
	gone := watcher.NormalizeProjectPath(filepath.Join(home, "spaces", "retired", "api"))
	require.NoError(t, os.MkdirAll(gone, 0o755))
	seedIndexedProject(t, gone, retentionTestNow)
	logQuery(t, gone)
	logQuery(t, kept)
	logQuery(t, "") // tool calls that named no project

	assert.Contains(t, apiProjectPaths(t), gone)
	assert.Contains(t, settingsProjectPaths(), gone)

	// The folder is deleted. Until the sweep drops the index it is still a project.
	require.NoError(t, os.RemoveAll(filepath.Join(home, "spaces")))
	assert.Contains(t, apiProjectPaths(t), gone, "still indexed, so still listed")

	require.Contains(t, purge.SweepDeletedProjectsNow(), gone)
	purge.WaitForRemovals()

	api := apiProjectPaths(t)
	assert.NotContains(t, api, gone, "folder gone and index gone: no longer a project")
	assert.NotContains(t, settingsProjectPaths(), gone)
	assert.Contains(t, api, kept, "a project still on disk stays")
	assert.Contains(t, settingsProjectPaths(), kept)
	assert.Contains(t, api, "", "the no-project entry is not a folder and is left alone")

	symbols, saved := projectRows(t, gone)
	assert.Equal(t, 0, symbols)
	assert.Equal(t, 2, saved, "its note and memory are kept")
	notes, err := contextnotes.List("sess", gone, 10)
	require.NoError(t, err)
	assert.Len(t, notes.Notes, 1, "and the note is still found by its old project path")
	var queries int
	require.NoError(t, db.DB.QueryRow(`SELECT COUNT(*) FROM queries WHERE project_path = ?`, gone).Scan(&queries))
	assert.Equal(t, 1, queries, "query history is kept too")

	// The space is created again at the same path.
	require.NoError(t, os.MkdirAll(gone, 0o755))
	assert.Contains(t, apiProjectPaths(t), gone, "the folder is back, so it is a project again")
	assert.Contains(t, settingsProjectPaths(), gone)
}

// A dormant project has no index either, but its folder exists: it stays listed.
func TestProjectWithFolderAndNoIndexStaysListed(t *testing.T) {
	home, _ := retentionAPI(t, 1)
	t.Setenv("WTG_CONFIG", filepath.Join(home, "no-wtg-config.toml"))
	dormant := watcher.NormalizeProjectPath(filepath.Join(home, "git", "dormant"))
	require.NoError(t, os.MkdirAll(dormant, 0o755))
	logQuery(t, dormant)

	assert.Contains(t, apiProjectPaths(t), dormant)
	assert.Contains(t, settingsProjectPaths(), dormant)
}
