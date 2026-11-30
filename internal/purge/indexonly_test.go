package purge

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/projectmeta"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// seedRemembered adds the saved things seedProject does not: a context function,
// a handoff tree, pending embed work and a retention with its audit row.
func seedRemembered(t *testing.T, projectPath, tree string) {
	t.Helper()
	_, err := db.ContextDB.Exec(`INSERT INTO context_fns (name, project_path, pattern) VALUES (?, ?, 'x')`, "fn-"+tree, projectPath)
	require.NoError(t, err)
	seedHandoffTree(t, tree, projectPath)
	_, err = db.IndexDB.Exec(`INSERT INTO embed_pending (file, project_path, updated_at) VALUES (?, ?, 1)`, filepath.Join(projectPath, "a.go"), projectPath)
	require.NoError(t, err)
	require.NoError(t, db.SetProjectRetention(projectPath, "30", "tester", "cli", time.Unix(1_800_000_000, 0)))
}

func contextFnCount(t *testing.T, projectPath string) int {
	t.Helper()
	var n int
	require.NoError(t, db.ContextDB.QueryRow(`SELECT COUNT(*) FROM context_fns WHERE project_path = ?`, projectPath).Scan(&n))
	return n
}

// The index-only removal is what dormancy and the missing-folder sweep use. It
// must drop everything that can be rebuilt from disk and nothing an agent saved.
func TestIndexOnlyDropsTheIndexAndKeepsWhatWasSaved(t *testing.T) {
	home := dbtest.Init(t)
	p := filepath.Join(home, "git", "idle")
	require.NoError(t, os.MkdirAll(p, 0o755))
	seedProject(t, p)
	seedRefVectors(t, p)
	seedRemembered(t, p, "hft_idle")
	require.NoError(t, db.TogglePinnedProject(p, true))
	parent := filepath.Join(home, "git")
	require.NoError(t, projectlinks.CreateLink(parent, p, false))

	watcher.StartWatcher(p)
	t.Cleanup(func() { watcher.DeleteWatcher(p) })
	require.True(t, watcher.IsActive(p))

	require.NoError(t, IndexOnly(p))

	assertIndexDropped(t, p)
	assert.False(t, watcher.IsActive(p), "the watcher goes with the index")

	assertRememberedKept(t, p)
	assert.Equal(t, 2, refVectorRows(t, p), "note and memory vectors stay with their notes")
	assert.Equal(t, 1, contextFnCount(t, p), "context functions kept")
	for table, n := range handoffRowCounts(t) {
		assert.Equal(t, 1, n, "%s kept", table)
	}
	assert.True(t, db.IsPinnedProject(p), "the project stays pinned")
	assert.False(t, projectmeta.WasDeleted(p), "no delete tombstone")
	assert.Equal(t, "30", db.GetProjectLifecycle(p).Retention, "retention kept")
	assert.Len(t, db.ProjectLifecycleEvents(p, 10), 1, "retention audit kept")
	linked, err := projectlinks.Links(parent)
	require.NoError(t, err)
	assert.Contains(t, linked, projectlinks.NormalizePath(p), "links kept, so a search from the container still resolves")
}

func TestIndexOnlyRequiresPath(t *testing.T) {
	assert.Error(t, IndexOnly("  "))
}

// The full delete is still a full delete, and it also forgets the project's
// retention, activity and audit rows.
func TestProjectDataStillDeletesEverything(t *testing.T) {
	home := dbtest.Init(t)
	p := filepath.Join(home, "git", "deleteme")
	require.NoError(t, os.MkdirAll(p, 0o755))
	seedProject(t, p)
	seedRefVectors(t, p)
	seedRemembered(t, p, "hft_deleteme")
	db.TouchProjectActivity(p, time.Unix(1_800_000_100, 0))
	require.NoError(t, db.MarkProjectDormant(p, time.Unix(1_800_000_200, 0), "test"))

	require.NoError(t, ProjectData(p))

	assertPurged(t, p)
	assert.Equal(t, 0, refVectorRows(t, p))
	assert.Equal(t, 0, contextFnCount(t, p))
	for table, n := range handoffRowCounts(t) {
		assert.Equal(t, 0, n, "%s deleted", table)
	}
	l := db.GetProjectLifecycle(p)
	assert.Empty(t, l.Retention)
	assert.True(t, l.LastActivity.IsZero())
	assert.False(t, db.IsProjectDormant(p))
	assert.Empty(t, db.ProjectLifecycleEvents(p, 10))
	assert.True(t, projectmeta.WasDeleted(p), "full delete tombstones the path")
}

// A folder missing from disk loses its index after the debounce and keeps its
// notes, memory, handoffs and usage history. Before, the sweep deleted them all.
func TestSweepDeletedProjectsKeepsNotesMemoryAndHandoffs(t *testing.T) {
	home := dbtest.Init(t)
	ResetMissCounts()
	gone := filepath.Join(home, "spaces", "retired", "slapi")
	require.NoError(t, os.MkdirAll(gone, 0o755))
	seedProject(t, gone)
	seedRemembered(t, gone, "hft_retired")
	require.NoError(t, db.TogglePinnedProject(gone, true))
	require.NoError(t, os.RemoveAll(filepath.Dir(gone)))

	var swept []string
	for i := 0; i < missesBeforePurge; i++ {
		swept = SweepDeletedProjects()
	}
	require.Equal(t, []string{gone}, swept)

	assertIndexDropped(t, gone)
	assertRememberedKept(t, gone)
	assert.Equal(t, 1, contextFnCount(t, gone))
	for table, n := range handoffRowCounts(t) {
		assert.Equal(t, 1, n, "%s kept", table)
	}
	assert.True(t, db.IsPinnedProject(gone), "the pin is kept")
	assert.False(t, projectmeta.WasDeleted(gone), "a missing folder is not tombstoned")
	assert.False(t, db.IsProjectDormant(gone), "a missing folder is not a dormant project")
}
