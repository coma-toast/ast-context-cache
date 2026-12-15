package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

var dormancyTestNow = time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

// dormancyProject is a fresh database, a fixed clock and one project directory
// holding a Go file.
func dormancyProject(t *testing.T) string {
	t.Helper()
	dbtest.Init(t)
	t.Cleanup(watcher.StopAll)
	prev := nowFn
	nowFn = func() time.Time { return dormancyTestNow }
	t.Cleanup(func() {
		nowFn = prev
		wakingMu.Lock()
		wakingSince = map[string]time.Time{}
		wakingMu.Unlock()
	})
	p := watcher.NormalizeProjectPath(filepath.Join(t.TempDir(), "api"))
	require.NoError(t, os.MkdirAll(p, 0o755))
	require.NoError(t, os.WriteFile(filepath.Join(p, "main.go"), []byte("package p\n\nfunc Main() {}\n"), 0o644))
	return p
}

// An agent setting a retention leaves an audit record: who, through what, when,
// and the change itself.
func TestSetProjectRetentionRecordsActorAndTime(t *testing.T) {
	p := dormancyProject(t)

	out := mustCall(t, setRetentionTool, map[string]any{"project_path": p, "retention": float64(30), "actor": "ted-lasso"})
	assert.Equal(t, "ok", out["status"])
	assert.Equal(t, "14", out["previous_retention"])
	assert.Equal(t, "default", out["previous_source"])
	ret := out["retention"].(map[string]any)
	assert.Equal(t, "30", ret["retention"])
	assert.Equal(t, "explicit", ret["source"])
	assert.Equal(t, "ted-lasso", ret["set_by"])
	assert.Equal(t, "mcp", ret["set_via"])

	events := db.ProjectLifecycleEvents(p, 5)
	require.Len(t, events, 1)
	assert.Equal(t, db.LifecycleRetentionSet, events[0].Event)
	assert.Equal(t, "default -> 30", events[0].Detail)
	assert.Equal(t, "ted-lasso", events[0].Actor)
	assert.Equal(t, "mcp", events[0].Via)
	assert.True(t, dormancyTestNow.Equal(events[0].At))

	// Without actor, the session id is recorded; "never" and "default" are accepted.
	out = mustCall(t, setRetentionTool, map[string]any{"project_path": p, "retention": "never", "session_id": "SLI-123"})
	assert.Equal(t, "never", out["retention"].(map[string]any)["retention"])
	assert.Equal(t, "SLI-123", db.GetProjectLifecycle(p).RetentionSetBy)
	out = mustCall(t, setRetentionTool, map[string]any{"project_path": p, "retention": "default"})
	assert.Equal(t, "default", out["retention"].(map[string]any)["source"])
	assert.Equal(t, "agent", db.GetProjectLifecycle(p).RetentionSetBy)
	assert.Len(t, db.ProjectLifecycleEvents(p, 5), 3)

	// Bad input is refused and recorded nowhere.
	for _, args := range []map[string]any{
		{"project_path": p, "retention": "soon"},
		{"project_path": p, "retention": float64(0)},
		{"project_path": p},
		{"project_path": filepath.Join(p, "missing"), "retention": "30"},
		{"retention": "30"},
	} {
		_, isErr := callTool(t, setRetentionTool, args)
		assert.True(t, isErr, "%v", args)
	}
	assert.Len(t, db.ProjectLifecycleEvents("", 20), 3)
}

// Setting a retention is administrative: it does not count as activity, start a
// watcher, or wake a dormant project.
func TestSetProjectRetentionDoesNotWakeOrCountAsActivity(t *testing.T) {
	p := dormancyProject(t)
	require.NoError(t, db.MarkProjectDormant(p, dormancyTestNow.Add(-time.Hour), "test"))

	texts, isErr := callToolTexts(t, setRetentionTool, map[string]any{"project_path": p, "retention": "never"})
	require.False(t, isErr)
	require.Len(t, texts, 1, "no waking notice")
	assert.True(t, db.IsProjectDormant(p))
	assert.False(t, watcher.IsActive(p))
	assert.True(t, db.GetProjectLifecycle(p).LastActivity.IsZero())
	var out map[string]any
	require.NoError(t, json.Unmarshal([]byte(texts[0]), &out))
	assert.Equal(t, true, out["retention"].(map[string]any)["dormant"])
}

// Any other tool call that names a dormant project wakes it: the call answers at
// once and says the project is waking and results are partial.
func TestToolCallWakesDormantProjectAndSaysSo(t *testing.T) {
	p := dormancyProject(t)
	require.NoError(t, db.MarkProjectDormant(p, dormancyTestNow.Add(-time.Hour), "test"))
	t.Cleanup(func() { watcher.DeleteWatcher(p) })

	texts, isErr := callToolTexts(t, "index_status", map[string]any{"project_path": p})
	require.False(t, isErr)
	require.Len(t, texts, 2, "the result plus the waking notice")
	notice := texts[1]
	assert.True(t, strings.HasPrefix(notice, "[project_waking] "+p), notice)
	assert.Contains(t, notice, "was dormant and is re-indexing in the background")
	assert.Contains(t, notice, "Results are partial")

	assert.False(t, db.IsProjectDormant(p), "the call woke the project")
	assert.True(t, watcher.IsActive(p), "through the normal watcher path")
	var status map[string]any
	require.NoError(t, json.Unmarshal([]byte(texts[0]), &status))
	assert.Equal(t, true, status["waking"])
	ret := status["retention"].(map[string]any)
	assert.Equal(t, false, ret["dormant"])
	events := db.ProjectLifecycleEvents(p, 1)
	require.Len(t, events, 1)
	assert.Equal(t, db.LifecycleWoke, events[0].Event)

	// A project that was never dormant gets no notice.
	q := watcher.NormalizeProjectPath(t.TempDir())
	t.Cleanup(func() { watcher.DeleteWatcher(q) })
	texts, _ = callToolTexts(t, "index_status", map[string]any{"project_path": q})
	assert.Len(t, texts, 1)
}

// index_status shows a project's retention, where it came from, its last
// activity and the days left; with no project it lists the dormant ones.
func TestIndexStatusShowsRetentionAndDormantProjects(t *testing.T) {
	p := dormancyProject(t)
	t.Cleanup(func() { watcher.DeleteWatcher(p) })

	out := mustCall(t, "index_status", map[string]any{"project_path": p})
	ret := out["retention"].(map[string]any)
	assert.Equal(t, "14", ret["retention"])
	assert.Equal(t, "default", ret["source"])
	assert.Equal(t, false, ret["dormant"])
	assert.Equal(t, float64(14), ret["days_until_dormant"], "the call itself is activity, so the clock starts now")
	last, err := time.Parse(time.RFC3339, ret["last_activity"].(string))
	require.NoError(t, err)
	assert.True(t, dormancyTestNow.Equal(last))
	assert.Nil(t, ret["last_activity_estimated"])
	assert.Nil(t, out["waking"])

	require.NoError(t, db.TogglePinnedProject(p, true))
	t.Cleanup(func() { db.TogglePinnedProject(p, false) })
	ret = mustCall(t, "index_status", map[string]any{"project_path": p})["retention"].(map[string]any)
	assert.Equal(t, "90", ret["retention"])
	assert.Equal(t, "pinned", ret["source"])
	assert.Equal(t, float64(90), ret["days_until_dormant"])

	asleep := filepath.Join(filepath.Dir(p), "asleep")
	require.NoError(t, os.MkdirAll(asleep, 0o755))
	require.NoError(t, db.MarkProjectDormant(asleep, dormancyTestNow.Add(-48*time.Hour), "test"))
	all := mustCall(t, "index_status", map[string]any{})
	dormancy := all["dormancy"].(map[string]any)
	settings := dormancy["settings"].(map[string]any)
	assert.Equal(t, false, settings["enabled"])
	assert.Equal(t, "14", settings["retention_default"])
	assert.Equal(t, "90", settings["retention_pinned"])
	assert.Equal(t, "never", settings["retention_base_clone"])
	list := dormancy["dormant_projects"].([]any)
	require.Len(t, list, 1)
	first := list[0].(map[string]any)
	assert.Equal(t, asleep, first["project_path"])
	assert.Equal(t, true, first["dormant"])
	assert.NotEmpty(t, first["dormant_since"])
	assert.True(t, db.IsProjectDormant(asleep), "listing dormant projects wakes none of them")
}

// The retention tool writes, so it needs the extended tier like the other write tools.
func TestSetProjectRetentionIsAnExtendedTool(t *testing.T) {
	names := func(tier Tier) map[string]bool {
		out := map[string]bool{}
		for _, tool := range FilterTools(ServerConfig{ActiveTier: tier, CodeMode: true}) {
			out[tool.Name] = true
		}
		return out
	}
	assert.False(t, names(TierCore)[setRetentionTool])
	assert.True(t, names(TierExtended)[setRetentionTool])
	assert.True(t, names(TierCore)["index_status"])
}

// A queued or running index_files directory job keeps its project awake.
func TestIndexJobBusyReason(t *testing.T) {
	project := "/tmp/busy-project"
	job := &indexJob{ID: "idx_test", Path: project + "/sub", ProjectPath: project, state: indexJobRunning}
	indexJobsMu.Lock()
	saved := indexJobs
	indexJobs = append(append([]*indexJob(nil), saved...), job)
	indexJobsMu.Unlock()
	t.Cleanup(func() {
		indexJobsMu.Lock()
		indexJobs = saved
		indexJobsMu.Unlock()
	})
	assert.Equal(t, "index job running", indexJobBusyReason(project))
	assert.Empty(t, indexJobBusyReason("/tmp/other-project"))
	job.setState(indexJobCompleted, "")
	assert.Empty(t, indexJobBusyReason(project))
}
