package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/purge"
	"github.com/coma-toast/ast-context-cache/internal/retention"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

var retentionTestNow = time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

// retentionAPI is a fresh database with a fixed clock and one indexed project
// last touched idleDays ago, with a note and a memory saved under it.
func retentionAPI(t *testing.T, idleDays int) (home, project string) {
	t.Helper()
	home = dbtest.Init(t)
	t.Cleanup(watcher.StopAll)
	for _, env := range []string{retention.EnvEnabled, retention.EnvDefault, retention.EnvPinned, retention.EnvBaseClone, retention.EnvBaseCloneRoots} {
		t.Setenv(env, "")
	}
	retention.ResetCaches()
	prev := retentionNow
	retentionNow = func() time.Time { return retentionTestNow }
	t.Cleanup(func() { retentionNow = prev })
	project = watcher.NormalizeProjectPath(filepath.Join(home, "work", "api"))
	require.NoError(t, os.MkdirAll(project, 0o755))
	seedIndexedProject(t, project, retentionTestNow.Add(-time.Duration(idleDays)*24*time.Hour))
	return home, project
}

func seedIndexedProject(t *testing.T, project string, indexedAt time.Time) {
	t.Helper()
	file := filepath.Join(project, "main.go")
	_, err := db.IndexDB.Exec(`INSERT INTO symbols (name, kind, file, start_line, end_line, project_path) VALUES ('Main','function',?,1,1,?)`, file, project)
	require.NoError(t, err)
	_, err = db.IndexDB.Exec(`INSERT INTO indexed_files (file, project_path, indexed_at) VALUES (?, ?, ?)`, file, project, indexedAt.Format(time.RFC3339))
	require.NoError(t, err)
	_, err = db.ContextDB.Exec(`INSERT INTO context_notes (ref, session_id, project_path, label, content, content_hash) VALUES (?, 'sess', ?, 'l', 'c', 'h')`, "note-"+project, project)
	require.NoError(t, err)
	_, err = db.ContextDB.Exec(`INSERT INTO structured_memory (ref, kind, scope, project_path, subject, predicate, object) VALUES (?, 'fact', 'project', ?, 's', 'p', 'o')`, "mem-"+project, project)
	require.NoError(t, err)
}

func projectRows(t *testing.T, project string) (symbols, saved int) {
	t.Helper()
	var notes, memories int
	require.NoError(t, db.IndexDB.QueryRow(`SELECT COUNT(*) FROM symbols WHERE project_path = ?`, project).Scan(&symbols))
	require.NoError(t, db.ContextDB.QueryRow(`SELECT COUNT(*) FROM context_notes WHERE project_path = ?`, project).Scan(&notes))
	require.NoError(t, db.ContextDB.QueryRow(`SELECT COUNT(*) FROM structured_memory WHERE project_path = ?`, project).Scan(&memories))
	return symbols, notes + memories
}

func callJSON(t *testing.T, handler http.HandlerFunc, method, target, body string) (int, map[string]any) {
	t.Helper()
	req := httptest.NewRequest(method, target, strings.NewReader(body))
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	handler(rec, req)
	var out map[string]any
	if rec.Body.Len() > 0 {
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out), rec.Body.String())
	}
	return rec.Code, out
}

// The overview is what the dashboard's Dormant projects section renders.
func TestRetentionOverviewListsProjectsSettingsAndReport(t *testing.T) {
	_, project := retentionAPI(t, 20)

	code, out := callJSON(t, handleRetention, http.MethodGet, "/api/retention", "")
	require.Equal(t, http.StatusOK, code)
	settings := out["settings"].(map[string]any)
	assert.Equal(t, false, settings["enabled"])
	assert.Equal(t, "14", settings["retention_default"])
	assert.Equal(t, "90", settings["retention_pinned"])
	assert.Equal(t, "never", settings["retention_base_clone"])
	assert.Empty(t, out["env_locked"])
	assert.Nil(t, out["report"], "no sweep has run yet")
	projects := out["projects"].([]any)
	require.Len(t, projects, 1)
	row := projects[0].(map[string]any)
	assert.Equal(t, project, row["project_path"])
	assert.Equal(t, "14", row["retention"])
	assert.Equal(t, "default", row["source"])
	assert.Equal(t, true, row["last_activity_estimated"])
	assert.Equal(t, float64(0), row["days_until_dormant"])
	assert.Equal(t, float64(1), row["symbols"])
	assert.Empty(t, out["dormant"])

	// One project by path, with its history.
	code, out = callJSON(t, handleRetention, http.MethodGet, "/api/retention?project_path="+project, "")
	require.Equal(t, http.StatusOK, code)
	assert.Equal(t, project, out["project"].(map[string]any)["project_path"])
}

func TestRetentionSetFromDashboardAndCLI(t *testing.T) {
	_, project := retentionAPI(t, 20)

	code, out := callJSON(t, handleRetention, http.MethodPost, "/api/retention", `{"project_path":"`+project+`","retention":"never","actor":"jason"}`)
	require.Equal(t, http.StatusOK, code, out)
	got := out["project"].(map[string]any)
	assert.Equal(t, "never", got["retention"])
	assert.Equal(t, "explicit", got["source"])
	assert.Equal(t, "jason", got["set_by"])
	assert.Equal(t, "dashboard", got["set_via"])

	code, out = callJSON(t, handleRetention, http.MethodPost, "/api/retention", `{"project_path":"`+project+`","retention":45,"via":"cli","actor":"jason"}`)
	require.Equal(t, http.StatusOK, code, out)
	assert.Equal(t, "45", out["project"].(map[string]any)["retention"])
	assert.Equal(t, "cli", out["project"].(map[string]any)["set_via"])

	code, out = callJSON(t, handleRetention, http.MethodPost, "/api/retention", `{"project_path":"`+project+`","retention":"default"}`)
	require.Equal(t, http.StatusOK, code, out)
	assert.Equal(t, "default", out["project"].(map[string]any)["source"])

	events := db.ProjectLifecycleEvents(project, 10)
	require.Len(t, events, 3)
	assert.Equal(t, "45 -> default", events[0].Detail)
	assert.Equal(t, "dashboard", events[0].Actor, "with no actor given, the surface is recorded")
	assert.True(t, retentionTestNow.Equal(events[0].At))

	for _, body := range []string{`{"project_path":"` + project + `","retention":"soon"}`, `{"retention":"30"}`, `not json`} {
		code, out = callJSON(t, handleRetention, http.MethodPost, "/api/retention", body)
		assert.Equal(t, http.StatusBadRequest, code, body)
		assert.NotEmpty(t, out["error"], body)
	}
	code, _ = callJSON(t, handleRetention, http.MethodDelete, "/api/retention", "")
	assert.Equal(t, http.StatusMethodNotAllowed, code)
}

// The per-instance switch and defaults are saved through their own endpoint;
// an invalid value changes nothing.
func TestRetentionSettingsSaveAndValidate(t *testing.T) {
	home, _ := retentionAPI(t, 20)
	roots := filepath.Join(home, "clones")

	code, out := callJSON(t, handleRetentionSettings, http.MethodPost, "/api/retention/settings",
		`{"enabled":true,"retention_default":21,"retention_pinned":"never","retention_base_clone":"365","base_clone_roots":["`+roots+`",""]}`)
	require.Equal(t, http.StatusOK, code, out)
	s := retention.LoadSettings()
	assert.True(t, s.Enabled)
	assert.Equal(t, retention.Days(21), s.Default)
	assert.Equal(t, retention.Never, s.Pinned)
	assert.Equal(t, retention.Days(365), s.BaseClone)
	assert.Equal(t, []string{roots}, s.BaseCloneRoots)

	// Only the fields sent change.
	code, _ = callJSON(t, handleRetentionSettings, http.MethodPost, "/api/retention/settings", `{"enabled":false}`)
	require.Equal(t, http.StatusOK, code)
	s = retention.LoadSettings()
	assert.False(t, s.Enabled)
	assert.Equal(t, retention.Days(21), s.Default)

	for _, body := range []string{`{"enabled":true,"retention_default":"0"}`, `{"enabled":true,"base_clone_roots":["relative/path"]}`} {
		code, out = callJSON(t, handleRetentionSettings, http.MethodPost, "/api/retention/settings", body)
		assert.Equal(t, http.StatusBadRequest, code, body)
		assert.NotEmpty(t, out["error"])
		assert.False(t, retention.LoadSettings().Enabled, "a rejected save must not flip the switch: %s", body)
	}

	// A setting pinned by the environment is reported so the dashboard can lock it.
	t.Setenv(retention.EnvEnabled, "true")
	_, out = callJSON(t, handleRetention, http.MethodGet, "/api/retention", "")
	assert.Equal(t, []any{retention.SettingEnabled}, out["env_locked"])
	code, _ = callJSON(t, handleRetentionSettings, http.MethodGet, "/api/retention/settings", "")
	assert.Equal(t, http.StatusMethodNotAllowed, code)
}

// The sweep endpoint previews by default, and a real run obeys the instance switch.
func TestRetentionSweepEndpoint(t *testing.T) {
	_, project := retentionAPI(t, 20)
	sweep := func(body string) map[string]any {
		code, out := callJSON(t, handleRetentionSweep, http.MethodPost, "/api/retention/sweep", body)
		require.Equal(t, http.StatusOK, code, out)
		return out
	}
	outcome := func(out map[string]any) string {
		list := out["candidates"].([]any)
		require.Len(t, list, 1)
		require.Equal(t, project, list[0].(map[string]any)["project_path"])
		return list[0].(map[string]any)["outcome"].(string)
	}

	// No body: a dry run.
	out := sweep("")
	assert.Equal(t, true, out["dry_run"])
	assert.Equal(t, retention.OutcomeWouldGoDormant, outcome(out))

	// A real run with the switch off still only reports, and stores the report.
	out = sweep(`{"dry_run":false}`)
	assert.Equal(t, false, out["enabled"])
	assert.Equal(t, retention.OutcomeWouldGoDormant, outcome(out))
	symbols, _ := projectRows(t, project)
	assert.Equal(t, 1, symbols)
	_, overview := callJSON(t, handleRetention, http.MethodGet, "/api/retention", "")
	assert.Equal(t, float64(1), overview["report"].(map[string]any)["would_go_dormant"])

	// Switched on, even a preview drops nothing.
	require.NoError(t, db.SetSetting(retention.SettingEnabled, "true"))
	out = sweep(`{"dry_run":true}`)
	assert.Equal(t, retention.OutcomeWouldGoDormant, outcome(out))
	symbols, _ = projectRows(t, project)
	assert.Equal(t, 1, symbols)

	// A real run makes it dormant: index dropped, saved things kept, listed as dormant.
	out = sweep(`{"dry_run":false}`)
	assert.Equal(t, retention.OutcomeWentDormant, outcome(out))
	symbols, saved := projectRows(t, project)
	assert.Equal(t, 0, symbols)
	assert.Equal(t, 2, saved)
	_, overview = callJSON(t, handleRetention, http.MethodGet, "/api/retention", "")
	assert.Empty(t, overview["projects"])
	dormant := overview["dormant"].([]any)
	require.Len(t, dormant, 1)
	assert.Equal(t, project, dormant[0].(map[string]any)["project_path"])

	code, _ := callJSON(t, handleRetentionSweep, http.MethodPut, "/api/retention/sweep", "")
	assert.Equal(t, http.StatusMethodNotAllowed, code)
}

// GET reports the switch, the running sweep and the last report; scope narrows a
// sweep; background starts one and returns before it finishes.
func TestRetentionSweepStatusScopeAndBackground(t *testing.T) {
	_, project := retentionAPI(t, 20)
	post := func(body string) (int, map[string]any) {
		return callJSON(t, handleRetentionSweep, http.MethodPost, "/api/retention/sweep", body)
	}
	status := func() map[string]any {
		code, out := callJSON(t, handleRetentionSweep, http.MethodGet, "/api/retention/sweep", "")
		require.Equal(t, http.StatusOK, code)
		return out
	}

	out := status()
	assert.Equal(t, false, out["enabled"])
	assert.NotContains(t, out, "running")
	assert.NotContains(t, out, "report")

	code, out := post(`{"scope":"everything"}`)
	assert.Equal(t, http.StatusBadRequest, code)
	assert.Contains(t, out["error"], "scope")

	// The test project is a standalone one: a spaces sweep does not see it.
	code, out = post(`{"dry_run":true,"scope":"spaces"}`)
	require.Equal(t, http.StatusOK, code)
	assert.Equal(t, "spaces", out["scope"])
	assert.Equal(t, float64(0), out["checked"])
	assert.Empty(t, out["candidates"])
	code, out = post(`{"dry_run":true,"scope":"projects"}`)
	require.Equal(t, http.StatusOK, code)
	assert.Equal(t, float64(1), out["would_go_dormant"])

	// A real background run with the switch on: 202 now, the report on GET later.
	require.NoError(t, db.SetSetting(retention.SettingEnabled, "true"))
	code, out = post(`{"dry_run":false,"scope":"projects","background":true}`)
	require.Equal(t, http.StatusAccepted, code, out)
	assert.Equal(t, true, out["enabled"])
	require.Eventually(t, func() bool {
		s := status()
		_, running := s["running"]
		report, ok := s["report"].(map[string]any)
		return !running && ok && report["went_dormant"] == float64(1)
	}, 10*time.Second, 10*time.Millisecond)
	symbols, saved := projectRows(t, project)
	assert.Equal(t, 0, symbols)
	assert.Equal(t, 2, saved)
	assert.Equal(t, "projects", status()["report"].(map[string]any)["scope"])
}

// While a sweep runs, GET shows it and a second background start gets 409.
func TestRetentionSweepBackgroundConflict(t *testing.T) {
	retentionAPI(t, 20)
	require.NoError(t, db.SetSetting(retention.SettingEnabled, "true"))
	entered, release := make(chan struct{}), make(chan struct{})
	retention.RegisterBusyProbe(func(string) string {
		select {
		case <-release:
		default:
			close(entered)
			<-release
		}
		return ""
	})
	code, _ := callJSON(t, handleRetentionSweep, http.MethodPost, "/api/retention/sweep", `{"dry_run":false,"background":true}`)
	require.Equal(t, http.StatusAccepted, code)
	<-entered
	_, out := callJSON(t, handleRetentionSweep, http.MethodGet, "/api/retention/sweep", "")
	require.Contains(t, out, "running")
	assert.Equal(t, false, out["running"].(map[string]any)["dry_run"])
	code, out = callJSON(t, handleRetentionSweep, http.MethodPost, "/api/retention/sweep", `{"dry_run":false,"background":true}`)
	assert.Equal(t, http.StatusConflict, code)
	assert.Contains(t, out["error"], "already running")
	close(release)
	require.Eventually(t, func() bool {
		_, s := callJSON(t, handleRetentionSweep, http.MethodGet, "/api/retention/sweep", "")
		_, running := s["running"]
		return !running
	}, 10*time.Second, 10*time.Millisecond)
}

// Spaces Refresh and Prune drop the index of a project whose folder is gone and
// keep its notes and memory. The explicit Delete is still a full delete.
func TestMissingFolderActionsKeepNotesAndFullDeleteStillDeletes(t *testing.T) {
	home, kept := retentionAPI(t, 1)
	t.Setenv("WTG_CONFIG", filepath.Join(home, "no-wtg-config.toml"))
	inSpace := watcher.NormalizeProjectPath(filepath.Join(home, "spaces", "retired", "api"))
	elsewhere := watcher.NormalizeProjectPath(filepath.Join(home, "work", "gone"))
	for _, p := range []string{inSpace, elsewhere} {
		require.NoError(t, os.MkdirAll(p, 0o755))
		seedIndexedProject(t, p, retentionTestNow)
	}
	require.NoError(t, os.RemoveAll(filepath.Join(home, "spaces")))
	require.NoError(t, os.RemoveAll(elsewhere))

	// Spaces Refresh.
	rec := httptest.NewRecorder()
	handleReconcileSpaces(rec, httptest.NewRequest(http.MethodPost, "/api/reconcile-spaces", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	symbols, saved := projectRows(t, inSpace)
	assert.Equal(t, 0, symbols, "the missing space checkout loses its index")
	assert.Equal(t, 2, saved, "and keeps its note and memory")

	// Prune (the sweep step of it; the rest is VACUUM and retention of other tables).
	runPrune()
	symbols, saved = projectRows(t, elsewhere)
	assert.Equal(t, 0, symbols)
	assert.Equal(t, 2, saved, "Prune keeps the notes and memory of a missing project")
	symbols, _ = projectRows(t, kept)
	assert.Equal(t, 1, symbols, "a project still on disk is untouched")

	// The explicit Delete action removes everything.
	req := httptest.NewRequest(http.MethodPost, "/api/delete", strings.NewReader(`{"project_path":"`+elsewhere+`"}`))
	rec = httptest.NewRecorder()
	handleDeleteProject(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), `"status":"queued"`, "the delete is queued, not run inside the request")
	purge.WaitForRemovals()
	_, saved = projectRows(t, elsewhere)
	assert.Equal(t, 0, saved, "the full delete still deletes notes and memory")
	_, saved = projectRows(t, inSpace)
	assert.Equal(t, 2, saved)
}

// Reset rebuilds a project's index. It is not a delete: what was saved stays.
func TestResetProjectKeepsNotesAndMemory(t *testing.T) {
	_, project := retentionAPI(t, 1)
	for _, c := range []struct {
		handler http.HandlerFunc
		target  string
	}{{handleResetProject, "/api/reset-project"}, {handleReset, "/api/reset"}} {
		seedSymbol := func() {
			_, err := db.IndexDB.Exec(`INSERT INTO symbols (name, kind, file, start_line, end_line, project_path) VALUES ('Again','function',?,1,1,?)`, filepath.Join(project, "main.go"), project)
			require.NoError(t, err)
		}
		seedSymbol()
		code, out := callJSON(t, c.handler, http.MethodPost, c.target, `{"project_path":"`+project+`"}`)
		require.Equal(t, http.StatusOK, code, out)
		symbols, saved := projectRows(t, project)
		assert.Equal(t, 0, symbols, c.target)
		assert.Equal(t, 2, saved, "%s must keep the note and the memory", c.target)
	}
}
