package db

import (
	"database/sql"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/errs"
)

// Lifecycle events recorded in project_lifecycle_events.
const (
	LifecycleRetentionSet = "retention_set"
	LifecycleWentDormant  = "went_dormant"
	LifecycleWoke         = "woke"
)

const (
	createProjectLifecycleTable = `CREATE TABLE IF NOT EXISTS project_lifecycle (
		project_path TEXT PRIMARY KEY,
		retention TEXT NOT NULL DEFAULT '',
		retention_set_by TEXT NOT NULL DEFAULT '',
		retention_set_via TEXT NOT NULL DEFAULT '',
		retention_set_at INTEGER NOT NULL DEFAULT 0,
		last_activity_at INTEGER NOT NULL DEFAULT 0,
		activity_estimated INTEGER NOT NULL DEFAULT 0,
		dormant_at INTEGER NOT NULL DEFAULT 0
	)`
	createProjectLifecycleEventsTable = `CREATE TABLE IF NOT EXISTS project_lifecycle_events (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		project_path TEXT NOT NULL,
		event TEXT NOT NULL,
		detail TEXT NOT NULL DEFAULT '',
		actor TEXT NOT NULL DEFAULT '',
		via TEXT NOT NULL DEFAULT '',
		at INTEGER NOT NULL
	)`
	createProjectLifecycleEventsIndex = `CREATE INDEX IF NOT EXISTS idx_project_lifecycle_events_project ON project_lifecycle_events(project_path, id)`

	selectProjectLifecycleColumns = `SELECT project_path, retention, retention_set_by, retention_set_via, retention_set_at, last_activity_at, activity_estimated, dormant_at FROM project_lifecycle`
	selectProjectLifecycleQuery   = selectProjectLifecycleColumns + ` WHERE project_path = ?`
	selectDormantProjectsQuery    = `SELECT project_path FROM project_lifecycle WHERE dormant_at > 0`
	upsertProjectRetentionQuery   = `INSERT INTO project_lifecycle (project_path, retention, retention_set_by, retention_set_via, retention_set_at) VALUES (?, ?, ?, ?, ?)
		ON CONFLICT(project_path) DO UPDATE SET retention = excluded.retention, retention_set_by = excluded.retention_set_by,
			retention_set_via = excluded.retention_set_via, retention_set_at = excluded.retention_set_at`
	// A recorded activity replaces an estimate, and never moves the clock backwards.
	upsertProjectActivityQuery = `INSERT INTO project_lifecycle (project_path, last_activity_at, activity_estimated) VALUES (?, ?, 0)
		ON CONFLICT(project_path) DO UPDATE SET
			last_activity_at = CASE WHEN activity_estimated = 1 OR excluded.last_activity_at > last_activity_at THEN excluded.last_activity_at ELSE last_activity_at END,
			activity_estimated = 0`
	// An estimate is only ever written when nothing is recorded yet.
	seedProjectActivityQuery = `INSERT INTO project_lifecycle (project_path, last_activity_at, activity_estimated) VALUES (?, ?, 1)
		ON CONFLICT(project_path) DO UPDATE SET last_activity_at = excluded.last_activity_at, activity_estimated = 1
			WHERE last_activity_at = 0`
	upsertProjectDormantQuery = `INSERT INTO project_lifecycle (project_path, dormant_at) VALUES (?, ?)
		ON CONFLICT(project_path) DO UPDATE SET dormant_at = excluded.dormant_at`
	clearProjectDormantQuery         = `UPDATE project_lifecycle SET dormant_at = 0 WHERE project_path = ? AND dormant_at > 0`
	insertProjectLifecycleEventQuery = `INSERT INTO project_lifecycle_events (project_path, event, detail, actor, via, at) VALUES (?, ?, ?, ?, ?, ?)`
	selectProjectLifecycleEventsBase = `SELECT id, project_path, event, detail, actor, via, at FROM project_lifecycle_events`
	deleteProjectLifecycleQuery      = `DELETE FROM project_lifecycle WHERE project_path = ?`
	deleteProjectLifecycleEventsQry  = `DELETE FROM project_lifecycle_events WHERE project_path = ?`
	selectNewestProjectQueryQuery    = `SELECT COALESCE(MAX(timestamp), '') FROM queries WHERE project_path = ?`
	selectNewestIndexedAtQuery       = `SELECT COALESCE(MAX(indexed_at), '') FROM indexed_files WHERE project_path = ?`
)

// ProjectLifecycle is one project's retention setting, last activity and dormant state.
// A zero time means "not set".
type ProjectLifecycle struct {
	ProjectPath string
	// Retention is the explicit setting: "" (none), "never", or a number of days.
	Retention         string
	RetentionSetBy    string
	RetentionSetVia   string
	RetentionSetAt    time.Time
	LastActivity      time.Time
	ActivityEstimated bool
	DormantAt         time.Time
}

// ProjectLifecycleEvent is one audit row: a retention change, a project going
// dormant, or a project waking.
type ProjectLifecycleEvent struct {
	ID          int64     `json:"id"`
	ProjectPath string    `json:"project_path"`
	Event       string    `json:"event"`
	Detail      string    `json:"detail,omitempty"`
	Actor       string    `json:"actor,omitempty"`
	Via         string    `json:"via,omitempty"`
	At          time.Time `json:"at"`
}

var (
	lifecycleMu sync.Mutex
	// pendingActivity holds activity not yet written to usage.db, so a tool call
	// or file event costs a map write and nothing else.
	pendingActivity = map[string]time.Time{}
	// dormantSet mirrors project_lifecycle.dormant_at > 0 for the per-tool-call check.
	dormantSet    map[string]bool
	dormantLoaded bool
)

// resetProjectLifecycleCache drops in-memory lifecycle state when the pools are
// reassigned (Init, InitUsage), so nothing from another data directory leaks in.
func resetProjectLifecycleCache() {
	lifecycleMu.Lock()
	defer lifecycleMu.Unlock()
	pendingActivity = map[string]time.Time{}
	dormantSet = nil
	dormantLoaded = false
}

func unixOrZero(t time.Time) int64 {
	if t.IsZero() {
		return 0
	}
	return t.Unix()
}

func timeOrZero(sec int64) time.Time {
	if sec <= 0 {
		return time.Time{}
	}
	return time.Unix(sec, 0)
}

// TouchProjectActivity records activity for a project at the given time. It only
// updates memory; FlushProjectActivity persists it.
func TouchProjectActivity(projectPath string, at time.Time) {
	if projectPath == "" || at.IsZero() {
		return
	}
	lifecycleMu.Lock()
	if at.After(pendingActivity[projectPath]) {
		pendingActivity[projectPath] = at
	}
	lifecycleMu.Unlock()
}

// FlushProjectActivity writes pending activity to usage.db and returns how many
// projects were written. Entries that fail to write stay pending.
func FlushProjectActivity() int {
	if DB == nil {
		return 0
	}
	lifecycleMu.Lock()
	batch := pendingActivity
	pendingActivity = map[string]time.Time{}
	lifecycleMu.Unlock()
	if len(batch) == 0 {
		return 0
	}
	n := 0
	for p, at := range batch {
		if _, err := DB.Exec(upsertProjectActivityQuery, p, at.Unix()); err != nil {
			logger.Warn("Failed to persist project activity", "project_path", p, "error", err)
			TouchProjectActivity(p, at)
			continue
		}
		n++
	}
	return n
}

// SeedProjectActivity stores an estimated last activity for a project that has
// none recorded yet. It never overwrites a recorded value.
func SeedProjectActivity(projectPath string, at time.Time) {
	if DB == nil || projectPath == "" || at.IsZero() {
		return
	}
	if _, err := DB.Exec(seedProjectActivityQuery, projectPath, at.Unix()); err != nil {
		logger.Warn("Failed to seed project activity", "project_path", projectPath, "error", err)
	}
}

func scanProjectLifecycle(scan func(dest ...interface{}) error) (ProjectLifecycle, error) {
	var l ProjectLifecycle
	var setAt, last, dormant int64
	var est int
	if err := scan(&l.ProjectPath, &l.Retention, &l.RetentionSetBy, &l.RetentionSetVia, &setAt, &last, &est, &dormant); err != nil {
		return l, err
	}
	l.RetentionSetAt, l.LastActivity, l.DormantAt = timeOrZero(setAt), timeOrZero(last), timeOrZero(dormant)
	l.ActivityEstimated = est == 1
	return l, nil
}

// withPending overlays activity not yet flushed.
func withPending(l ProjectLifecycle) ProjectLifecycle {
	lifecycleMu.Lock()
	at, ok := pendingActivity[l.ProjectPath]
	lifecycleMu.Unlock()
	if ok && (l.ActivityEstimated || at.After(l.LastActivity)) {
		l.LastActivity, l.ActivityEstimated = at, false
	}
	return l
}

// GetProjectLifecycle returns the stored lifecycle row for a project, including
// activity not yet flushed. A project with no row yields a zero value with its path set.
func GetProjectLifecycle(projectPath string) ProjectLifecycle {
	l := ProjectLifecycle{ProjectPath: projectPath}
	if DB != nil && projectPath != "" {
		if got, err := scanProjectLifecycle(DB.QueryRow(selectProjectLifecycleQuery, projectPath).Scan); err == nil {
			l = got
		}
	}
	return withPending(l)
}

// ListProjectLifecycles returns every stored lifecycle row keyed by project path,
// plus projects that only have unflushed activity.
func ListProjectLifecycles() map[string]ProjectLifecycle {
	out := map[string]ProjectLifecycle{}
	if DB != nil {
		if rows, err := DB.Query(selectProjectLifecycleColumns); err == nil {
			for rows.Next() {
				if l, err := scanProjectLifecycle(rows.Scan); err == nil {
					out[l.ProjectPath] = l
				}
			}
			rows.Close()
		}
	}
	lifecycleMu.Lock()
	paths := make([]string, 0, len(pendingActivity))
	for p := range pendingActivity {
		paths = append(paths, p)
	}
	lifecycleMu.Unlock()
	for _, p := range paths {
		if _, ok := out[p]; !ok {
			out[p] = ProjectLifecycle{ProjectPath: p}
		}
	}
	for p, l := range out {
		out[p] = withPending(l)
	}
	return out
}

// SetProjectRetention stores an explicit retention for a project ("" clears it,
// "never", or a number of days as text) and records who set it, how and when.
// Validation of the value is the caller's job (see package retention).
func SetProjectRetention(projectPath, value, actor, via string, at time.Time) error {
	if DB == nil {
		return errs.New("usage database not open")
	}
	if projectPath == "" {
		return errs.NewCode(errs.CodeInvalidInput, "project_path required")
	}
	prev := GetProjectLifecycle(projectPath).Retention
	tx, err := DB.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.Exec(upsertProjectRetentionQuery, projectPath, value, actor, via, at.Unix()); err != nil {
		return errs.WrapMessage("failed to store retention", err, "project_path", projectPath)
	}
	detail := lifecycleValueLabel(prev) + " -> " + lifecycleValueLabel(value)
	if _, err := tx.Exec(insertProjectLifecycleEventQuery, projectPath, LifecycleRetentionSet, detail, actor, via, at.Unix()); err != nil {
		return errs.WrapMessage("failed to record retention change", err, "project_path", projectPath)
	}
	return tx.Commit()
}

func lifecycleValueLabel(v string) string {
	if v == "" {
		return "default"
	}
	return v
}

func loadDormantLocked() {
	if dormantLoaded || DB == nil {
		return
	}
	set := map[string]bool{}
	rows, err := DB.Query(selectDormantProjectsQuery)
	if err != nil {
		return
	}
	defer rows.Close()
	for rows.Next() {
		var p string
		if rows.Scan(&p) == nil {
			set[p] = true
		}
	}
	dormantSet, dormantLoaded = set, true
}

// IsProjectDormant reports whether the project is dormant. It reads memory after
// the first call, so it is cheap enough for every tool call.
func IsProjectDormant(projectPath string) bool {
	if projectPath == "" {
		return false
	}
	lifecycleMu.Lock()
	defer lifecycleMu.Unlock()
	loadDormantLocked()
	return dormantSet[projectPath]
}

// DormantProjects returns the sorted paths of every dormant project.
func DormantProjects() []string {
	lifecycleMu.Lock()
	loadDormantLocked()
	out := make([]string, 0, len(dormantSet))
	for p := range dormantSet {
		out = append(out, p)
	}
	lifecycleMu.Unlock()
	sort.Strings(out)
	return out
}

// MarkProjectDormant records that the project went dormant.
func MarkProjectDormant(projectPath string, at time.Time, detail string) error {
	if DB == nil {
		return errs.New("usage database not open")
	}
	if _, err := DB.Exec(upsertProjectDormantQuery, projectPath, at.Unix()); err != nil {
		return errs.WrapMessage("failed to mark project dormant", err, "project_path", projectPath)
	}
	recordLifecycleEvent(DB, projectPath, LifecycleWentDormant, detail, "", "sweep", at)
	lifecycleMu.Lock()
	loadDormantLocked()
	if dormantSet != nil {
		dormantSet[projectPath] = true
	}
	lifecycleMu.Unlock()
	return nil
}

// WakeProject clears the dormant marker and records the wake. It reports false,
// and does nothing, when the project was not dormant.
func WakeProject(projectPath string, at time.Time, detail string) bool {
	if !IsProjectDormant(projectPath) || DB == nil {
		return false
	}
	if _, err := DB.Exec(clearProjectDormantQuery, projectPath); err != nil {
		logger.Warn("Failed to clear dormant marker", "project_path", projectPath, "error", err)
		return false
	}
	lifecycleMu.Lock()
	delete(dormantSet, projectPath)
	lifecycleMu.Unlock()
	recordLifecycleEvent(DB, projectPath, LifecycleWoke, detail, "", "", at)
	return true
}

func recordLifecycleEvent(e Execer, projectPath, event, detail, actor, via string, at time.Time) {
	if _, err := e.Exec(insertProjectLifecycleEventQuery, projectPath, event, detail, actor, via, at.Unix()); err != nil {
		logger.Warn("Failed to record project lifecycle event", "project_path", projectPath, "event", event, "error", err)
	}
}

// ProjectLifecycleEvents returns the newest lifecycle events, for one project or
// (projectPath "") for all.
func ProjectLifecycleEvents(projectPath string, limit int) []ProjectLifecycleEvent {
	out := []ProjectLifecycleEvent{}
	if DB == nil {
		return out
	}
	if limit <= 0 {
		limit = 50
	}
	q, args := selectProjectLifecycleEventsBase, []interface{}{}
	if projectPath != "" {
		q += ` WHERE project_path = ?`
		args = append(args, projectPath)
	}
	q += ` ORDER BY id DESC LIMIT ?`
	args = append(args, limit)
	rows, err := DB.Query(q, args...)
	if err != nil {
		return out
	}
	defer rows.Close()
	for rows.Next() {
		var e ProjectLifecycleEvent
		var at int64
		if rows.Scan(&e.ID, &e.ProjectPath, &e.Event, &e.Detail, &e.Actor, &e.Via, &at) == nil {
			e.At = timeOrZero(at)
			out = append(out, e)
		}
	}
	return out
}

// DeleteProjectLifecycle removes a project's retention, activity, dormant marker
// and audit rows. Only the full delete uses it.
func DeleteProjectLifecycle(projectPath string) {
	lifecycleMu.Lock()
	delete(pendingActivity, projectPath)
	delete(dormantSet, projectPath)
	lifecycleMu.Unlock()
	if DB == nil {
		return
	}
	DB.Exec(deleteProjectLifecycleQuery, projectPath)
	DB.Exec(deleteProjectLifecycleEventsQry, projectPath)
}

// EstimateProjectActivity is the fallback for a project with no recorded
// activity: the later of its newest indexed-file time and its newest query time.
// A zero time means there is nothing to estimate from.
func EstimateProjectActivity(projectPath string) time.Time {
	var newest time.Time
	consider := func(raw string) {
		if t, ok := parseStoredTime(raw); ok && t.After(newest) {
			newest = t
		}
	}
	if conn, err := IndexReader(); err == nil {
		var raw string
		if conn.QueryRow(selectNewestIndexedAtQuery, projectPath).Scan(&raw) == nil {
			consider(raw)
		}
	}
	if DB != nil {
		var raw string
		if DB.QueryRow(selectNewestProjectQueryQuery, projectPath).Scan(&raw) == nil {
			consider(raw)
		}
	}
	return newest
}

var storedTimeLayouts = []string{
	time.RFC3339Nano,
	"2006-01-02 15:04:05.999999999-07:00",
	"2006-01-02 15:04:05.999999999 -0700 MST",
	"2006-01-02T15:04:05.999999999",
	"2006-01-02 15:04:05.999999999",
}

// parseStoredTime reads the timestamp spellings found in indexed_files.indexed_at
// and queries.timestamp. Values without a zone are UTC.
func parseStoredTime(raw string) (time.Time, bool) {
	if raw == "" {
		return time.Time{}, false
	}
	// go-sqlite3 may append a monotonic clock reading ("m=+0.123") to a time.Time
	// stored through its String form; drop it.
	if i := strings.Index(raw, " m="); i > 0 {
		raw = raw[:i]
	}
	for _, layout := range storedTimeLayouts {
		if t, err := time.Parse(layout, raw); err == nil {
			return t, true
		}
	}
	return time.Time{}, false
}

const (
	selectNewestIndexedAtByProjectQuery = `SELECT project_path, MAX(indexed_at) FROM indexed_files WHERE project_path IS NOT NULL AND project_path != '' GROUP BY project_path`
	selectNewestQueryByProjectQuery     = `SELECT project_path, MAX(timestamp) FROM queries WHERE project_path IS NOT NULL AND project_path != '' GROUP BY project_path`
)

// EstimateAllProjectActivity is EstimateProjectActivity for every project in two
// grouped queries, for callers that need many of them (the sweep, the dashboard).
func EstimateAllProjectActivity() map[string]time.Time {
	out := map[string]time.Time{}
	collect := func(conn interface {
		Query(query string, args ...interface{}) (*sql.Rows, error)
	}, query string,
	) {
		rows, err := conn.Query(query)
		if err != nil {
			return
		}
		defer rows.Close()
		for rows.Next() {
			var p, raw string
			if rows.Scan(&p, &raw) != nil {
				continue
			}
			if t, ok := parseStoredTime(raw); ok && t.After(out[p]) {
				out[p] = t
			}
		}
	}
	if conn, err := IndexReader(); err == nil {
		collect(conn, selectNewestIndexedAtByProjectQuery)
	}
	if DB != nil {
		collect(DB, selectNewestQueryByProjectQuery)
	}
	return out
}

// ClearProjectDormant drops a dormant marker without recording a wake, for a
// dormant project whose folder no longer exists.
func ClearProjectDormant(projectPath string) {
	if DB == nil {
		return
	}
	if _, err := DB.Exec(clearProjectDormantQuery, projectPath); err != nil {
		return
	}
	lifecycleMu.Lock()
	delete(dormantSet, projectPath)
	lifecycleMu.Unlock()
}

// DormantProjectCount is how many projects are dormant, from memory.
func DormantProjectCount() int {
	lifecycleMu.Lock()
	defer lifecycleMu.Unlock()
	loadDormantLocked()
	return len(dormantSet)
}
