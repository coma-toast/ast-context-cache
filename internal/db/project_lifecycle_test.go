package db

import (
	"database/sql"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func initLifecycleDB(t *testing.T) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("DB_PATH", "")
	t.Cleanup(Close)
	require.NoError(t, Init())
}

func lifecycleRowCount(t *testing.T) int {
	t.Helper()
	var n int
	require.NoError(t, DB.QueryRow(`SELECT COUNT(*) FROM project_lifecycle`).Scan(&n))
	return n
}

var lifecycleT0 = time.Unix(1_800_000_000, 0)

// A tool call or file event must cost no database write: activity is held in
// memory until the periodic flush.
func TestTouchProjectActivityWritesNothingUntilFlushed(t *testing.T) {
	initLifecycleDB(t)
	TouchProjectActivity("/p", lifecycleT0)
	TouchProjectActivity("/p", lifecycleT0.Add(time.Hour))
	TouchProjectActivity("/p", lifecycleT0.Add(time.Minute)) // older: ignored
	assert.Equal(t, 0, lifecycleRowCount(t), "no write on the hot path")
	// Readers still see it.
	assert.Equal(t, lifecycleT0.Add(time.Hour), GetProjectLifecycle("/p").LastActivity)
	assert.Contains(t, ListProjectLifecycles(), "/p")

	assert.Equal(t, 1, FlushProjectActivity())
	assert.Equal(t, 1, lifecycleRowCount(t))
	assert.Equal(t, 0, FlushProjectActivity(), "nothing left to flush")
	got := GetProjectLifecycle("/p")
	assert.Equal(t, lifecycleT0.Add(time.Hour), got.LastActivity)
	assert.False(t, got.ActivityEstimated)

	// A later flush never moves the clock backwards.
	TouchProjectActivity("/p", lifecycleT0)
	FlushProjectActivity()
	assert.Equal(t, lifecycleT0.Add(time.Hour), GetProjectLifecycle("/p").LastActivity)
}

func TestSeedProjectActivityIsOnlyAnEstimate(t *testing.T) {
	initLifecycleDB(t)
	SeedProjectActivity("/p", lifecycleT0)
	got := GetProjectLifecycle("/p")
	assert.Equal(t, lifecycleT0, got.LastActivity)
	assert.True(t, got.ActivityEstimated)

	// Seeding again does not move a stored value.
	SeedProjectActivity("/p", lifecycleT0.Add(48*time.Hour))
	assert.Equal(t, lifecycleT0, GetProjectLifecycle("/p").LastActivity)

	// Recorded activity replaces the estimate, even when it is older than it.
	TouchProjectActivity("/p", lifecycleT0.Add(-time.Hour))
	assert.False(t, GetProjectLifecycle("/p").ActivityEstimated, "pending activity already wins on read")
	FlushProjectActivity()
	got = GetProjectLifecycle("/p")
	assert.Equal(t, lifecycleT0.Add(-time.Hour), got.LastActivity)
	assert.False(t, got.ActivityEstimated)

	// And a seed never overwrites recorded activity.
	SeedProjectActivity("/p", lifecycleT0.Add(72*time.Hour))
	assert.Equal(t, lifecycleT0.Add(-time.Hour), GetProjectLifecycle("/p").LastActivity)
}

// Until activity is recorded, it is estimated as the later of the newest
// indexed-file time and the newest query time.
func TestEstimateProjectActivityTakesTheLaterOfIndexAndQueryTimes(t *testing.T) {
	initLifecycleDB(t)
	indexed := time.Date(2026, 11, 1, 10, 0, 0, 0, time.UTC)
	queried := time.Date(2026, 11, 5, 9, 30, 0, 0, time.UTC)
	seed := func(project string, indexedAt, queriedAt time.Time) {
		if !indexedAt.IsZero() {
			_, err := IndexDB.Exec(`INSERT INTO indexed_files (file, project_path, indexed_at) VALUES (?, ?, ?)`, project+"/old.go", project, indexedAt.Add(-24*time.Hour).Format(time.RFC3339))
			require.NoError(t, err)
			_, err = IndexDB.Exec(`INSERT INTO indexed_files (file, project_path, indexed_at) VALUES (?, ?, ?)`, project+"/a.go", project, indexedAt.Format(time.RFC3339))
			require.NoError(t, err)
		}
		if !queriedAt.IsZero() {
			_, err := DB.Exec(`INSERT INTO queries (timestamp, tool_name, project_path) VALUES (?, 'index_status', ?)`, queriedAt.Format(time.RFC3339), project)
			require.NoError(t, err)
		}
	}
	seed("/query-newer", indexed, queried)
	seed("/index-newer", queried, indexed)
	seed("/index-only", indexed, time.Time{})
	seed("/query-only", time.Time{}, queried)

	for project, want := range map[string]time.Time{
		"/query-newer": queried, "/index-newer": queried, "/index-only": indexed, "/query-only": queried,
	} {
		assert.True(t, want.Equal(EstimateProjectActivity(project)), "%s: got %s want %s", project, EstimateProjectActivity(project), want)
	}
	assert.True(t, EstimateProjectActivity("/unknown").IsZero(), "nothing to estimate from")

	all := EstimateAllProjectActivity()
	assert.Len(t, all, 4)
	assert.True(t, queried.Equal(all["/query-newer"]))
	assert.True(t, indexed.Equal(all["/index-only"]))
}

func TestParseStoredTimeReadsBothStoredSpellings(t *testing.T) {
	for raw, want := range map[string]time.Time{
		"2026-11-01T10:00:00Z":      time.Date(2026, 11, 1, 10, 0, 0, 0, time.UTC),
		"2026-11-01T05:00:00-05:00": time.Date(2026, 11, 1, 10, 0, 0, 0, time.UTC),
		"2026-11-01 10:00:00":       time.Date(2026, 11, 1, 10, 0, 0, 0, time.UTC),
	} {
		got, ok := parseStoredTime(raw)
		require.True(t, ok, raw)
		assert.True(t, want.Equal(got), raw)
	}
	_, ok := parseStoredTime("")
	assert.False(t, ok)
	_, ok = parseStoredTime("not a time")
	assert.False(t, ok)
}

func TestSetProjectRetentionRecordsWhoAndWhen(t *testing.T) {
	initLifecycleDB(t)
	require.NoError(t, SetProjectRetention("/p", "30", "ted", "mcp", lifecycleT0))
	require.NoError(t, SetProjectRetention("/p", "never", "jason", "dashboard", lifecycleT0.Add(time.Hour)))
	require.NoError(t, SetProjectRetention("/p", "", "jason", "cli", lifecycleT0.Add(2*time.Hour)))

	got := GetProjectLifecycle("/p")
	assert.Empty(t, got.Retention)
	assert.Equal(t, "jason", got.RetentionSetBy)
	assert.Equal(t, "cli", got.RetentionSetVia)
	assert.Equal(t, lifecycleT0.Add(2*time.Hour), got.RetentionSetAt)

	events := ProjectLifecycleEvents("/p", 10) // newest first
	require.Len(t, events, 3)
	assert.Equal(t, "never -> default", events[0].Detail)
	assert.Equal(t, "30 -> never", events[1].Detail)
	assert.Equal(t, "default -> 30", events[2].Detail)
	assert.Equal(t, LifecycleRetentionSet, events[2].Event)
	assert.Equal(t, "ted", events[2].Actor)
	assert.Equal(t, "mcp", events[2].Via)
	assert.Equal(t, lifecycleT0, events[2].At)

	assert.Error(t, SetProjectRetention("", "30", "ted", "mcp", lifecycleT0))
}

func TestDormantMarkerSurvivesRestartAndWakeClearsIt(t *testing.T) {
	initLifecycleDB(t)
	assert.False(t, IsProjectDormant("/p"))
	assert.False(t, WakeProject("/p", lifecycleT0, ""), "waking a project that is not dormant does nothing")

	require.NoError(t, MarkProjectDormant("/p", lifecycleT0, "retention 14"))
	require.NoError(t, MarkProjectDormant("/q", lifecycleT0, "retention 14"))
	assert.True(t, IsProjectDormant("/p"))
	assert.Equal(t, []string{"/p", "/q"}, DormantProjects())
	assert.Equal(t, 2, DormantProjectCount())
	assert.Equal(t, lifecycleT0, GetProjectLifecycle("/p").DormantAt)

	// A restart reloads the marker from usage.db.
	Close()
	require.NoError(t, Init())
	assert.True(t, IsProjectDormant("/p"))

	assert.True(t, WakeProject("/p", lifecycleT0.Add(time.Hour), "tool call"))
	assert.False(t, IsProjectDormant("/p"))
	assert.True(t, GetProjectLifecycle("/p").DormantAt.IsZero())
	events := ProjectLifecycleEvents("/p", 10)
	require.Len(t, events, 2)
	assert.Equal(t, LifecycleWoke, events[0].Event)
	assert.Equal(t, LifecycleWentDormant, events[1].Event)

	// Forgetting a marker records no wake.
	ClearProjectDormant("/q")
	assert.False(t, IsProjectDormant("/q"))
	assert.Len(t, ProjectLifecycleEvents("/q", 10), 1)
}

// An existing data directory at the current schema (usage.db user_version 4, no
// lifecycle tables, with a pinned project and other settings) must open cleanly
// with the new version: the tables appear, every stored setting is untouched,
// dormancy is off and nothing is dormant.
func TestInitMigratesCurrentDataDirToProjectLifecycle(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("DB_PATH", "")
	require.NoError(t, os.MkdirAll(cacheDir(), 0o755))
	func() {
		old, err := sql.Open("sqlite3", usageDBPath())
		require.NoError(t, err)
		defer old.Close()
		initUsageSchema(old)
		require.NoError(t, runSteps(old, "usage", usageSteps[:4]))
		for k, v := range map[string]string{
			"pinned_projects":     `["/Users/jason/git/sandbox"]`,
			"idle_unload_minutes": "5",
		} {
			_, err := old.Exec(`INSERT INTO settings (key, value) VALUES (?, ?)`, k, v)
			require.NoError(t, err)
		}
		_, err = old.Exec(`INSERT INTO queries (timestamp, tool_name, project_path) VALUES ('2026-11-20T10:00:00Z', 'index_status', '/Users/jason/git/sandbox')`)
		require.NoError(t, err)
		var tables int
		require.NoError(t, old.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'project_lifecycle%'`).Scan(&tables))
		require.Equal(t, 0, tables, "the old schema has no lifecycle tables")
	}()
	require.Equal(t, 4, plainUserVersion(t, usageDBPath()))

	t.Cleanup(Close)
	require.NoError(t, Init())

	assert.Equal(t, len(usageSteps), plainUserVersion(t, usageDBPath()))
	assert.Equal(t, 0, lifecycleRowCount(t))
	assert.Equal(t, []string{"/Users/jason/git/sandbox"}, GetPinnedProjects(), "pins survive")
	assert.Equal(t, "5", GetSetting("idle_unload_minutes", ""))
	assert.Empty(t, GetSetting("dormancy_enabled", ""), "the switch is unset, so dormancy stays off")
	assert.Empty(t, DormantProjects())
	var queries int
	require.NoError(t, DB.QueryRow(`SELECT COUNT(*) FROM queries`).Scan(&queries))
	assert.Equal(t, 1, queries)
	// The new tables work on the migrated database.
	require.NoError(t, SetProjectRetention("/Users/jason/git/sandbox", "never", "jason", "dashboard", lifecycleT0))
	require.NoError(t, MarkProjectDormant("/x", lifecycleT0, ""))

	// A second start does not re-run the step or lose rows.
	Close()
	require.NoError(t, Init())
	assert.Equal(t, "never", GetProjectLifecycle("/Users/jason/git/sandbox").Retention)
	assert.True(t, IsProjectDormant("/x"))
}
