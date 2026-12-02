package retention

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/purge"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// idleProject is a checkout of its own repository, in its own space, indexed and
// last active idleDays ago, with a note and a memory saved under it. Its base
// clone is indexed too, so the copy-source rule stays out of the way.
func idleProject(t *testing.T, w *world, name string, idleDays int) string {
	t.Helper()
	base := w.baseClone(name)
	seedIndex(t, base, daysAgo(idleDays))
	p := w.checkout(base, w.space("space-"+name))
	seedIndex(t, p, daysAgo(idleDays))
	return p
}

// With dormancy off (the default) the sweep only reports: it lists what would go
// dormant, stores that report, and drops nothing.
func TestSweepIsReportOnlyUntilEnabled(t *testing.T) {
	w := newWorld(t)
	idle := idleProject(t, w, "idle", 20)
	fresh := idleProject(t, w, "fresh", 3)

	report := Sweep(testNow, SweepOptions{})

	assert.False(t, report.Enabled)
	assert.Equal(t, 4, report.Checked, "two checkouts and their two base clones")
	assert.Equal(t, 1, report.WouldGo)
	assert.Equal(t, 0, report.WentDormant)
	require.Len(t, report.Candidates, 1)
	c := report.Candidates[0]
	assert.Equal(t, idle, c.ProjectPath)
	assert.Equal(t, OutcomeWouldGoDormant, c.Outcome)
	assert.Equal(t, 20, c.IdleDays)
	assert.Equal(t, "14", c.Retention)
	assert.Equal(t, SourceDefault, c.Source)
	assert.True(t, c.ActivityEstimated)

	assert.Equal(t, 3, indexRows(t, idle), "nothing is dropped while dormancy is off")
	assert.False(t, db.IsProjectDormant(idle))
	assert.Empty(t, db.ProjectLifecycleEvents(idle, 5))
	assert.Equal(t, 3, indexRows(t, fresh))

	// The report is kept for the dashboard, across restarts.
	stored, ok := LastReport()
	require.True(t, ok)
	assert.True(t, testNow.Equal(stored.At))
	assert.Equal(t, map[string]string{idle: OutcomeWouldGoDormant}, outcomes(stored))

	// The estimate was stored, so re-indexing later cannot keep moving the clock.
	l := db.GetProjectLifecycle(idle)
	assert.True(t, daysAgo(20).Equal(l.LastActivity))
	assert.True(t, l.ActivityEstimated)
	_, err := db.IndexDB.Exec(`UPDATE indexed_files SET indexed_at = ? WHERE project_path = ?`, testNow.Format(time.RFC3339), idle)
	require.NoError(t, err)
	assert.Equal(t, map[string]string{idle: OutcomeWouldGoDormant}, outcomes(Sweep(testNow, SweepOptions{})))
}

// With dormancy on, a project past its retention goes dormant: its index is
// dropped, its notes and memory stay, and it is marked so a tool call wakes it.
func TestSweepMakesIdleProjectsDormantWhenEnabled(t *testing.T) {
	w := newWorld(t)
	enable(t)
	idle := idleProject(t, w, "idle", 20)
	fresh := idleProject(t, w, "fresh", 3)

	report := Sweep(testNow, SweepOptions{})

	assert.True(t, report.Enabled)
	assert.Equal(t, 1, report.WentDormant)
	assert.Equal(t, map[string]string{idle: OutcomeWentDormant}, outcomes(report))
	assert.Equal(t, 0, indexRows(t, idle), "symbols, indexed files and vectors are dropped")
	assert.Equal(t, 2, savedRows(t, idle), "the note and the memory survive dormancy")
	assert.True(t, db.IsProjectDormant(idle))
	assert.Equal(t, 3, indexRows(t, fresh), "a project inside its retention is untouched")
	assert.False(t, db.IsProjectDormant(fresh))

	events := db.ProjectLifecycleEvents(idle, 5)
	require.Len(t, events, 1)
	assert.Equal(t, db.LifecycleWentDormant, events[0].Event)
	assert.True(t, testNow.Equal(events[0].At))
	assert.Contains(t, events[0].Detail, "retention 14 (default)")

	st := StatusFor(idle, testNow)
	assert.True(t, st.Dormant)
	require.NotNil(t, st.DormantSince)
	assert.True(t, testNow.Equal(*st.DormantSince))
	assert.Nil(t, st.DaysUntilDormant)
	dormant := NewResolver(testNow).DormantStatuses()
	require.Len(t, dormant, 1)
	assert.Equal(t, idle, dormant[0].ProjectPath)

	// The next sweep has nothing left to do with it.
	again := Sweep(testNow.Add(24*time.Hour), SweepOptions{})
	assert.Empty(t, again.Candidates)
	assert.Equal(t, 3, again.Checked)
}

// A dry run previews and changes nothing, even on an instance with dormancy on.
func TestSweepDryRunChangesNothing(t *testing.T) {
	w := newWorld(t)
	enable(t)
	idle := idleProject(t, w, "idle", 20)

	report := Sweep(testNow, SweepOptions{DryRun: true})

	assert.True(t, report.DryRun)
	assert.Equal(t, map[string]string{idle: OutcomeWouldGoDormant}, outcomes(report))
	assert.Equal(t, 3, indexRows(t, idle))
	assert.False(t, db.IsProjectDormant(idle))
	_, stored := LastReport()
	assert.False(t, stored, "a preview does not replace the stored report")
	assert.True(t, db.GetProjectLifecycle(idle).LastActivity.IsZero(), "a preview stores no estimate")
}

// A project is never made dormant while it is busy.
func TestSweepNeverMakesABusyProjectDormant(t *testing.T) {
	w := newWorld(t)
	enable(t)
	idle := idleProject(t, w, "idle", 20)
	other := idleProject(t, w, "other", 20)
	for _, reason := range []string{"watcher active", "index job running", "embedding in progress", "re-index in progress"} {
		busyReason = func(p string, _ time.Time) string {
			if p == idle {
				return reason
			}
			return ""
		}
		report := Sweep(testNow, SweepOptions{DryRun: true})
		assert.Equal(t, OutcomeBusy, outcomes(report)[idle], reason)
		assert.Equal(t, OutcomeWouldGoDormant, outcomes(report)[other], reason)
	}
	report := Sweep(testNow, SweepOptions{})
	require.Len(t, report.Candidates, 2)
	assert.Equal(t, OutcomeBusy, outcomes(report)[idle])
	assert.Equal(t, 3, indexRows(t, idle), "the busy project keeps its index")
	assert.False(t, db.IsProjectDormant(idle))
	assert.True(t, db.IsProjectDormant(other))
	assert.Equal(t, 1, report.Skipped)
}

// The real busy checks: a running watcher and a registered probe (which is how
// the MCP server reports a running index job).
func TestDefaultBusyReasonSeesWatcherAndProbes(t *testing.T) {
	w := newWorld(t)
	p := idleProject(t, w, "idle", 20)
	assert.Empty(t, defaultBusyReason(p, time.Now()))

	watcher.EnsureWatcher(p)
	t.Cleanup(func() { watcher.DeleteWatcher(p) })
	assert.NotEmpty(t, defaultBusyReason(p, time.Now()), "a running watcher blocks dormancy")
	watcher.DeleteWatcher(p)
	// The catch-up the watcher started may still be running; it counts as busy too.
	deadline := time.Now().Add(10 * time.Second)
	for defaultBusyReason(p, time.Now()) != "" {
		require.False(t, time.Now().After(deadline), "catch-up never settled: %s", defaultBusyReason(p, time.Now()))
		time.Sleep(20 * time.Millisecond)
	}

	probeMu.Lock()
	saved := busyProbes
	probeMu.Unlock()
	t.Cleanup(func() {
		probeMu.Lock()
		busyProbes = saved
		probeMu.Unlock()
	})
	RegisterBusyProbe(func(path string) string {
		if path == p {
			return "index job running"
		}
		return ""
	})
	assert.Equal(t, "index job running", defaultBusyReason(p, time.Now()))
}

// Pinned projects get the longer retention, and a retention of never is never due.
func TestSweepHonoursPinnedAndNeverRetention(t *testing.T) {
	w := newWorld(t)
	enable(t)
	pinned := idleProject(t, w, "pinned", 20)
	require.NoError(t, db.TogglePinnedProject(pinned, true))
	pinnedOld := idleProject(t, w, "pinnedold", 100)
	require.NoError(t, db.TogglePinnedProject(pinnedOld, true))
	never := idleProject(t, w, "never", 400)
	require.NoError(t, Set(never, Never, "jason", "dashboard", daysAgo(400)))
	short := idleProject(t, w, "short", 3)
	require.NoError(t, Set(short, Days(2), "ted", "mcp", daysAgo(3)))

	report := Sweep(testNow, SweepOptions{})

	assert.Equal(t, map[string]string{pinnedOld: OutcomeWentDormant, short: OutcomeWentDormant}, outcomes(report))
	assert.True(t, db.IsPinnedProject(pinnedOld), "going dormant does not unpin")
	assert.False(t, db.IsProjectDormant(pinned))
	assert.False(t, db.IsProjectDormant(never))
	for _, base := range []string{"pinned", "pinnedold", "never", "short"} {
		assert.False(t, db.IsProjectDormant(filepath.Join(w.root, "git", base)), "base clones default to never")
	}
}

// A space's retention and activity apply to all of its checkouts in the sweep.
func TestSweepTreatsASpaceAsOne(t *testing.T) {
	w := newWorld(t)
	enable(t)
	api, web := w.baseClone("api"), w.baseClone("web")
	seedIndex(t, api, daysAgo(40))
	seedIndex(t, web, daysAgo(40))
	active := w.space("active")
	apiA, webA := w.checkout(api, active), w.checkout(web, active)
	seedIndex(t, apiA, daysAgo(40))
	seedIndex(t, webA, daysAgo(1)) // one checkout is in use: the whole space stays
	kept := w.space("kept")
	apiK := w.checkout(api, kept)
	seedIndex(t, apiK, daysAgo(40))
	require.NoError(t, Set(kept, Never, "monica", "mcp", daysAgo(40)))
	idle := w.space("idle")
	apiI := w.checkout(api, idle)
	seedIndex(t, apiI, daysAgo(40))

	report := Sweep(testNow, SweepOptions{})

	assert.Equal(t, map[string]string{apiI: OutcomeWentDormant}, outcomes(report))
	assert.Equal(t, 3, indexRows(t, apiA), "activity in a sibling checkout keeps the whole space awake")
	assert.Equal(t, 3, indexRows(t, apiK), "the space's retention covers its checkout")
}

// When a repository has no indexed base clone, its most recently active checkout
// stays indexed so the others have something to copy from when they wake.
func TestSweepKeepsACopySourceWhenNoBaseCloneIsIndexed(t *testing.T) {
	w := newWorld(t)
	enable(t)
	api := w.baseClone("api") // exists on disk but was never indexed
	older := w.checkout(api, w.space("older"))
	newer := w.checkout(api, w.space("newer"))
	seedIndex(t, older, daysAgo(30))
	seedIndex(t, newer, daysAgo(20))
	// A project with no other checkout has nothing to copy to: the rule does not apply.
	solo := filepath.Join(w.root, "notes")
	writeGo(t, filepath.Join(solo, "a.go"), "A")
	seedIndex(t, solo, daysAgo(30))

	report := Sweep(testNow, SweepOptions{})

	assert.Equal(t, map[string]string{
		older: OutcomeWentDormant, newer: OutcomeCopySource, solo: OutcomeWentDormant,
	}, outcomes(report))
	assert.Equal(t, 3, indexRows(t, newer))
	assert.False(t, db.IsProjectDormant(newer))

	// The dormant sibling still counts as a known checkout, so the survivor keeps
	// being held on later sweeps.
	report = Sweep(testNow.Add(24*time.Hour), SweepOptions{})
	assert.Equal(t, map[string]string{newer: OutcomeCopySource}, outcomes(report))

	// Once the base clone is indexed it is the copy source, and the checkout goes.
	seedIndex(t, api, daysAgo(400))
	report = Sweep(testNow.Add(48*time.Hour), SweepOptions{})
	assert.Equal(t, map[string]string{newer: OutcomeWentDormant}, outcomes(report))
	assert.False(t, db.IsProjectDormant(api), "the base clone is never dormant by default")
}

// Space folders and folders missing from disk are not the dormancy sweep's
// business, and a dormant project whose folder is gone is forgotten.
func TestSweepSkipsSpaceRootsAndMissingFolders(t *testing.T) {
	w := newWorld(t)
	enable(t)
	gone := idleProject(t, w, "gone", 30)
	spaceRoot := filepath.Dir(idleProject(t, w, "rooted", 1))
	seedIndex(t, spaceRoot, daysAgo(30)) // a space root indexed by an old version
	sleeper := idleProject(t, w, "sleeper", 30)
	require.NoError(t, Set(gone, Days(1000), "t", "cli", testNow)) // keep it out of this sweep

	report := Sweep(testNow, SweepOptions{})
	assert.Equal(t, map[string]string{sleeper: OutcomeWentDormant}, outcomes(report))
	assert.Equal(t, 3, indexRows(t, spaceRoot), "a space root is left to prune-projects --space-roots")

	require.NoError(t, os.RemoveAll(filepath.Dir(sleeper)))
	require.NoError(t, os.RemoveAll(gone))
	report = Sweep(testNow.Add(24*time.Hour), SweepOptions{})
	assert.Empty(t, report.Candidates)
	assert.Equal(t, []string{sleeper}, report.ForgotMarker)
	assert.False(t, db.IsProjectDormant(sleeper))
	assert.Equal(t, 3, indexRows(t, gone), "a missing folder belongs to the deleted-project sweep")
	assert.Equal(t, 2, savedRows(t, sleeper), "its notes and memory are still there")
}

// The whole round trip with a real index: idle checkout goes dormant, a tool
// call's EnsureWatcher wakes it, the index comes back, the saved note never left.
func TestDormantProjectWakesOnUse(t *testing.T) {
	w := newWorld(t)
	enable(t)
	busyReason = defaultBusyReason
	base := w.baseClone("api")
	wt := w.checkout(base, w.space("task"))
	for _, p := range []string{base, wt} {
		_, err := indexer.IndexDirectory(p, p)
		require.NoError(t, err)
	}
	_, err := db.ContextDB.Exec(`INSERT INTO context_notes (ref, session_id, project_path, label, content, content_hash) VALUES ('ctx_keep', 'sess', ?, 'plan', 'c', 'h')`, wt)
	require.NoError(t, err)
	symbols := func(p string) int {
		var n int
		require.NoError(t, db.IndexDB.QueryRow(`SELECT COUNT(*) FROM symbols WHERE project_path = ?`, p).Scan(&n))
		return n
	}
	require.Positive(t, symbols(wt))

	// Three weeks later nothing has touched it.
	later := time.Now().Add(21 * 24 * time.Hour)
	report := Sweep(later, SweepOptions{})
	require.Equal(t, map[string]string{wt: OutcomeWentDormant}, outcomes(report))
	require.Zero(t, symbols(wt))
	require.True(t, db.IsProjectDormant(wt))
	require.Positive(t, symbols(base), "the base clone stays indexed as the copy source")

	watcher.EnsureWatcher(wt)
	t.Cleanup(func() { watcher.DeleteWatcher(wt) })
	deadline := time.Now().Add(10 * time.Second)
	for symbols(wt) == 0 {
		require.False(t, time.Now().After(deadline), "the woken project was not re-indexed")
		time.Sleep(20 * time.Millisecond)
	}
	assert.False(t, db.IsProjectDormant(wt))
	assert.Equal(t, 1, savedRows(t, wt), "the note saved before dormancy is still there")
	events := db.ProjectLifecycleEvents(wt, 5)
	require.Len(t, events, 2)
	assert.Equal(t, db.LifecycleWoke, events[0].Event)
	assert.Equal(t, db.LifecycleWentDormant, events[1].Event)
	// Waking reset the clock: the same sweep time no longer finds it due.
	assert.False(t, StatusFor(wt, time.Now()).Due(time.Now()))
}

// Every project the sweep makes dormant is listed as a removal with the reason
// "went dormant", queued together as one batch ("project N of M"). A project that
// is busy when its turn comes leaves the queue, and a report-only or dry-run
// sweep lists nothing.
func TestSweepListsEachProjectThatWentDormantAsARemoval(t *testing.T) {
	w := newWorld(t)
	purge.ResetRemovalsForTest()
	t.Cleanup(purge.ResetRemovalsForTest)
	one := idleProject(t, w, "one", 20)
	two := idleProject(t, w, "two", 20)
	busy := idleProject(t, w, "busy", 20)
	busyReason = func(p string, _ time.Time) string {
		if p == busy {
			return "watcher active"
		}
		return ""
	}

	Sweep(testNow, SweepOptions{})
	assert.Empty(t, purge.Removals().Recent, "dormancy is off: the sweep only reports")
	enable(t)
	Sweep(testNow, SweepOptions{DryRun: true})
	assert.Empty(t, purge.Removals().Recent, "a dry run removes nothing")

	report := Sweep(testNow, SweepOptions{})
	require.Equal(t, 2, report.WentDormant)

	snap := purge.Removals()
	assert.Empty(t, snap.Active, "the busy project does not stay queued")
	require.Len(t, snap.Recent, 2)
	paths := []string{}
	for _, r := range snap.Recent {
		paths = append(paths, r.ProjectPath)
		assert.Equal(t, purge.ReasonDormant, r.Reason)
		assert.Equal(t, purge.ScopeIndex, r.Scope, "going dormant drops only the index")
		assert.Equal(t, purge.StateDone, r.State)
		assert.Equal(t, 3, r.BatchSize, "three projects were due when the sweep started")
		assert.EqualValues(t, 3, r.RowsRemoved, "a symbol, an indexed file and a vector")
	}
	assert.ElementsMatch(t, []string{one, two}, paths)
	assert.Equal(t, 3, indexRows(t, busy))
}

// A scoped sweep looks only at standalone projects or only at checkouts inside
// spaces; the other kind is neither counted nor touched.
func TestSweepScopeLimitsToProjectsOrSpaces(t *testing.T) {
	w := newWorld(t)
	enable(t)
	inSpace := idleProject(t, w, "idle", 20)
	solo := watcher.NormalizeProjectPath(filepath.Join(w.root, "work", "solo"))
	require.NoError(t, os.MkdirAll(solo, 0o755))
	seedIndex(t, solo, daysAgo(20))

	preview := Sweep(testNow, SweepOptions{DryRun: true})
	assert.Equal(t, ScopeAll, preview.Scope)
	assert.Equal(t, map[string]string{inSpace: OutcomeWouldGoDormant, solo: OutcomeWouldGoDormant}, outcomes(preview))

	spaces := Sweep(testNow, SweepOptions{Scope: ScopeSpaces})
	assert.Equal(t, ScopeSpaces, spaces.Scope)
	assert.Equal(t, 1, spaces.Checked, "only the checkout inside a space")
	assert.Equal(t, map[string]string{inSpace: OutcomeWentDormant}, outcomes(spaces))
	assert.True(t, db.IsProjectDormant(inSpace))
	assert.False(t, db.IsProjectDormant(solo))
	assert.Equal(t, 3, indexRows(t, solo), "a standalone project is untouched by a spaces sweep")
	stored, ok := LastReport()
	require.True(t, ok)
	assert.Equal(t, ScopeSpaces, stored.Scope)

	projects := Sweep(testNow, SweepOptions{Scope: ScopeProjects})
	assert.Equal(t, 2, projects.Checked, "the standalone project and the base clone")
	assert.Equal(t, map[string]string{solo: OutcomeWentDormant}, outcomes(projects))
	assert.True(t, db.IsProjectDormant(solo))

	for in, want := range map[string]string{"": ScopeAll, " Spaces ": ScopeSpaces, "projects": ScopeProjects, "all": ScopeAll} {
		got, ok := ParseScope(in)
		assert.True(t, ok, in)
		assert.Equal(t, want, got, in)
	}
	_, ok = ParseScope("everything")
	assert.False(t, ok)
}

// A background sweep returns at once, shows as running until it finishes, hands
// its report to the callback, and refuses a second start meanwhile.
func TestStartBackgroundRunsOneSweepAtATime(t *testing.T) {
	w := newWorld(t)
	enable(t)
	idle := idleProject(t, w, "idle", 20)
	entered, release := make(chan struct{}), make(chan struct{})
	busyReason = func(string, time.Time) string {
		close(entered)
		<-release
		return ""
	}
	_, running := Current()
	require.False(t, running)

	done := make(chan Report, 1)
	require.True(t, StartBackground(testNow, SweepOptions{Scope: ScopeSpaces}, func(r Report) { done <- r }))
	<-entered
	cur, running := Current()
	require.True(t, running)
	assert.Equal(t, ScopeSpaces, cur.Scope)
	assert.False(t, cur.DryRun)
	assert.False(t, StartBackground(testNow, SweepOptions{}, nil), "a second sweep is refused while one runs")

	close(release)
	report := <-done
	assert.Equal(t, map[string]string{idle: OutcomeWentDormant}, outcomes(report))
	require.Eventually(t, func() bool { _, r := Current(); return !r && !background.Load() }, 5*time.Second, 5*time.Millisecond)
	assert.True(t, StartBackground(testNow, SweepOptions{DryRun: true}, func(r Report) { done <- r }), "free again once it finished")
	<-done
	require.Eventually(t, func() bool { return !background.Load() }, 5*time.Second, 5*time.Millisecond)
}
