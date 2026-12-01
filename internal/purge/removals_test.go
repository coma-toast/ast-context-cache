package purge

import (
	"errors"
	"fmt"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
)

// prevCompactionWorthIt is the real check, kept so a test can put it back.
var prevCompactionWorthIt = compactionWorthIt

// removalWorld is a fresh database and an empty removal list. Chunks are three
// rows, so a small seeded project still takes several of them.
func removalWorld(t *testing.T) string {
	t.Helper()
	home := dbtest.Init(t)
	ResetRemovalsForTest()
	prevChunk, prevCompact, prevWorth := deleteChunkRows, compactAndWait, compactionWorthIt
	deleteChunkRows = 3
	compactAndWait = func() db.CompactResult { return db.CompactResult{} }
	compactionWorthIt = func() bool { return false }
	t.Cleanup(func() {
		afterSymbolDelete = nil
		WaitForRemovals()
		deleteChunkRows, compactAndWait, compactionWorthIt = prevChunk, prevCompact, prevWorth
		ResetRemovalsForTest()
	})
	return home
}

// shortMaintenanceWait makes a removal give up on a quiesced index after 20ms.
func shortMaintenanceWait(t *testing.T) {
	t.Helper()
	prevPoll, prevWait := maintenancePoll, maintenanceWait
	maintenancePoll, maintenanceWait = time.Millisecond, 20*time.Millisecond
	t.Cleanup(func() { maintenancePoll, maintenanceWait = prevPoll, prevWait })
}

// seedLargeProject gives projectPath n symbols and n vectors on top of seedProject's rows.
func seedLargeProject(t *testing.T, projectPath string, n int) {
	t.Helper()
	seedProject(t, projectPath)
	for i := 0; i < n; i++ {
		file := filepath.Join(projectPath, fmt.Sprintf("f%d.go", i))
		_, err := db.IndexDB.Exec(`INSERT INTO symbols (name, kind, file, start_line, end_line, project_path) VALUES (?, 'function', ?, 1, 1, ?)`,
			fmt.Sprintf("Fn%d", i), file, projectPath)
		require.NoError(t, err)
		_, err = db.IndexDB.Exec(`INSERT INTO vectors (content_hash, vector, doc_type, source_file, name, kind, project_path) VALUES (?, ?, 'code', ?, 'X', 'function', ?)`,
			fmt.Sprintf("h%d-%s", i, projectPath), make([]byte, 4096), file, projectPath)
		require.NoError(t, err)
	}
}

// eventually polls cond, because a removal on another goroutine reaches the
// state under test a moment after it is started.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func TestRemovalReportsProgressWhileItRunsAndIsListedAfterwards(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "big")
	seedLargeProject(t, p, 10)
	// seedProject adds 1 symbol, 1 edge, 1 indexed file, 1 summary and 1 vector.
	const wantRows = 25

	var during Removal
	afterSymbolDelete = func() error {
		snap := Removals()
		require.Len(t, snap.Active, 1)
		during = snap.Active[0]
		return nil
	}
	require.NoError(t, IndexOnly(p, Because(ReasonDormant)))

	assert.Equal(t, StateRunning, during.State)
	assert.Equal(t, PhaseSymbols, during.Phase)
	assert.Equal(t, ReasonDormant, during.Reason)
	assert.Equal(t, ScopeIndex, during.Scope)
	assert.EqualValues(t, wantRows, during.RowsTotal, "the total is counted before anything is removed")
	assert.EqualValues(t, wantRows, during.RowsRemoved, "symbols are the last rows to go")
	assert.NotNil(t, during.StartedAt)

	snap := Removals()
	assert.Empty(t, snap.Active)
	require.Len(t, snap.Recent, 1)
	done := snap.Recent[0]
	assert.Equal(t, StateDone, done.State)
	assert.Equal(t, p, done.ProjectPath)
	assert.EqualValues(t, wantRows, done.RowsRemoved)
	assert.Empty(t, done.Error)
	require.NotNil(t, done.FinishedAt)
	require.NotNil(t, done.BytesFreed, "freed space is measured inside the delete transaction")
	assert.Positive(t, *done.BytesFreed, "ten 4 KiB vectors free at least a page")
	assert.Equal(t, BytesReusable, done.BytesKind, "nothing compacted, so the space is only reusable")
	assertIndexDropped(t, p)
}

func TestFailedRemovalIsListedWithItsErrorAndRemovesNothing(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "stuck")
	seedLargeProject(t, p, 4)

	injected := errors.New("database is locked")
	afterSymbolDelete = func() error { return injected }
	err := IndexOnly(p, Because(ReasonFolderMissing))
	require.ErrorIs(t, err, injected)

	snap := Removals()
	assert.Empty(t, snap.Active, "a failed removal does not stay listed as running")
	require.Len(t, snap.Recent, 1)
	failed := snap.Recent[0]
	assert.Equal(t, StateError, failed.State)
	assert.Contains(t, failed.Error, "database is locked")
	assert.Nil(t, failed.BytesFreed, "nothing was freed: the transaction rolled back")
	assert.Equal(t, 5, symbolCount(t, p), "the rolled-back index is intact")

	// The next removal is not held up by the failed one.
	afterSymbolDelete = nil
	require.NoError(t, IndexOnly(p, Because(ReasonFolderMissing)))
	assert.Equal(t, StateDone, Removals().Recent[0].State)
}

func TestTwoQueuedRemovalsRunOneAtATimeInOrder(t *testing.T) {
	home := removalWorld(t)
	first, second := filepath.Join(home, "git", "first"), filepath.Join(home, "git", "second")
	seedLargeProject(t, first, 4)
	seedLargeProject(t, second, 4)

	jobs := Enqueue(ReasonDormant, ScopeIndex, first, second)
	queued := Removals().Active
	require.Len(t, queued, 2)
	assert.Equal(t, []int{1, 2}, []int{queued[0].QueuePosition, queued[1].QueuePosition})
	assert.Equal(t, []int{1, 2}, []int{queued[0].BatchIndex, queued[1].BatchIndex})
	assert.Equal(t, 2, queued[1].BatchSize)

	// Hold the first removal inside its delete, then start the second: it must wait.
	inDelete, release := make(chan struct{}), make(chan struct{})
	afterSymbolDelete = func() error {
		afterSymbolDelete = nil
		close(inDelete)
		<-release
		return nil
	}
	errs := make(chan error, 2)
	go func() { errs <- IndexOnly(first, ForJob(jobs[0])) }()
	<-inDelete
	go func() { errs <- IndexOnly(second, ForJob(jobs[1])) }()

	active := Removals().Active
	require.Len(t, active, 2)
	assert.Equal(t, StateRunning, active[0].State)
	assert.Zero(t, active[0].QueuePosition)
	assert.Equal(t, StateQueued, active[1].State)
	assert.Equal(t, 1, active[1].QueuePosition, "next in line")
	assert.Equal(t, 5, symbolCount(t, second), "the queued project is untouched while the first runs")

	close(release)
	require.NoError(t, <-errs)
	require.NoError(t, <-errs)

	snap := Removals()
	assert.Empty(t, snap.Active)
	require.Len(t, snap.Recent, 2)
	assert.Equal(t, second, snap.Recent[0].ProjectPath, "newest first")
	assert.Equal(t, first, snap.Recent[1].ProjectPath)
	assert.Equal(t, 0, symbolCount(t, first)+symbolCount(t, second))
}

func TestDroppedJobLeavesTheQueueAndLetsTheNextOneRun(t *testing.T) {
	home := removalWorld(t)
	busy, idle := filepath.Join(home, "git", "busy"), filepath.Join(home, "git", "idle")
	seedProject(t, busy)
	seedProject(t, idle)

	jobs := Enqueue(ReasonDormant, ScopeIndex, busy, idle)
	jobs[0].Drop()
	require.NoError(t, IndexOnly(idle, ForJob(jobs[1])))

	snap := Removals()
	assert.Empty(t, snap.Active)
	require.Len(t, snap.Recent, 1, "a dropped job is not a removal")
	assert.Equal(t, idle, snap.Recent[0].ProjectPath)
	assert.Equal(t, 1, symbolCount(t, busy), "dropping a job removes nothing")
}

// The compaction after a delete is the removal's last phase. VACUUM locks the
// databases, so a removal that arrives while it runs waits for it to end.
func TestCompactionIsTheLastPhaseAndTheNextRemovalWaitsForIt(t *testing.T) {
	home := removalWorld(t)
	p, next := filepath.Join(home, "git", "deleted"), filepath.Join(home, "git", "next")
	seedLargeProject(t, p, 4)
	seedProject(t, next)

	compacting, release := make(chan struct{}), make(chan struct{})
	compactAndWait = func() db.CompactResult {
		close(compacting)
		<-release
		return db.CompactResult{At: time.Now(), BeforeBytes: 1000, AfterBytes: 400}
	}
	require.NoError(t, ProjectData(p, Because(ReasonDeleted), ThenCompact()), "the delete returns before the compaction ends")
	<-compacting

	active := Removals().Active
	require.Len(t, active, 1)
	assert.Equal(t, StateRunning, active[0].State)
	assert.Equal(t, PhaseCompacting, active[0].Phase)
	assert.Equal(t, ScopeEverything, active[0].Scope)
	stillActive, ok := ActiveRemoval(p)
	assert.True(t, ok)
	assert.Equal(t, active[0].ID, stillActive.ID)

	nextDone := make(chan error, 1)
	go func() { nextDone <- IndexOnly(next, Because(ReasonReset)) }()
	eventually(t, "the next removal to be listed", func() bool { return len(Removals().Active) == 2 })
	waiting := Removals().Active[1]
	assert.Equal(t, StateQueued, waiting.State, "no delete starts while the databases are being compacted")
	assert.Equal(t, 1, symbolCount(t, next))

	close(release)
	require.NoError(t, <-nextDone)
	WaitForRemovals()
	snap := Removals()
	assert.Empty(t, snap.Active)
	require.Len(t, snap.Recent, 2)
	assert.Equal(t, next, snap.Recent[0].ProjectPath)
	assert.Equal(t, BytesReusable, snap.Recent[0].BytesKind)
	deleted := snap.Recent[1]
	assert.Equal(t, p, deleted.ProjectPath)
	assert.Equal(t, StateDone, deleted.State)
	assert.Equal(t, BytesDisk, deleted.BytesKind, "the files shrank, so the freed space is back on disk")
	require.NotNil(t, deleted.Compaction, "the removal carries its compaction's outcome")
	assert.EqualValues(t, 1000, deleted.Compaction.BeforeBytes)
	assert.EqualValues(t, 400, deleted.Compaction.AfterBytes)
	assert.Nil(t, snap.Recent[0].Compaction, "a removal that did not compact has none")
}

// One compaction covers a run of deletes: it waits for the removals queued
// behind it. And space only counts as back on disk when the files shrank.
func TestCompactionWaitsForQueuedRemovalsAndOnlyClaimsDiskWhenFilesShrank(t *testing.T) {
	home := removalWorld(t)
	first, second := filepath.Join(home, "git", "first"), filepath.Join(home, "git", "second")
	seedLargeProject(t, first, 4)
	seedLargeProject(t, second, 4)

	var compactions atomic.Int32
	retryAt := time.Now().Add(time.Minute)
	compactAndWait = func() db.CompactResult {
		compactions.Add(1)
		assert.Equal(t, 0, symbolCount(t, first)+symbolCount(t, second), "both deletes finished before any compaction")
		// VACUUM lost to a busy database: nothing shrank.
		return db.CompactResult{At: time.Now(), BeforeBytes: 1000, AfterBytes: 1000, Error: "index: database is locked", RetryAt: &retryAt}
	}
	jobs := Enqueue(ReasonDeleted, ScopeEverything, first, second)
	require.NoError(t, ProjectData(first, ForJob(jobs[0]), ThenCompact()))

	active := Removals().Active
	require.Len(t, active, 2)
	assert.Equal(t, PhaseCompactWait, active[0].Phase, "the first waits for the one queued behind it")
	assert.Equal(t, StateQueued, active[1].State)
	assert.Zero(t, compactions.Load())

	require.NoError(t, ProjectData(second, ForJob(jobs[1]), ThenCompact()))
	WaitForRemovals()
	assert.Positive(t, compactions.Load())
	for _, r := range Removals().Recent {
		assert.Equal(t, StateDone, r.State)
		require.NotNil(t, r.BytesFreed)
		assert.Equal(t, BytesReusable, r.BytesKind, "the files did not shrink, so the space is not claimed as back on disk")
		require.NotNil(t, r.Compaction)
		assert.Equal(t, "index: database is locked", r.Compaction.Error, "the failed compaction's error is on the removal")
		assert.NotNil(t, r.Compaction.RetryAt, "and when it will be tried again")
	}
}

// A compaction that fails once and then succeeds: the removal that asked for it
// shows the failure and the retry time, and the snapshot's last compaction turns
// good once the retry has run. Real VACUUM, with the first attempt forced to fail.
func TestRemovalShowsACompactionThatFailsOnceThenSucceeds(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "deleted")
	seedLargeProject(t, p, 40)
	restore := db.FailNextVacuumForTest(1, 20*time.Millisecond)
	t.Cleanup(restore)
	compactAndWait = db.CompactAndWait

	require.NoError(t, ProjectData(p, Because(ReasonDeleted), ThenCompact()))
	WaitForRemovals()

	deleted := Removals().Recent[0]
	require.NotNil(t, deleted.Compaction)
	assert.Contains(t, deleted.Compaction.Error, "database is locked")
	require.NotNil(t, deleted.Compaction.RetryAt)
	assert.Equal(t, BytesReusable, deleted.BytesKind)

	eventually(t, "the retry to succeed", func() bool {
		last := Removals().LastCompaction
		return last != nil && last.Error == "" && last.At.After(deleted.Compaction.At)
	})
	snap := Removals()
	require.NotNil(t, snap.ReclaimableBytes)
	assert.Zero(t, *snap.ReclaimableBytes, "after the retry nothing is left to reclaim")
	assert.Nil(t, snap.LastCompaction.RetryAt)
}

// The automatic sweeps compact only when there is enough free space to be worth
// a VACUUM, and then once, after their last project.
func TestSweepCompactsOnceAfterItsLastProjectWhenWorthIt(t *testing.T) {
	home := removalWorld(t)
	a, b := filepath.Join(home, "spaces", "gone", "a"), filepath.Join(home, "spaces", "gone", "b")
	var compactions atomic.Int32
	compactAndWait = func() db.CompactResult {
		compactions.Add(1)
		return db.CompactResult{At: time.Now(), BeforeBytes: 900, AfterBytes: 300}
	}

	seedProject(t, a)
	seedProject(t, b)
	purgePaths([]string{a, b}, ReasonFolderMissing)
	WaitForRemovals()
	assert.Zero(t, compactions.Load(), "too little free space: no VACUUM for a small sweep")

	seedProject(t, a)
	seedProject(t, b)
	compactionWorthIt = func() bool { return true }
	purgePaths([]string{a, b}, ReasonFolderMissing)
	WaitForRemovals()
	assert.EqualValues(t, 1, compactions.Load(), "one compaction for the whole sweep")
	recent := Removals().Recent
	assert.Equal(t, b, recent[0].ProjectPath)
	require.NotNil(t, recent[0].Compaction, "the last project carries the outcome")
	assert.Nil(t, recent[1].Compaction)
}

func TestCompactionWorthItNeedsEnoughFreeSpace(t *testing.T) {
	removalWorld(t)
	compactionWorthIt = prevCompactionWorthIt
	prevBytes, prevMin, prevBackoff := compactWorthBytes, compactWorthMinBytes, compactFailureBackoff
	t.Cleanup(func() {
		compactWorthBytes, compactWorthMinBytes, compactFailureBackoff = prevBytes, prevMin, prevBackoff
	})

	assert.False(t, compactionWorthIt(), "a fresh index has nothing to reclaim")
	compactWorthBytes = 0
	assert.True(t, compactionWorthIt(), "at or above the byte threshold")
}

// A large delete leaves a WAL that the instance then checkpoints, quiescing the
// index. The next removal waits for the index to come back instead of failing.
func TestRemovalWaitsOutIndexMaintenanceInsteadOfFailing(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "waits")
	seedProject(t, p)
	prevPoll := maintenancePoll
	maintenancePoll = time.Millisecond
	t.Cleanup(func() {
		maintenancePoll = prevPoll
		db.SetIndexReadGateForTest(false)
	})

	db.SetIndexReadGateForTest(true)
	done := make(chan error, 1)
	go func() { done <- IndexOnly(p, Because(ReasonDormant)) }()
	eventually(t, "the removal to wait for maintenance", func() bool {
		active := Removals().Active
		return len(active) == 1 && active[0].Phase == PhaseMaintenance
	})
	assert.Equal(t, StateRunning, Removals().Active[0].State)

	db.SetIndexReadGateForTest(false)
	require.NoError(t, <-done)
	require.Len(t, Removals().Recent, 1)
	assert.Equal(t, StateDone, Removals().Recent[0].State)
	assert.EqualValues(t, 5, Removals().Recent[0].RowsRemoved)
}

// The wait is bounded: maintenance that never ends is reported, not waited on forever.
func TestRemovalGivesUpWhenMaintenanceNeverEnds(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "stuck")
	seedProject(t, p)
	shortMaintenanceWait(t)
	t.Cleanup(func() { db.SetIndexReadGateForTest(false) })

	db.SetIndexReadGateForTest(true)
	err := IndexOnly(p, Because(ReasonDormant))
	require.Error(t, err)
	assert.True(t, db.IsIndexQuiesced(err))
	db.SetIndexReadGateForTest(false)

	failed := Removals().Recent[0]
	assert.Equal(t, StateError, failed.State)
	assert.Contains(t, failed.Error, "quiesced for maintenance")
	assert.Equal(t, 1, symbolCount(t, p), "nothing was removed")
}

func TestRecentRemovalsSurviveARestart(t *testing.T) {
	home := removalWorld(t)
	p := filepath.Join(home, "git", "gone")
	seedProject(t, p)
	require.NoError(t, IndexOnly(p, Because(ReasonPrune)))

	// A restart loses the in-memory list; the history comes back from settings.
	ResetRemovalsForTest()
	snap := Removals()
	require.Len(t, snap.Recent, 1)
	assert.Equal(t, p, snap.Recent[0].ProjectPath)
	assert.Equal(t, ReasonPrune, snap.Recent[0].Reason)
	assert.Equal(t, StateDone, snap.Recent[0].State)
}

func TestRecentRemovalsAreCapped(t *testing.T) {
	home := removalWorld(t)
	for i := 0; i < maxRecentRemovals+3; i++ {
		require.NoError(t, IndexOnly(filepath.Join(home, "git", fmt.Sprintf("p%d", i))))
	}
	snap := Removals()
	require.Len(t, snap.Recent, maxRecentRemovals)
	assert.Equal(t, filepath.Join(home, "git", fmt.Sprintf("p%d", maxRecentRemovals+2)), snap.Recent[0].ProjectPath)
	assert.Equal(t, ReasonOther, snap.Recent[0].Reason)
}

func TestMissingFolderSweepQueuesItsProjectsAsOneBatch(t *testing.T) {
	home := removalWorld(t)
	a, b := filepath.Join(home, "spaces", "gone", "a"), filepath.Join(home, "spaces", "gone", "b")
	seedProject(t, a)
	seedProject(t, b)

	assert.ElementsMatch(t, []string{a, b}, purgePaths([]string{a, b}, ReasonFolderMissing))

	recent := Removals().Recent
	require.Len(t, recent, 2)
	assert.Equal(t, b, recent[0].ProjectPath)
	assert.Equal(t, []int{2, 2}, []int{recent[0].BatchIndex, recent[0].BatchSize}, "project 2 of 2")
	assert.Equal(t, []int{1, 2}, []int{recent[1].BatchIndex, recent[1].BatchSize})
	assert.Equal(t, ReasonFolderMissing, recent[0].Reason)
	assert.Equal(t, ScopeIndex, recent[0].Scope, "a sweep never takes more than the index")
}
