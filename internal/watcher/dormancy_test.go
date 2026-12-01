package watcher

import (
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/fsnotify/fsnotify"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
)

// makeDormantForTest removes a project's index rows the way purge.IndexOnly does
// (purge imports watcher, so the test cannot call it) and marks it dormant.
func makeDormantForTest(t *testing.T, projectPath string) {
	t.Helper()
	for _, table := range []string{"symbols", "edges", "vectors", "indexed_files", "summaries", "embed_pending"} {
		if _, err := db.IndexDB.Exec(`DELETE FROM `+table+` WHERE project_path = ?`, projectPath); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.MarkProjectDormant(projectPath, time.Now().Add(-time.Hour), "test"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.ClearProjectDormant(projectPath) })
}

// collectEmbeds records the files handed to the embed queue.
func collectEmbeds(t *testing.T) func() []string {
	t.Helper()
	prev := PostIndexHook
	var mu sync.Mutex
	var files []string
	PostIndexHook = func(f, _ string, removed bool) {
		if !removed {
			mu.Lock()
			files = append(files, f)
			mu.Unlock()
		}
	}
	t.Cleanup(func() { PostIndexHook = prev })
	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), files...)
	}
}

func waitSettled(t *testing.T, projectPath string, files int) {
	t.Helper()
	waitFiles(t, projectPath, files)
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if n, _ := Pending(projectPath); n == 0 {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("%s still has pending re-index work", projectPath)
}

func assertWoke(t *testing.T, projectPath string, before time.Time) {
	t.Helper()
	if db.IsProjectDormant(projectPath) {
		t.Fatal("starting the watcher must clear the dormant marker")
	}
	events := db.ProjectLifecycleEvents(projectPath, 1)
	if len(events) != 1 || events[0].Event != db.LifecycleWoke {
		t.Fatalf("latest lifecycle event = %+v, want woke", events)
	}
	// Waking is activity, or the next sweep would put the project back to sleep.
	if last := db.GetProjectLifecycle(projectPath).LastActivity; last.Before(before.Truncate(time.Second)) {
		t.Fatalf("last activity %s was not reset by the wake (before=%s)", last, before)
	}
}

// Waking a dormant checkout whose base clone is indexed copies the unchanged
// files, rows and vectors, from it: nothing is parsed again or sent for embedding.
func TestWakeCopiesFromIndexedSibling(t *testing.T) {
	const files = 12
	mainRepo, space := gitSpace(t, files, "repo")
	wt := filepath.Join(space, "repo")
	if _, err := indexer.IndexDirectory(mainRepo, mainRepo); err != nil {
		t.Fatal(err)
	}
	embedProject(t, mainRepo)
	makeDormantForTest(t, wt)
	embeds := collectEmbeds(t)
	t.Cleanup(func() { DeleteWatcher(wt) })
	cleanupWatchers(t)

	before := time.Now()
	EnsureWatcher(wt) // what any tool call naming the project does
	waitSettled(t, wt, files)

	assertWoke(t, wt, before)
	if n := rowCount(t, `SELECT COUNT(*) FROM vectors WHERE project_path = ? AND doc_type = 'code'`, wt); n != files {
		t.Fatalf("woken checkout has %d code vectors, want %d copied from the base clone", n, files)
	}
	if got := embeds(); len(got) != 0 {
		t.Fatalf("wake with an indexed sibling sent %d file(s) for embedding, want 0: %v", len(got), got)
	}
}

// With no indexed sibling the wake rebuilds from scratch: every file is parsed
// and queued for embedding.
func TestWakeWithoutSiblingReindexesFromScratch(t *testing.T) {
	const files = 5
	mainRepo, _ := gitSpace(t, files)
	makeDormantForTest(t, mainRepo)
	embeds := collectEmbeds(t)
	t.Cleanup(func() { DeleteWatcher(mainRepo) })
	cleanupWatchers(t)

	before := time.Now()
	EnsureWatcher(mainRepo)
	waitSettled(t, mainRepo, files)

	assertWoke(t, mainRepo, before)
	if got := embeds(); len(got) != files {
		t.Fatalf("wake without a sibling queued %d file(s) for embedding, want all %d", len(got), files)
	}
	if n := rowCount(t, `SELECT COUNT(*) FROM vectors WHERE project_path = ? AND doc_type = 'code'`, mainRepo); n != 0 {
		t.Fatalf("%d vectors appeared with no sibling to copy from", n)
	}
}

// A project that is not dormant starts its watcher without a wake event.
func TestStartWatcherOnAwakeProjectRecordsNoWake(t *testing.T) {
	p := NormalizeProjectPath(t.TempDir())
	writeGoFile(t, filepath.Join(p, "a.go"), "A")
	t.Cleanup(func() { DeleteWatcher(p) })
	cleanupWatchers(t)
	EnsureWatcher(p)
	waitSettled(t, p, 1)
	if events := db.ProjectLifecycleEvents(p, 5); len(events) != 0 {
		t.Fatalf("unexpected lifecycle events for a project that was never dormant: %+v", events)
	}
}

// A file change under a watched project is activity for retention, held in
// memory (no database write per event).
func TestFileEventCountsAsActivity(t *testing.T) {
	prevHook := PostIndexHook
	PostIndexHook = nil
	t.Cleanup(func() { PostIndexHook = prevHook })
	p := NormalizeProjectPath(t.TempDir())
	f := filepath.Join(p, "a.go")
	writeGoFile(t, f, "A")
	t.Cleanup(func() { DeleteWatcher(p) })
	cleanupWatchers(t)
	EnsureWatcher(p)
	waitSettled(t, p, 1)

	mu.Lock()
	w := activeWatchers[p]
	mu.Unlock()
	before := time.Now()
	handleFSEvent(fsnotify.Event{Name: f, Op: fsnotify.Write}, p, w)
	if got := db.GetProjectLifecycle(p).LastActivity; got.Before(before) {
		t.Fatalf("file event did not record activity: last=%s before=%s", got, before)
	}
	// Churn under a skipped directory is not activity.
	q := NormalizeProjectPath(t.TempDir())
	handleFSEvent(fsnotify.Event{Name: filepath.Join(q, ".git", "index"), Op: fsnotify.Write}, q, w)
	if got := db.GetProjectLifecycle(q).LastActivity; !got.IsZero() {
		t.Fatalf(".git churn counted as activity: %s", got)
	}
}

func TestBusyReason(t *testing.T) {
	prevHook := PostIndexHook
	PostIndexHook = nil
	t.Cleanup(func() { PostIndexHook = prevHook })
	now := time.Now()
	p := NormalizeProjectPath(t.TempDir())
	writeGoFile(t, filepath.Join(p, "a.go"), "A")
	t.Cleanup(func() {
		DeleteWatcher(p)
		db.TogglePinnedProject(p, false)
	})
	cleanupWatchers(t)

	if got := BusyReason(p, now); got != "" {
		t.Fatalf("no watcher: BusyReason=%q want none", got)
	}

	EnsureWatcher(p)
	waitSettled(t, p, 1)
	if got := BusyReason(p, time.Now()); got != "watcher active" {
		t.Fatalf("running watcher: BusyReason=%q want watcher active", got)
	}

	setLast := func(at time.Time) {
		mu.Lock()
		lastActivity[p] = at
		mu.Unlock()
	}
	// An unpinned watcher that is still running counts as in use however long it
	// has been quiet: the idle loop is what stops it.
	setLast(now.Add(-time.Hour))
	if got := BusyReason(p, now); got != "watcher active" {
		t.Fatalf("unpinned quiet watcher: BusyReason=%q want watcher active", got)
	}

	// A pinned project's watcher never idles out. Kept warm and quiet, it must not
	// block dormancy, or a pinned project could never reach the end of its retention.
	if err := db.TogglePinnedProject(p, true); err != nil {
		t.Fatal(err)
	}
	if got := BusyReason(p, now); got != "" {
		t.Fatalf("pinned watcher quiet for an hour: BusyReason=%q want none", got)
	}
	setLast(now.Add(-time.Minute))
	if got := BusyReason(p, now); got != "watcher active" {
		t.Fatalf("pinned watcher used a minute ago: BusyReason=%q want watcher active", got)
	}

	// Pending re-index work always blocks.
	setLast(now.Add(-time.Hour))
	debounceMu.Lock()
	runningScans[p]++
	debounceMu.Unlock()
	got := BusyReason(p, now)
	debounceMu.Lock()
	delete(runningScans, p)
	debounceMu.Unlock()
	if got != "re-index in progress" {
		t.Fatalf("catch-up running: BusyReason=%q want re-index in progress", got)
	}
}
