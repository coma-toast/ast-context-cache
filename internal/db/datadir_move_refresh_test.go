package db

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// openMoveTestPools points the data directory at a fresh temp HOME and opens the three
// pools there, each with one small table, so a move has real databases to copy.
func openMoveTestPools(t *testing.T) {
	t.Helper()
	prevHome, prevDBPath := os.Getenv("HOME"), os.Getenv("DB_PATH")
	prevIndex, prevContext, prevUsage := IndexDB, ContextDB, DB
	t.Cleanup(func() {
		for _, c := range []*sql.DB{IndexDB, ContextDB, DB} {
			if c != nil {
				c.Close()
			}
		}
		os.Setenv("HOME", prevHome)
		if prevDBPath == "" {
			os.Unsetenv("DB_PATH")
		} else {
			os.Setenv("DB_PATH", prevDBPath)
		}
		IndexDB, ContextDB, DB = prevIndex, prevContext, prevUsage
		dataDirMoveMu.Lock()
		dataDirMove = DataDirMoveSnapshot{}
		dataDirMoveMu.Unlock()
	})
	os.Setenv("HOME", t.TempDir())
	os.Unsetenv("DB_PATH")

	var err error
	if IndexDB, err = openPool(indexDBPath()); err != nil {
		t.Fatal(err)
	}
	if ContextDB, err = openPool(contextDBPath()); err != nil {
		t.Fatal(err)
	}
	if DB, err = openPool(usageDBPath()); err != nil {
		t.Fatal(err)
	}
	for _, pool := range []*sql.DB{IndexDB, ContextDB, DB} {
		mustExec(t, pool, `CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)`)
		mustExec(t, pool, `INSERT INTO notes (id, body) VALUES (1, 'one'), (2, 'two'), (3, 'three')`)
	}
	dataDirMoveMu.Lock()
	dataDirMove = DataDirMoveSnapshot{}
	dataDirMoveMu.Unlock()
}

func mustExec(t *testing.T, pool *sql.DB, query string, args ...any) {
	t.Helper()
	if _, err := pool.Exec(query, args...); err != nil {
		t.Fatalf("%s: %v", query, err)
	}
}

// runMoveForTest starts a move and waits for it to stop.
func runMoveForTest(t *testing.T, target string, opts DataDirMoveOptions) DataDirMoveSnapshot {
	t.Helper()
	started, errMsg := StartDataDirMove(target, opts)
	if !started {
		t.Fatalf("move did not start: %s", errMsg)
	}
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if snap := GetDataDirMoveSnapshot(); !snap.Active {
			return snap
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("move did not finish in time")
	return DataDirMoveSnapshot{}
}

// noteBodies reads the notes table of the database file at path on its own connection.
func noteBodies(t *testing.T, path string) string {
	t.Helper()
	conn, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	rows, err := conn.Query(`SELECT body FROM notes ORDER BY id`)
	if err != nil {
		t.Fatalf("reading %s: %v", path, err)
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var b string
		if err := rows.Scan(&b); err != nil {
			t.Fatal(err)
		}
		out = append(out, b)
	}
	return strings.Join(out, ",")
}

// writeTargetDB creates a database at path with the given note bodies (ids from 1).
func writeTargetDB(t *testing.T, path string, bodies ...string) {
	t.Helper()
	conn, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	mustExec(t, conn, `CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)`)
	for i, b := range bodies {
		mustExec(t, conn, `INSERT INTO notes (id, body) VALUES (?, ?)`, i+1, b)
	}
}

func backupsOf(t *testing.T, target, filename string) []string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(target, filename+moveBackupInfix+"*"))
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, m := range matches {
		if !strings.HasSuffix(m, "-wal") && !strings.HasSuffix(m, "-shm") {
			out = append(out, m)
		}
	}
	return out
}

func assertNoTmp(t *testing.T, target string) {
	t.Helper()
	matches, _ := filepath.Glob(filepath.Join(target, "*"+moveTmpSuffix+"*"))
	if len(matches) > 0 {
		t.Fatalf("temporary copies left at target: %v", matches)
	}
}

func assertNoOverride(t *testing.T) {
	t.Helper()
	if _, err := os.Stat(locationOverridePath()); err == nil {
		t.Fatal("location override was written although the move did not complete")
	}
}

// An empty target is copied into as before: nothing refreshed, replaced or asked.
func TestDataDirMoveEmptyTargetCopies(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	// A zero-byte leftover counts as empty.
	if err := os.WriteFile(filepath.Join(target, contextFile), nil, 0o644); err != nil {
		t.Fatal(err)
	}

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error != "" || !snap.Done || snap.NeedsDecision {
		t.Fatalf("want a clean finished move, got %+v", snap)
	}
	if len(snap.Refreshed)+len(snap.Replaced)+len(snap.Kept)+len(snap.Recreated) != 0 {
		t.Fatalf("want plain copies only, got %+v", snap)
	}
	for _, f := range []string{indexFile, contextFile, usageFile} {
		if got := noteBodies(t, filepath.Join(target, f)); got != "one,two,three" {
			t.Fatalf("%s at target = %q", f, got)
		}
	}
	assertNoTmp(t, target)
}

// A target written by an earlier move from here and untouched since is behind even
// when rows were deleted and changed here afterward, which a row comparison alone
// could not tell from a diverged target. It is refreshed without asking, and the move
// can be run again before the restart although the override already names the target.
func TestDataDirMoveRefreshesOlderCopyFromMoveRecord(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	if snap := runMoveForTest(t, target, DataDirMoveOptions{}); snap.Error != "" || !snap.Done {
		t.Fatalf("first move: %+v", snap)
	}

	mustExec(t, ContextDB, `DELETE FROM notes WHERE id = 1`)
	mustExec(t, ContextDB, `UPDATE notes SET body = 'two-edited' WHERE id = 2`)
	mustExec(t, ContextDB, `INSERT INTO notes (id, body) VALUES (4, 'four')`)

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error != "" || !snap.Done || snap.NeedsDecision {
		t.Fatalf("second move: %+v", snap)
	}
	if len(snap.Refreshed) != 3 || len(snap.Replaced) != 0 || len(snap.Kept) != 0 {
		t.Fatalf("want all three refreshed, got refreshed=%v replaced=%v kept=%v", snap.Refreshed, snap.Replaced, snap.Kept)
	}
	if got := noteBodies(t, filepath.Join(target, contextFile)); got != "two-edited,three,four" {
		t.Fatalf("context.db at target = %q, want the current data", got)
	}
	if b := backupsOf(t, target, contextFile); len(b) != 0 {
		t.Fatalf("a refresh must not leave backups, got %v", b)
	}
	assertNoTmp(t, target)
}

// With no move record, a small target whose every row exists identically here is
// behind and gets refreshed.
func TestDataDirMoveRefreshesRowForRowSubset(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "one", "two")

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error != "" || !snap.Done || snap.NeedsDecision {
		t.Fatalf("move: %+v", snap)
	}
	if len(snap.Refreshed) != 1 || snap.Refreshed[0] != contextFile {
		t.Fatalf("want only %s refreshed, got %v", contextFile, snap.Refreshed)
	}
	if got := noteBodies(t, filepath.Join(target, contextFile)); got != "one,two,three" {
		t.Fatalf("context.db at target = %q", got)
	}
}

// A target with a row the current database lacks stops the move before anything is
// copied: every target file is as it was, no override is written, and the conflict
// says which file and what differs. Cancelling clears the pending decision.
func TestDataDirMoveDivergedTargetAsksAndCancelLeavesItAlone(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "one", "two", "three", "only-at-target")
	before, err := os.ReadFile(filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if !snap.NeedsDecision || snap.Done || snap.Error != "" || snap.Phase != "needs_decision" {
		t.Fatalf("want a move waiting for a decision, got %+v", snap)
	}
	if len(snap.Conflicts) != 1 || snap.Conflicts[0].File != contextFile {
		t.Fatalf("want one conflict on %s, got %+v", contextFile, snap.Conflicts)
	}
	c := snap.Conflicts[0]
	if !strings.Contains(c.Reason, "1 of its 4 rows") || len(c.Details) != 1 || !strings.Contains(c.Details[0], "notes: 1 of 4") {
		t.Fatalf("conflict does not say what differs: %+v", c)
	}
	if c.Rebuildable {
		t.Fatal("context.db must not be reported as rebuildable")
	}
	after, err := os.ReadFile(filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatal("target context.db changed although no choice was made")
	}
	// Nothing else was copied either: the other two files wait for the decision.
	for _, f := range []string{indexFile, usageFile} {
		if _, err := os.Stat(filepath.Join(target, f)); err == nil {
			t.Fatalf("%s was copied before the decision", f)
		}
	}
	assertNoTmp(t, target)
	assertNoOverride(t)

	if !CancelDataDirMoveDecision() {
		t.Fatal("cancel reported nothing pending")
	}
	if s := GetDataDirMoveSnapshot(); s.NeedsDecision || s.TargetDir != "" {
		t.Fatalf("cancel did not clear the move: %+v", s)
	}
	if CancelDataDirMoveDecision() {
		t.Fatal("second cancel should report nothing pending")
	}
}

// Choosing replace renames the diverged target to a dated backup that still opens and
// holds exactly what was there, then copies the current database in.
func TestDataDirMoveDivergedTargetReplaceKeepsBackup(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "one", "two", "three", "only-at-target")
	original, err := os.ReadFile(filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}

	snap := runMoveForTest(t, target, DataDirMoveOptions{OnConflict: MoveConflictReplace})
	if snap.Error != "" || !snap.Done || snap.NeedsDecision {
		t.Fatalf("move: %+v", snap)
	}
	if len(snap.Replaced) != 1 || snap.Replaced[0].File != contextFile {
		t.Fatalf("want %s replaced, got %+v", contextFile, snap.Replaced)
	}
	backup := snap.Replaced[0].Path
	if filepath.Dir(backup) != target || !strings.HasPrefix(filepath.Base(backup), contextFile+moveBackupInfix) {
		t.Fatalf("backup path %q is not a dated file next to the target", backup)
	}
	got, err := os.ReadFile(backup)
	if err != nil {
		t.Fatalf("backup missing: %v", err)
	}
	if string(got) != string(original) {
		t.Fatal("backup is not byte-for-byte what was at the target")
	}
	if b := noteBodies(t, backup); b != "one,two,three,only-at-target" {
		t.Fatalf("backup content = %q", b)
	}
	if b := noteBodies(t, filepath.Join(target, contextFile)); b != "one,two,three" {
		t.Fatalf("context.db at target = %q, want the current data", b)
	}
	if len(snap.Refreshed) != 0 {
		t.Fatalf("a replaced file must not be reported as refreshed: %v", snap.Refreshed)
	}
}

// A file at the target that is not a database cannot be shown to be behind, so it asks.
func TestDataDirMoveUnreadableTargetAsks(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	junk := []byte("pretend this is a real sqlite file already at the target")
	if err := os.WriteFile(filepath.Join(target, indexFile), junk, 0o644); err != nil {
		t.Fatal(err)
	}
	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if !snap.NeedsDecision || len(snap.Conflicts) != 1 || snap.Conflicts[0].File != indexFile || !snap.Conflicts[0].Rebuildable {
		t.Fatalf("want a conflict on %s, got %+v", indexFile, snap)
	}
	got, _ := os.ReadFile(filepath.Join(target, indexFile))
	if string(got) != string(junk) {
		t.Fatal("target file changed although no choice was made")
	}
}

// A target that was written after the earlier move copied it no longer matches its
// move record, so the record proves nothing and the extra row makes it a conflict.
func TestDataDirMoveTargetWrittenAfterCopyAsks(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	if snap := runMoveForTest(t, target, DataDirMoveOptions{}); snap.Error != "" || !snap.Done {
		t.Fatalf("first move: %+v", snap)
	}
	conn, err := sql.Open("sqlite3", filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}
	mustExec(t, conn, `INSERT INTO notes (id, body) VALUES (9, 'written-at-target')`)
	conn.Close()

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if !snap.NeedsDecision || len(snap.Conflicts) != 1 || snap.Conflicts[0].File != contextFile {
		t.Fatalf("want a conflict on %s only, got %+v", contextFile, snap)
	}
	if got := noteBodies(t, filepath.Join(target, contextFile)); got != "one,two,three,written-at-target" {
		t.Fatalf("target changed although no choice was made: %q", got)
	}
}

// An untouched earlier copy is still not refreshed when none of its rows are in the
// current database: that is what a current database that was started fresh looks like.
func TestDataDirMoveRecordedCopyAsksWhenCurrentDataWasReset(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	if snap := runMoveForTest(t, target, DataDirMoveOptions{}); snap.Error != "" || !snap.Done {
		t.Fatalf("first move: %+v", snap)
	}
	mustExec(t, ContextDB, `DELETE FROM notes`)

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if !snap.NeedsDecision || len(snap.Conflicts) != 1 || snap.Conflicts[0].File != contextFile {
		t.Fatalf("want a conflict on %s only, got %+v", contextFile, snap)
	}
}

// A copy that fails part-way leaves the target exactly as it was: the older copy is
// still there and readable, no temporary file stays behind, no override is written.
func TestDataDirMoveInterruptedCopyLeavesTargetIntact(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "one", "two")
	before, err := os.ReadFile(filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}

	prev := vacuumInto
	t.Cleanup(func() { vacuumInto = prev })
	vacuumInto = func(pool *sql.DB, dest string) error {
		if pool == DB {
			// The last file: write half a copy, then fail like a full disk or a pulled drive.
			os.WriteFile(dest, []byte("partial"), 0o644)
			return errors.New("simulated interruption")
		}
		return prev(pool, dest)
	}

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error == "" || snap.Done || !strings.Contains(snap.Error, "nothing at the target was changed") {
		t.Fatalf("want a failed move that says the target is unchanged, got %+v", snap)
	}
	after, err := os.ReadFile(filepath.Join(target, contextFile))
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatal("target context.db changed although the move failed")
	}
	for _, f := range []string{indexFile, usageFile} {
		if _, err := os.Stat(filepath.Join(target, f)); err == nil {
			t.Fatalf("%s was put in place although the move failed", f)
		}
	}
	assertNoTmp(t, target)
	assertNoOverride(t)

	// The next move clears nothing it should not and completes.
	vacuumInto = prev
	if snap := runMoveForTest(t, target, DataDirMoveOptions{}); snap.Error != "" || !snap.Done {
		t.Fatalf("retry after interruption: %+v", snap)
	}
}

// A temporary copy left by a move that died is removed by the next move, not used.
func TestDataDirMoveClearsLeftoverTemporaryCopy(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	if err := os.WriteFile(filepath.Join(target, indexFile+moveTmpSuffix), []byte("partial"), 0o644); err != nil {
		t.Fatal(err)
	}
	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error != "" || !snap.Done {
		t.Fatalf("move: %+v", snap)
	}
	if got := noteBodies(t, filepath.Join(target, indexFile)); got != "one,two,three" {
		t.Fatalf("index.db at target = %q", got)
	}
	assertNoTmp(t, target)
}

// Too little free space stops the move before anything is copied or renamed, also
// when the caller already chose replace.
func TestDataDirMoveNotEnoughDiskStopsBeforeCopying(t *testing.T) {
	openMoveTestPools(t)
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "only-at-target")
	restore := SetFreeBytesFuncForTest(func(string) (uint64, error) { return 1 << 20, nil })
	t.Cleanup(restore)

	snap := runMoveForTest(t, target, DataDirMoveOptions{OnConflict: MoveConflictReplace})
	if snap.Done || !strings.Contains(snap.Error, "not enough free space") {
		t.Fatalf("want a not-enough-space failure, got %+v", snap)
	}
	if got := noteBodies(t, filepath.Join(target, contextFile)); got != "only-at-target" {
		t.Fatalf("target changed although the move was refused: %q", got)
	}
	if b := backupsOf(t, target, contextFile); len(b) != 0 {
		t.Fatalf("no backup should be made when the move is refused, got %v", b)
	}
	assertNoTmp(t, target)
	assertNoOverride(t)
}

// With nothing to copy from, a database already at the target is still kept: it is
// the only copy there is.
func TestDataDirMoveKeepsTargetWhenSourceUnavailable(t *testing.T) {
	openMoveTestPools(t)
	IndexDB.Close()
	IndexDB = nil
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, indexFile), "kept")

	snap := runMoveForTest(t, target, DataDirMoveOptions{})
	if snap.Error != "" || !snap.Done || snap.NeedsDecision {
		t.Fatalf("move: %+v", snap)
	}
	if len(snap.Kept) != 1 || snap.Kept[0] != indexFile {
		t.Fatalf("want only %s kept, got %v", indexFile, snap.Kept)
	}
	if got := noteBodies(t, filepath.Join(target, indexFile)); got != "kept" {
		t.Fatalf("kept index.db = %q", got)
	}
}

func TestStartDataDirMoveRejectsUnknownOnConflict(t *testing.T) {
	openMoveTestPools(t)
	started, errMsg := StartDataDirMove(t.TempDir(), DataDirMoveOptions{OnConflict: "overwrite"})
	if started || !strings.Contains(errMsg, "on_conflict") {
		t.Fatalf("started=%v err=%q", started, errMsg)
	}
	if GetDataDirMoveSnapshot().Active {
		t.Fatal("a rejected move must not stay active")
	}
}

// The source files are never modified or removed by a move, whichever path it takes.
func TestDataDirMoveLeavesSourceDataAlone(t *testing.T) {
	openMoveTestPools(t)
	source := filepath.Dir(contextDBPath())
	target := t.TempDir()
	writeTargetDB(t, filepath.Join(target, contextFile), "only-at-target")
	if snap := runMoveForTest(t, target, DataDirMoveOptions{OnConflict: MoveConflictReplace}); snap.Error != "" || !snap.Done {
		t.Fatalf("move: %+v", snap)
	}
	var n int
	for _, pool := range []*sql.DB{IndexDB, ContextDB, DB} {
		if err := pool.QueryRow(`SELECT COUNT(*) FROM notes`).Scan(&n); err != nil || n != 3 {
			t.Fatalf("source rows = %d, err = %v", n, err)
		}
	}
	for _, f := range []string{indexFile, contextFile, usageFile} {
		if _, err := os.Stat(filepath.Join(source, f)); err != nil {
			t.Fatalf("source %s missing after move: %v", f, err)
		}
	}
}
