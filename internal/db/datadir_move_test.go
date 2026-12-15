package db

import (
	"database/sql"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// StartDataDirMove used to check-then-act (read Active, run validation, only
// then set Active), leaving a window where concurrent calls could all pass the
// check and all launch runDataDirMove against the same target. Exactly one of
// many simultaneous calls must win.
func TestStartDataDirMoveIsExclusiveUnderConcurrency(t *testing.T) {
	// A successful move writes the winning target to locationOverridePath(), which
	// resolves under $HOME — without isolating HOME here, this test overwrites the
	// real ~/.astcache.location with this test's t.TempDir() target, which then
	// vanishes when the test finishes, breaking the real ast-mcp on this machine
	// until someone notices and deletes the stray override file.
	prevHome := os.Getenv("HOME")
	t.Cleanup(func() { os.Setenv("HOME", prevHome) })
	os.Setenv("HOME", t.TempDir())

	dataDirMoveMu.Lock()
	dataDirMove = DataDirMoveSnapshot{}
	dataDirMoveMu.Unlock()

	target := t.TempDir()
	const n = 20
	var wg sync.WaitGroup
	var startedCount int32
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			started, _ := StartDataDirMove(target, DataDirMoveOptions{})
			if started {
				atomic.AddInt32(&startedCount, 1)
			}
		}()
	}
	wg.Wait()
	if startedCount != 1 {
		t.Fatalf("started count=%d want exactly 1", startedCount)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if !GetDataDirMoveSnapshot().Active {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("move did not finish in time")
}

// A successful move used to call RestartProcess automatically. That was reverted
// (see RestartProcess's doc comment) after restarting in place was found to crash
// the process under concurrent background load rather than reliably restart it —
// a failed automatic restart is silent downtime, worse than requiring a manual
// "Restart now" click. This guards against that automatic call coming back.
func TestStartDataDirMoveDoesNotAutoRestart(t *testing.T) {
	prevHome := os.Getenv("HOME")
	t.Cleanup(func() { os.Setenv("HOME", prevHome) })
	os.Setenv("HOME", t.TempDir())

	prevRestart := RestartProcess
	t.Cleanup(func() { RestartProcess = prevRestart })
	called := false
	RestartProcess = func() { called = true }

	dataDirMoveMu.Lock()
	dataDirMove = DataDirMoveSnapshot{}
	dataDirMoveMu.Unlock()

	target := t.TempDir()
	started, errMsg := StartDataDirMove(target, DataDirMoveOptions{})
	if !started {
		t.Fatalf("move did not start: %s", errMsg)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if !GetDataDirMoveSnapshot().Active {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if GetDataDirMoveSnapshot().Active {
		t.Fatal("move did not finish in time")
	}
	if called {
		t.Fatal("expected RestartProcess NOT to be called automatically after a successful move")
	}
}

// TestRunDataDirMoveRecreatesMissingSourceInsteadOfCopying simulates a USB drive that
// disconnected and came back with index.db missing while the pool handle stayed open
// (non-nil). The move must not try to VACUUM INTO from that dead source — which would
// have SQLite silently recreate an empty file there first — and instead start a fresh
// empty database at the target and report it as recreated, while still copying the two
// databases whose source files are intact.
func TestRunDataDirMoveRecreatesMissingSourceInsteadOfCopying(t *testing.T) {
	prevHome, prevDBPath := os.Getenv("HOME"), os.Getenv("DB_PATH")
	prevIndex, prevContext, prevUsage := IndexDB, ContextDB, DB
	t.Cleanup(func() {
		os.Setenv("HOME", prevHome)
		if prevDBPath == "" {
			os.Unsetenv("DB_PATH")
		} else {
			os.Setenv("DB_PATH", prevDBPath)
		}
		IndexDB, ContextDB, DB = prevIndex, prevContext, prevUsage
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
	t.Cleanup(func() {
		for _, c := range []*sql.DB{IndexDB, ContextDB, DB} {
			if c != nil {
				c.Close()
			}
		}
	})

	if _, err := IndexDB.Exec(`CREATE TABLE t (id INTEGER)`); err != nil {
		t.Fatal(err)
	}
	// Delete the backing file out from under the still-open pool.
	os.Remove(indexDBPath())
	os.Remove(indexDBPath() + "-wal")
	os.Remove(indexDBPath() + "-shm")

	dataDirMoveMu.Lock()
	dataDirMove = DataDirMoveSnapshot{}
	dataDirMoveMu.Unlock()

	target := t.TempDir()
	started, errMsg := StartDataDirMove(target, DataDirMoveOptions{})
	if !started {
		t.Fatalf("move did not start: %s", errMsg)
	}

	deadline := time.Now().Add(5 * time.Second)
	var snap DataDirMoveSnapshot
	for time.Now().Before(deadline) {
		snap = GetDataDirMoveSnapshot()
		if !snap.Active {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if snap.Active {
		t.Fatal("move did not finish in time")
	}
	if snap.Error != "" {
		t.Fatalf("move failed: %s", snap.Error)
	}
	if len(snap.Recreated) != 1 || snap.Recreated[0] != indexFile {
		t.Fatalf("expected only %s recreated, got %v", indexFile, snap.Recreated)
	}
	if _, err := os.Stat(filepath.Join(target, indexFile)); err != nil {
		t.Fatalf("expected a fresh %s at target: %v", indexFile, err)
	}
	if _, err := os.Stat(filepath.Join(target, contextFile)); err != nil {
		t.Fatalf("expected copied %s at target: %v", contextFile, err)
	}
	if _, err := os.Stat(filepath.Join(target, usageFile)); err != nil {
		t.Fatalf("expected copied %s at target: %v", usageFile, err)
	}
}

// TestRunDataDirMoveRecreatesWhenPoolIsNil simulates IndexDB being nil at move time —
// e.g. WAL maintenance quiesced it (quiesceIndexPool) and restoreIndexPool couldn't
// reopen it because the drive holding it went missing. The move must not fail outright
// ("database not open"); it should start a fresh empty database at the target for that
// file, same as a missing source file, while still copying the other two.
func TestRunDataDirMoveRecreatesWhenPoolIsNil(t *testing.T) {
	prevHome, prevDBPath := os.Getenv("HOME"), os.Getenv("DB_PATH")
	prevIndex, prevContext, prevUsage := IndexDB, ContextDB, DB
	t.Cleanup(func() {
		os.Setenv("HOME", prevHome)
		if prevDBPath == "" {
			os.Unsetenv("DB_PATH")
		} else {
			os.Setenv("DB_PATH", prevDBPath)
		}
		IndexDB, ContextDB, DB = prevIndex, prevContext, prevUsage
	})
	os.Setenv("HOME", t.TempDir())
	os.Unsetenv("DB_PATH")

	var err error
	if ContextDB, err = openPool(contextDBPath()); err != nil {
		t.Fatal(err)
	}
	if DB, err = openPool(usageDBPath()); err != nil {
		t.Fatal(err)
	}
	IndexDB = nil
	t.Cleanup(func() {
		for _, c := range []*sql.DB{ContextDB, DB} {
			if c != nil {
				c.Close()
			}
		}
	})

	dataDirMoveMu.Lock()
	dataDirMove = DataDirMoveSnapshot{}
	dataDirMoveMu.Unlock()

	target := t.TempDir()
	started, errMsg := StartDataDirMove(target, DataDirMoveOptions{})
	if !started {
		t.Fatalf("move did not start: %s", errMsg)
	}

	deadline := time.Now().Add(5 * time.Second)
	var snap DataDirMoveSnapshot
	for time.Now().Before(deadline) {
		snap = GetDataDirMoveSnapshot()
		if !snap.Active {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if snap.Active {
		t.Fatal("move did not finish in time")
	}
	if snap.Error != "" {
		t.Fatalf("move failed: %s", snap.Error)
	}
	if len(snap.Recreated) != 1 || snap.Recreated[0] != indexFile {
		t.Fatalf("expected only %s recreated, got %v", indexFile, snap.Recreated)
	}
	if _, err := os.Stat(filepath.Join(target, indexFile)); err != nil {
		t.Fatalf("expected a fresh %s at target: %v", indexFile, err)
	}
	if _, err := os.Stat(filepath.Join(target, contextFile)); err != nil {
		t.Fatalf("expected copied %s at target: %v", contextFile, err)
	}
	if _, err := os.Stat(filepath.Join(target, usageFile)); err != nil {
		t.Fatalf("expected copied %s at target: %v", usageFile, err)
	}
}
