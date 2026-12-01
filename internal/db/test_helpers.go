package db

import (
	"database/sql"
	"errors"
	"os"
	"time"
)

// BeginWALMaintenanceForTest starts WAL maintenance tracking (tests only).
func BeginWALMaintenanceForTest(reason string) { beginWALMaintenance(reason) }

// EndWALMaintenanceForTest ends WAL maintenance tracking (tests only).
func EndWALMaintenanceForTest() { endWALMaintenance() }

// SetIndexReadGateForTest sets the index read gate (tests only).
func SetIndexReadGateForTest(v bool) { indexReadGate.Store(v) }

// RestoreIndexPoolForTest reopens the index pool after quiesce (tests only).
func RestoreIndexPoolForTest() error { return restoreIndexPool() }

// QuiesceIndexPoolForTest closes the index pool for TRUNCATE (tests only).
func QuiesceIndexPoolForTest() error { return quiesceIndexPool() }

// SetHomeForTest points cache paths at dir/home/.astcache; returns restore func.
func SetHomeForTest(dir string) func() {
	prev := os.Getenv("HOME")
	os.Setenv("HOME", dir)
	return func() { os.Setenv("HOME", prev) }
}

// WaitInitFTSRebuildForTest blocks until Init's background FTS rebuild finishes (tests only).
func WaitInitFTSRebuildForTest() { waitFTSRebuild() }

// FailNextVacuumForTest makes the next n VACUUM statements fail with "database
// is locked" and retries a failed compaction after retry. The returned func puts
// the real behaviour back; call it once no compaction is running.
func FailNextVacuumForTest(n int, retry time.Duration) (restore func()) {
	compactMu.Lock()
	prevVacuum, prevDelays := vacuumDB, compactRetryDelays
	left := n
	vacuumDB = func(c *sql.DB) error {
		compactMu.Lock()
		fail := left > 0
		if fail {
			left--
		}
		compactMu.Unlock()
		if fail {
			return errors.New("database is locked")
		}
		return prevVacuum(c)
	}
	compactRetryDelays = []time.Duration{retry}
	compactRetries, compactLast = 0, CompactResult{}
	compactMu.Unlock()
	return func() {
		compactMu.Lock()
		if compactRetry != nil {
			compactRetry.Stop()
			compactRetry = nil
		}
		for compactRunning {
			compactIdle.Wait()
		}
		vacuumDB, compactRetryDelays = prevVacuum, prevDelays
		compactRetries, compactLast = 0, CompactResult{}
		compactMu.Unlock()
	}
}
