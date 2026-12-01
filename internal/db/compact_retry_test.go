package db

import (
	"database/sql"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// compactWorld is a fresh data directory with the retry state cleared and short
// retry delays.
func compactWorld(t *testing.T, delays ...time.Duration) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	require.NoError(t, Init())
	prevDelays, prevVacuum := compactRetryDelays, vacuumDB
	compactRetryDelays = delays
	resetCompactState()
	t.Cleanup(func() {
		waitCompactIdle()
		compactRetryDelays, vacuumDB = prevDelays, prevVacuum
		resetCompactState()
		Close()
	})
}

func resetCompactState() {
	compactMu.Lock()
	if compactRetry != nil {
		compactRetry.Stop()
		compactRetry = nil
	}
	compactRetries, compactLast, compactPending = 0, CompactResult{}, false
	compactMu.Unlock()
}

func waitCompactIdle() {
	compactMu.Lock()
	if compactRetry != nil {
		compactRetry.Stop()
		compactRetry = nil
	}
	for compactRunning {
		compactIdle.Wait()
	}
	compactMu.Unlock()
}

// A removal leaves free pages in index.db; a compaction that works returns them
// to the disk and says so.
func TestCompactShrinksTheIndexAndReportsSizes(t *testing.T) {
	compactWorld(t)
	require.NoError(t, IndexWrite(func(tx *sql.Tx) error {
		for i := 0; i < 400; i++ {
			if _, err := tx.Exec(`INSERT INTO vectors (content_hash, vector, doc_type, source_file, name, kind, project_path) VALUES (?, ?, 'code', 'f.go', 'X', 'function', '/p')`,
				fmt.Sprintf("h%d", i), make([]byte, 8192)); err != nil {
				return err
			}
		}
		return nil
	}))
	require.NoError(t, IndexWrite(func(tx *sql.Tx) error {
		_, err := tx.Exec(`DELETE FROM vectors WHERE project_path = '/p'`)
		return err
	}))
	free, total, err := IndexFreeBytes()
	require.NoError(t, err)
	assert.Greater(t, free, int64(2<<20), "the deleted vectors are free pages inside the file")
	assert.GreaterOrEqual(t, total, free)

	result := CompactAndWait()

	assert.Empty(t, result.Error)
	assert.Nil(t, result.RetryAt)
	assert.Less(t, result.AfterBytes, result.BeforeBytes, "the files shrank")
	freeAfter, _, err := IndexFreeBytes()
	require.NoError(t, err)
	assert.Zero(t, freeAfter)
	last, ok := LastCompaction()
	require.True(t, ok)
	assert.Equal(t, result, last)
}

// A compaction that fails is reported with its error and tried again; the retry
// that works clears the error.
func TestCompactFailsOnceIsReportedAndRetried(t *testing.T) {
	compactWorld(t, 20*time.Millisecond)
	var calls atomic.Int32
	vacuumDB = func(c *sql.DB) error {
		if calls.Add(1) == 1 {
			return errors.New("database is locked")
		}
		return nil
	}

	failed := CompactAndWait()
	assert.Equal(t, "index: database is locked", failed.Error)
	require.NotNil(t, failed.RetryAt, "a failed compaction says when it will be tried again")

	require.Eventually(t, func() bool {
		last, _ := LastCompaction()
		return last.Error == "" && last.At.After(failed.At)
	}, 5*time.Second, 5*time.Millisecond, "the retry runs by itself and succeeds")
	last, _ := LastCompaction()
	assert.Nil(t, last.RetryAt)
	assert.GreaterOrEqual(t, calls.Load(), int32(4), "the first pass tried all three databases, the retry at least the index")
}

// Retries are bounded: after the last delay the next attempt is the daily one.
func TestCompactStopsRetryingAfterTheLastDelay(t *testing.T) {
	compactWorld(t, 5*time.Millisecond, 5*time.Millisecond)
	var passes atomic.Int32
	vacuumDB = func(c *sql.DB) error {
		if c == IndexDB {
			passes.Add(1)
		}
		return errors.New("database is locked")
	}

	Compact()
	require.Eventually(t, func() bool { return passes.Load() == 3 }, 5*time.Second, 5*time.Millisecond, "the first pass and two retries")
	time.Sleep(50 * time.Millisecond)
	assert.EqualValues(t, 3, passes.Load(), "no further retry is scheduled")
	last, _ := LastCompaction()
	assert.NotEmpty(t, last.Error)
	assert.Nil(t, last.RetryAt)
}

// A reader that holds a snapshot keeps the checkpoint after VACUUM from
// finishing. The compaction says so instead of looking like it did nothing.
func TestCompactReportsACheckpointHeldUpByAReader(t *testing.T) {
	compactWorld(t)
	require.NoError(t, IndexWrite(func(tx *sql.Tx) error {
		for i := 0; i < 200; i++ {
			if _, err := tx.Exec(`INSERT INTO vectors (content_hash, vector, doc_type, source_file, name, kind, project_path) VALUES (?, ?, 'code', 'f.go', 'X', 'function', '/p')`,
				fmt.Sprintf("h%d", i), make([]byte, 8192)); err != nil {
				return err
			}
		}
		return nil
	}))
	// An open cursor is a read transaction pinned to the snapshot before the VACUUM.
	rows, err := IndexDB.Query(`SELECT id FROM vectors`)
	require.NoError(t, err)
	require.True(t, rows.Next())
	require.NoError(t, IndexWrite(func(tx *sql.Tx) error {
		_, err := tx.Exec(`DELETE FROM vectors WHERE project_path = '/p'`)
		return err
	}))

	result := CompactAndWait()
	require.NoError(t, rows.Close())

	assert.Empty(t, result.Error, "the VACUUM itself worked")
	assert.True(t, result.CheckpointPending, "but its result is still in the WAL")
}
