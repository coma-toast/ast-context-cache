package db

import (
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/startup"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

const (
	selectSettingQuery     = "SELECT value FROM settings WHERE key = ?"
	upsertSettingQuery     = "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value"
	insertSettingQuery     = "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING"
	selectAllSettingsQuery = "SELECT key, value FROM settings"
	upsertIndexedFileQuery = `INSERT INTO indexed_files (file, project_path, indexed_at, parser_version) VALUES (?, ?, ?, ?)
		ON CONFLICT(file, project_path) DO UPDATE SET indexed_at = excluded.indexed_at, parser_version = excluded.parser_version`
	selectIndexedFilesQuery    = "SELECT file, indexed_at, COALESCE(parser_version, 0) FROM indexed_files WHERE project_path = ?"
	deleteIndexedFileQuery     = "DELETE FROM indexed_files WHERE file = ? AND project_path = ?"
	vacuumQuery                = `VACUUM`
	selectFreelistCountQuery   = `PRAGMA freelist_count`
	walCheckpointTruncateQuery = `PRAGMA wal_checkpoint(TRUNCATE)`
	selectPageCountQuery       = `PRAGMA page_count`
	selectPageSizeQuery        = `PRAGMA page_size`
)

// DefaultLogPath is the default ast-mcp server log file (ast-mcp start / dashboard Logs tab).
// It lives in the active data directory, so two instances with different DB_PATH
// values (or location overrides) never share one log file. Under systemd the
// units log to the journal anyway; this path covers `ast-mcp start` and the
// dashboard Logs tab.
func DefaultLogPath() string {
	return filepath.Join(GetDataDir(), "ast-mcp.log")
}

func Init() error {
	if _, err := ResolveDataDir(); err != nil {
		p := locationOverridePath()
		startup.MarkDataDirUnavailable(fmt.Sprintf("configured data directory unavailable (reconnect the drive, or delete %s to use the default location)", p))
		if !errs.HasCode(err, errs.CodeInvalidInput) {
			startup.SetMessage("Data directory unavailable")
		}
		return nil
	}
	idxPath := indexDBPath()
	ctxPath := contextDBPath()
	usePath := usageDBPath()
	if err := os.MkdirAll(cacheDir(), 0o755); err != nil {
		return err
	}
	// Once per process, before any pool opens: sweep zero-byte legacy DB files.
	removeEmptyLegacyDBs(cacheDir())
	if needsSplitMigration(usePath, idxPath) {
		startup.SetMessage("Migrating database to split layout…")
		if err := migrateSplitDB(usePath, idxPath, ctxPath); err != nil {
			return err
		}
	}
	// Before any pool opens or schema step runs: copy 4.x databases aside, once.
	if err := snapshotPre50(ctxPath, "context"); err != nil {
		return err
	}
	if err := snapshotPre50(usePath, "usage"); err != nil {
		return err
	}
	startup.SetMessage("Opening databases…")
	// Not ready while the pools are reassigned; re-checked on every return below,
	// including the errors, which leave some of them open.
	poolsOpen.Store(false)
	defer syncPoolsOpen()
	// A previous Init's batchers read DB; stop them before it's reassigned.
	stopWriteBatchers()
	resetProjectLifecycleCache()
	var err error
	IndexDB, err = openPool(idxPath)
	if err != nil {
		return fmtOpenErr("index", idxPath, err)
	}
	indexWriteDB, err = openIndexWritePool(idxPath)
	if err != nil {
		return fmtOpenErr("index write", idxPath, err)
	}
	ContextDB, err = openPool(ctxPath)
	if err != nil {
		return fmtOpenErr("context", ctxPath, err)
	}
	HandoffWriteDB, err = openHandoffWritePool(ctxPath)
	if err != nil {
		return fmtOpenErr("handoff write", ctxPath, err)
	}
	DB, err = openPool(usePath)
	if err != nil {
		return fmtOpenErr("usage", usePath, err)
	}
	initIndexSchema(IndexDB)
	initUsageSchema(DB)
	initContextSchema(ContextDB)
	if err := migrateSchemas(idxPath, ctxPath, usePath); err != nil {
		return err
	}
	if err := createFTSTriggers(IndexDB); err != nil {
		// Not fatal: StartFTSSelfCheck retries, and search still works on whatever
		// the indexes already hold.
		logger.Warn("Failed to create FTS triggers", "error", err)
	}
	startIndexWriter()
	StartWriteBatchers()
	startFTSRebuild(IndexDB)
	return nil
}

func GetSetting(key, defaultValue string) string {
	if DB == nil {
		return defaultValue
	}
	var value string
	err := DB.QueryRow(selectSettingQuery, key).Scan(&value)
	if err != nil {
		return defaultValue
	}
	return value
}

func SetSetting(key, value string) error {
	_, err := DB.Exec(upsertSettingQuery, key, value)
	return err
}

// ClaimSetting sets key only when it is unset, reporting whether this call set it. Concurrent
// processes sharing the database see exactly one claim succeed.
func ClaimSetting(key, value string) (bool, error) {
	res, err := DB.Exec(insertSettingQuery, key, value)
	if err != nil {
		return false, errs.WrapMessage("failed to claim setting", err, "key", key)
	}
	n, err := res.RowsAffected()
	if err != nil {
		return false, errs.WrapMessage("failed to claim setting", err, "key", key)
	}
	return n == 1, nil
}

func GetAllSettings() map[string]string {
	result := map[string]string{}
	if DB == nil {
		return result
	}
	rows, err := DB.Query(selectAllSettingsQuery)
	if err != nil {
		return result
	}
	defer rows.Close()
	for rows.Next() {
		var k, v string
		rows.Scan(&k, &v)
		result[k] = v
	}
	return result
}

func LogQuery(toolName string, args map[string]interface{}, m QueryLogMetrics, projectPath, errMsg string) {
	enqueueQueryLog(toolName, args, m, projectPath, errMsg)
}

// EstimateTokens returns the o200k token count of text (len/4 if the tokenizer is unavailable).
func EstimateTokens(text string) int {
	return tokens.Count(text)
}

// RelPath strips the projectPath prefix from an absolute file path, returning
// a relative path for more compact (token-efficient) results.
func RelPath(file, projectPath string) string {
	if projectPath != "" && strings.HasPrefix(file, projectPath+"/") {
		return strings.TrimPrefix(file, projectPath+"/")
	}
	return file
}

// QualifiedName returns a symbol's in-file qualified name — Class.method for a
// member, the bare name for a top-level symbol — from the fqn the indexer stores
// as "<file basename>.<qualified name>". Any other fqn shape (plaintext rows use
// "<path>#plaintext") yields name, so callers can treat q != name as "member".
func QualifiedName(fqn, file, name string) string {
	if q, ok := strings.CutPrefix(fqn, filepath.Base(file)+"."); ok && q != "" {
		return q
	}
	return name
}

func UpsertIndexedFile(file, projectPath string, indexedAt time.Time) {
	_ = IndexWrite(func(tx *sql.Tx) error {
		return UpsertIndexedFileWith(tx, file, projectPath, indexedAt)
	})
}

// ParserVersion reports the symbol-extractor version a file would be indexed
// with today. The indexer installs it (db cannot import indexer); files whose
// indexed_files row carries an older version are treated as stale.
var ParserVersion = func(file string) int { return 0 }

// UpsertIndexedFileWith writes indexed_files using the given executor (e.g. within a transaction).
func UpsertIndexedFileWith(e Execer, file, projectPath string, indexedAt time.Time) error {
	_, err := e.Exec(upsertIndexedFileQuery, file, projectPath, indexedAt.Format(time.RFC3339), ParserVersion(file))
	return err
}

// GetIndexedFiles maps each indexed file to when it was indexed. A file indexed
// by an older parser (see ParserVersion) maps to the zero time so mtime-based
// catch-up re-indexes it even though it hasn't changed on disk.
func GetIndexedFiles(projectPath string) map[string]time.Time {
	result := map[string]time.Time{}
	conn, err := IndexReader()
	if err != nil {
		return result
	}
	rows, err := conn.Query(selectIndexedFilesQuery, projectPath)
	if err != nil {
		return result
	}
	defer rows.Close()
	for rows.Next() {
		var file, ts string
		var version int
		rows.Scan(&file, &ts, &version)
		if t, err := time.Parse(time.RFC3339, ts); err == nil {
			if version < ParserVersion(file) {
				t = time.Time{}
			}
			result[file] = t
		}
	}
	return result
}

func DeleteIndexedFile(file, projectPath string) {
	_ = IndexWrite(func(tx *sql.Tx) error {
		_, err := tx.Exec(deleteIndexedFileQuery, file, projectPath)
		return err
	})
}

// FormatFileSize formats a byte count for dashboard display.
func FormatFileSize(bytes int64) string {
	switch {
	case bytes >= 1024*1024*1024:
		return fmt.Sprintf("%.2f GB", float64(bytes)/(1024*1024*1024))
	case bytes >= 1024*1024:
		return fmt.Sprintf("%.1f MB", float64(bytes)/(1024*1024))
	case bytes >= 1024:
		return fmt.Sprintf("%d KB", bytes/1024)
	default:
		return fmt.Sprintf("%d B", bytes)
	}
}

// deferredStartupWALCheckpoint runs after init so ForceCheckpointWAL does not contend with embedder startup.
func deferredStartupWALCheckpoint(walAtStart int64) {
	time.Sleep(2 * time.Minute)
	indexWal := IndexWalBytes()
	if indexWal <= walTruncateBytes {
		return
	}
	logger.Info("Running deferred startup WAL checkpoint", "index_wal", FormatFileSize(indexWal), "boot_index_wal", FormatFileSize(walAtStart))
	maintainWAL("startup", true)
}

func StartWALCheckpoint() {
	if wal := IndexWalBytes(); wal > walTruncateBytes {
		logger.Info("Large index WAL at startup, deferring checkpoint until server is up", "index_wal", FormatFileSize(wal))
		go deferredStartupWALCheckpoint(wal)
	}
	passiveTicker := time.NewTicker(30 * time.Second)
	maintTicker := time.NewTicker(90 * time.Second)
	truncateTicker := time.NewTicker(30 * time.Minute)
	vacuumTicker := time.NewTicker(24 * time.Hour)
	retentionTicker := time.NewTicker(24 * time.Hour)
	go func() {
		time.Sleep(90 * time.Second)
		retryQueryRetention("startup")
	}()
	for {
		select {
		case <-passiveTicker.C:
			if wal := IndexWalBytes(); wal >= walPassiveBytes && wal <= walTruncateBytes {
				runPassiveCheckpoint()
			}
		case <-maintTicker.C:
			runWALMaintenanceCycle("periodic")
		case <-truncateTicker.C:
			wal := IndexWalBytes()
			if wal <= walTruncateBytes {
				continue
			}
			if shouldForceCheckpoint(wal) {
				maintainWAL("scheduled", true)
			} else {
				runWALMaintenanceCycle("scheduled")
			}
		case <-retentionTicker.C:
			retryQueryRetention("daily")
		case <-vacuumTicker.C:
			Compact()
		}
	}
}

var (
	compactMu       sync.Mutex
	compactIdle     = sync.NewCond(&compactMu)
	compactRunning  bool
	compactPending  bool
	compactRunCount int // test-only observability; incremented under compactMu
	// compactLast is the outcome of the most recent pass; compactRetries counts
	// failed passes since the last one that worked.
	compactLast    CompactResult
	compactRetries int
	compactRetry   *time.Timer

	// vacuumDB runs VACUUM on one pool. Swapped by tests.
	vacuumDB = func(c *sql.DB) error {
		_, err := c.Exec(vacuumQuery)
		return err
	}
)

// compactRetryDelays are the waits before each retry of a failed compaction.
// After the last one the next attempt is the daily one. A var so tests can
// shorten it.
var compactRetryDelays = []time.Duration{time.Minute, 5 * time.Minute, 15 * time.Minute, 30 * time.Minute, time.Hour}

// CompactResult is the outcome of one compaction pass over the three databases.
type CompactResult struct {
	At time.Time `json:"at"`
	// BeforeBytes and AfterBytes are the main database files' total size.
	BeforeBytes int64 `json:"before_bytes"`
	AfterBytes  int64 `json:"after_bytes"`
	// Error is empty when every VACUUM succeeded. Otherwise it names each
	// database that failed and why.
	Error string `json:"error,omitempty"`
	// CheckpointPending is true when a VACUUM worked but its result is still in
	// the WAL because readers kept the checkpoint from finishing. The file on disk
	// shrinks when the periodic WAL maintenance gets it through.
	CheckpointPending bool `json:"checkpoint_pending,omitempty"`
	// RetryAt is when a failed pass is tried again, nil when no retry is set.
	RetryAt *time.Time `json:"retry_at,omitempty"`
}

// LastCompaction returns the outcome of the most recent compaction pass in this
// process, or false when none has run yet.
func LastCompaction() (CompactResult, bool) {
	compactMu.Lock()
	defer compactMu.Unlock()
	return compactLast, !compactLast.At.IsZero()
}

// Compact runs VACUUM on all three databases. Several independent callers can trigger
// this concurrently (deleting/resetting more than one project fires one goroutine each,
// plus the manual prune action and the daily ticker) — VACUUM is exclusive and expensive,
// and running several at once against the same files causes cascading "database is
// locked" errors and runaway WAL growth. But a plain "skip if already running" guard
// silently drops work: if project A's delete arrives while project B's compaction is
// already mid-VACUUM, A's freed pages never get reclaimed unless something runs again
// after B finishes. So a concurrent call instead marks a pending flag; the in-progress
// run checks it after finishing and does one more pass if anything came in meanwhile,
// coalescing any number of concurrent callers into at most two actual VACUUM runs.
//
// A pass in which any VACUUM fails (a busy database is the usual cause) is logged
// with the error and tried again after compactRetryDelays, instead of waiting for
// the next daily run with the freed space still on disk.
func Compact() {
	compactMu.Lock()
	if compactRunning {
		compactPending = true
		compactMu.Unlock()
		logger.Info("VACUUM already in progress, will run again once it finishes")
		return
	}
	compactRunning = true
	compactMu.Unlock()

	// Reuses the WAL-maintenance status/banner plumbing so the dashboard shows a busy
	// indicator instead of index/vector counts silently reading as zero while the
	// databases are quiesced for VACUUM.
	beginWALMaintenance("vacuum")
	setWALPhase(WALPhaseVacuum, "")
	defer endWALMaintenance()

	for {
		result := runCompactOnce()
		compactMu.Lock()
		compactRunCount++
		scheduleCompactRetryLocked(&result)
		compactLast = result
		if !compactPending {
			compactRunning = false
			compactIdle.Broadcast()
			compactMu.Unlock()
			return
		}
		compactPending = false
		compactMu.Unlock()
	}
}

// scheduleCompactRetryLocked sets the retry for a failed pass, or clears the
// retry state after one that worked. compactMu must be held.
func scheduleCompactRetryLocked(result *CompactResult) {
	if compactRetry != nil {
		compactRetry.Stop()
		compactRetry = nil
	}
	if result.Error == "" {
		compactRetries = 0
		return
	}
	if compactRetries >= len(compactRetryDelays) {
		logger.Warn("VACUUM failed again; giving up until the next daily run", "attempts", compactRetries+1, "error", result.Error)
		compactRetries = 0
		return
	}
	delay := compactRetryDelays[compactRetries]
	compactRetries++
	at := time.Now().Add(delay)
	result.RetryAt = &at
	compactRetry = time.AfterFunc(delay, Compact)
	logger.Warn("VACUUM failed; will retry", "retry_in", delay, "attempt", compactRetries, "error", result.Error)
}

// CompactAndWait is Compact for a caller that reports on the result: it returns
// only once a VACUUM pass that started after this call has finished. Compact
// alone returns at once when another caller's pass is already running (it only
// asks for a follow-up pass), which would read as "done" too early.
func CompactAndWait() CompactResult {
	Compact()
	compactMu.Lock()
	defer compactMu.Unlock()
	for compactRunning {
		compactIdle.Wait()
	}
	return compactLast
}

func runCompactOnce() CompactResult {
	logger.Info("Running VACUUM on index, context, and usage databases")
	start := time.Now()
	result := CompactResult{At: start, BeforeBytes: MainDBFilesSizeBytes()}
	var failed []string
	for _, pool := range []struct {
		name string
		db   *sql.DB
	}{{"index", IndexDB}, {"context", ContextDB}, {"usage", DB}} {
		if pool.db == nil {
			continue
		}
		if err := vacuumDB(pool.db); err != nil {
			logger.Warn("VACUUM failed", "db", pool.name, "error", err)
			failed = append(failed, pool.name+": "+err.Error())
			continue
		}
		// In WAL mode VACUUM writes the compacted database to the WAL; the file on
		// disk only shrinks once that is checkpointed. Best effort: a busy reader
		// leaves it to the periodic WAL maintenance.
		var busy, walFrames, checkpointed int
		err := pool.db.QueryRow(walCheckpointTruncateQuery).Scan(&busy, &walFrames, &checkpointed)
		if err != nil || busy != 0 || checkpointed < walFrames {
			result.CheckpointPending = true
			logger.Info("Checkpoint after VACUUM did not finish; the file shrinks once it does", "db", pool.name,
				"busy", busy, "wal_frames", walFrames, "checkpointed", checkpointed, "error", err)
		}
	}
	result.AfterBytes = MainDBFilesSizeBytes()
	result.Error = strings.Join(failed, "; ")
	logger.Info("VACUUM finished", "duration", time.Since(start), "failed", len(failed),
		"size_before", FormatFileSize(result.BeforeBytes), "size_after", FormatFileSize(result.AfterBytes))
	return result
}

// IndexFreeBytes reports how much of index.db is free pages: space a removal
// released that the file still holds until a VACUUM returns it to the disk.
// total is the file's size in pages times the page size.
func IndexFreeBytes() (free, total int64, err error) {
	conn, err := IndexReader()
	if err != nil {
		return 0, 0, err
	}
	var freePages, pages, pageSize int64
	if err := conn.QueryRow(selectFreelistCountQuery).Scan(&freePages); err != nil {
		return 0, 0, err
	}
	if err := conn.QueryRow(selectPageCountQuery).Scan(&pages); err != nil {
		return 0, 0, err
	}
	if err := conn.QueryRow(selectPageSizeQuery).Scan(&pageSize); err != nil {
		return 0, 0, err
	}
	return freePages * pageSize, pages * pageSize, nil
}
