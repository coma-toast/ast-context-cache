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
	"github.com/coma-toast/ast-context-cache/internal/realtime"
)

const (
	vacuumIntoQuery   = `VACUUM INTO ?`
	databaseListQuery = `PRAGMA database_list`
)

// DataDirMoveSnapshot is a point-in-time view of a data-directory move for the dashboard.
type DataDirMoveSnapshot struct {
	Active     bool
	Done       bool
	Phase      string
	TargetDir  string
	SourceDir  string `json:"source_dir,omitempty"`
	StartedAt  time.Time
	FinishedAt time.Time
	Error      string
	// Recreated lists db filenames (index.db, context.db, usage.db) whose source file
	// was missing at move time — e.g. a USB drive that disconnected and came back with
	// the file gone. Each is started fresh and empty at the target instead of copying
	// whatever SQLite would otherwise auto-create at the dead source path.
	Recreated []string
	// Kept lists db filenames that already existed (non-empty) at the target and were
	// left as-is because there was nothing usable to copy from here: the source file
	// was missing or its pool was closed.
	Kept []string
	// Refreshed lists db filenames that already existed at the target, were shown to
	// be an older copy of the current database, and were overwritten with current data.
	Refreshed []string
	// Replaced lists db filenames that already existed at the target, could not be
	// shown to be behind, and were renamed aside before the current data was copied in.
	Replaced []DataDirMoveBackup
	// NeedsDecision is set when the move stopped before copying anything because
	// Conflicts lists target databases that may hold data the current one lacks. The
	// caller either drops the move or starts it again with MoveConflictReplace.
	NeedsDecision bool
	Conflicts     []DataDirMoveConflict
}

// On-conflict choices for DataDirMoveOptions.OnConflict.
const (
	// MoveConflictAsk stops the move and reports the conflicts. It is the default.
	MoveConflictAsk = "ask"
	// MoveConflictReplace renames each conflicting target database to a dated backup
	// next to it, then copies the current one in.
	MoveConflictReplace = "replace"
)

// DataDirMoveOptions carries the caller's choices for a move.
type DataDirMoveOptions struct {
	// OnConflict says what to do with a target database that cannot be shown to be
	// behind the current one: MoveConflictAsk (also the empty string) or
	// MoveConflictReplace. Nothing replaces a target without this being set.
	OnConflict string
}

var (
	dataDirMoveMu sync.RWMutex
	dataDirMove   DataDirMoveSnapshot
	// sourceDirAtMoveStart captures the source directory when a move begins,
	// so it can be shown to users after the move completes.
	sourceDirAtMoveStart string

	// vacuumInto copies the database behind pool into a new file at dest. Tests swap
	// it to simulate a copy that fails part-way.
	vacuumInto = func(pool *sql.DB, dest string) error {
		_, err := pool.Exec(vacuumIntoQuery, dest)
		return err
	}
)

// GetDataDirMoveSnapshot returns the current data-directory move state for the dashboard.
func GetDataDirMoveSnapshot() DataDirMoveSnapshot {
	dataDirMoveMu.RLock()
	defer dataDirMoveMu.RUnlock()
	return dataDirMove
}

func setDataDirMove(s DataDirMoveSnapshot) {
	dataDirMoveMu.Lock()
	dataDirMove = s
	dataDirMoveMu.Unlock()
	realtime.Notify(realtime.Settings)
}

// CancelDataDirMoveDecision drops a move that stopped to ask what to do with existing
// target databases. Nothing was copied or changed, so there is nothing to undo. It
// reports whether such a move was pending.
func CancelDataDirMoveDecision() bool {
	dataDirMoveMu.Lock()
	pending := dataDirMove.NeedsDecision && !dataDirMove.Active
	if pending {
		dataDirMove = DataDirMoveSnapshot{}
	}
	dataDirMoveMu.Unlock()
	if pending {
		realtime.Notify(realtime.Settings)
	}
	return pending
}

// StartDataDirMove validates target and, if valid, copies all three databases into it in
// the background via VACUUM INTO (safe while other connections keep reading and writing).
// The currently open files are left untouched; the new location takes effect on the next
// restart. A database already at the target is refreshed when it can be shown to be an
// older copy of the current one; otherwise the move stops and reports it (see
// DataDirMoveSnapshot.NeedsDecision) unless opts.OnConflict is MoveConflictReplace.
// Returns started=false and a reason if a move is already running or target is invalid.
func StartDataDirMove(target string, opts DataDirMoveOptions) (started bool, errMsg string) {
	// Capture the source directory before claiming the move, so we can show users
	// where the old files still reside after the move completes.
	// This is where the pools are open, which after an earlier move that has not been
	// restarted into is no longer what cacheDir() reports.
	sourceDir := openDataDir()

	// Claim Active atomically before any validation: StartDataDirMove used to
	// check-then-act (read Active, validate, then set Active), so two
	// near-simultaneous calls could both pass the check and both launch
	// runDataDirMove writing the same target concurrently.
	if !tryClaimDataDirMove() {
		return false, "a data directory move is already in progress"
	}
	fail := func(msg string) (bool, string) {
		setDataDirMove(DataDirMoveSnapshot{})
		return false, msg
	}

	switch opts.OnConflict {
	case "":
		opts.OnConflict = MoveConflictAsk
	case MoveConflictAsk, MoveConflictReplace:
	default:
		return fail(fmt.Sprintf("on_conflict must be %q or %q", MoveConflictAsk, MoveConflictReplace))
	}

	target = strings.TrimSpace(target)
	if target == "" {
		return fail("target directory is required")
	}
	if !filepath.IsAbs(target) {
		return fail("target directory must be an absolute path")
	}
	target = filepath.Clean(target)
	if sameDir(target, sourceDir) {
		return fail("target directory is already the current data directory")
	}
	if err := os.MkdirAll(target, 0o755); err != nil {
		return fail(fmt.Sprintf("cannot create target directory: %v", err))
	}
	probe := filepath.Join(target, ".dragonfly-write-test")
	if err := os.WriteFile(probe, []byte("ok"), 0o644); err != nil {
		return fail(fmt.Sprintf("target directory is not writable: %v", err))
	}
	os.Remove(probe)

	setDataDirMove(DataDirMoveSnapshot{Active: true, TargetDir: target, StartedAt: time.Now(), Phase: "starting"})
	sourceDirAtMoveStart = sourceDir
	go runDataDirMove(target, opts)
	return true, ""
}

// tryClaimDataDirMove atomically checks whether a move is in progress and, if
// not, marks one as active. Reports whether the caller now owns the move —
// callers that return false must not proceed.
func tryClaimDataDirMove() bool {
	dataDirMoveMu.Lock()
	defer dataDirMoveMu.Unlock()
	if dataDirMove.Active {
		return false
	}
	dataDirMove = DataDirMoveSnapshot{Active: true}
	return true
}

// poolFilePath returns the file a pool has open, or fallback when the pool is closed
// or will not say. The path functions (indexDBPath and friends) follow the location
// override file, which a finished move has already pointed at its target, so until the
// restart they name the new location while the pools still serve the old one.
func poolFilePath(pool *sql.DB, fallback string) string {
	if pool == nil {
		return fallback
	}
	rows, err := pool.Query(databaseListQuery)
	if err != nil {
		return fallback
	}
	defer rows.Close()
	for rows.Next() {
		var seq int
		var name, file string
		if rows.Scan(&seq, &name, &file) == nil && name == "main" && file != "" {
			return file
		}
	}
	return fallback
}

// openDataDir is the directory the open pools read and write.
func openDataDir() string {
	for _, pool := range []*sql.DB{DB, ContextDB, IndexDB} {
		if p := poolFilePath(pool, ""); p != "" {
			return filepath.Dir(p)
		}
	}
	return cacheDir()
}

// sameDir reports whether two paths name the same directory, following symlinks.
func sameDir(a, b string) bool {
	if ra, err := filepath.EvalSymlinks(a); err == nil {
		a = ra
	}
	if rb, err := filepath.EvalSymlinks(b); err == nil {
		b = rb
	}
	return filepath.Clean(a) == filepath.Clean(b)
}

// What a move does with one database file.
const (
	moveActionCopy     = "copy"     // nothing at the target: copy
	moveActionRecreate = "recreate" // nothing at the target and nothing to copy: start empty
	moveActionKeep     = "keep"     // data at the target and nothing to copy: leave it
	moveActionRefresh  = "refresh"  // target is an older copy: overwrite
	moveActionReplace  = "replace"  // target may hold other data: back up, then copy
)

type moveFilePlan struct {
	pool       *sql.DB
	filename   string
	sourcePath string
	destPath   string
	action     string
	statErr    error
	conflict   *DataDirMoveConflict
}

func setDataDirMovePhase(phase string) {
	snap := GetDataDirMoveSnapshot()
	snap.Phase = phase
	setDataDirMove(snap)
}

func runDataDirMove(target string, opts DataDirMoveOptions) {
	sourceDir := sourceDirAtMoveStart
	plans := []*moveFilePlan{
		{pool: IndexDB, filename: indexFile, sourcePath: poolFilePath(IndexDB, indexDBPath())},
		{pool: ContextDB, filename: contextFile, sourcePath: poolFilePath(ContextDB, contextDBPath())},
		{pool: DB, filename: usageFile, sourcePath: poolFilePath(DB, usageDBPath())},
	}

	// Step 1: decide what to do with each file. Nothing at the target is written,
	// renamed or removed until every file has a plan the caller has agreed to.
	var conflicts []DataDirMoveConflict
	var needBytes int64
	for _, p := range plans {
		setDataDirMovePhase("checking " + p.filename)
		p.destPath = filepath.Join(target, p.filename)
		fi, err := os.Stat(p.destPath)
		targetHasData := err == nil && fi.Size() > 0
		// Nothing usable to copy from — either the pool itself isn't open (e.g. the
		// WAL-maintenance quiesce nil'd IndexDB and couldn't reopen it because the
		// drive holding it went missing), or the source file is gone even though the
		// pool handle is still open (the drive disconnected and came back empty, or
		// was swapped for a different one at the same path). In the latter case a
		// VACUUM INTO would have SQLite silently (re)create an empty database at
		// sourcePath first and copy that, losing whatever was there without saying so.
		_, p.statErr = os.Stat(p.sourcePath)
		sourceOK := p.pool != nil && p.statErr == nil
		switch {
		case !targetHasData && sourceOK:
			p.action = moveActionCopy
		case !targetHasData:
			p.action = moveActionRecreate
		case !sourceOK:
			// The target's copy is the only one there is.
			p.action = moveActionKeep
		default:
			proof, conflict := classifyMoveTarget(p.filename, sourceDir, p.sourcePath, target, p.destPath)
			if conflict == nil {
				p.action = moveActionRefresh
				logger.Info("Data dir move found an older copy at target, will refresh it", "file", p.filename, "path", p.destPath, "shown_by", proof)
			} else {
				p.action = moveActionReplace
				p.conflict = conflict
				conflicts = append(conflicts, *conflict)
			}
		}
		if p.action == moveActionCopy || p.action == moveActionRefresh || p.action == moveActionReplace {
			needBytes += moveSourceBytes(p.sourcePath)
		}
	}

	if len(conflicts) > 0 && opts.OnConflict != MoveConflictReplace {
		logger.Warn("Data dir move stopped, target holds databases that may have data the current ones lack", "target", target, "files", len(conflicts))
		snap := GetDataDirMoveSnapshot()
		snap.Active = false
		snap.Phase = "needs_decision"
		snap.NeedsDecision = true
		snap.Conflicts = conflicts
		snap.SourceDir = sourceDir
		snap.FinishedAt = time.Now()
		setDataDirMove(snap)
		return
	}

	// Step 2: make sure the copies fit. Each copy is written next to the file it will
	// replace, so the old file and the new one exist together until the swap. A
	// replaced file is kept as a backup by renaming it, which takes no extra room but
	// does not give any back either. A failed measurement does not block the move.
	if needBytes > 0 {
		diskMu.Lock()
		freeFn := freeBytesFunc
		diskMu.Unlock()
		if free, err := freeFn(target); err == nil && free < uint64(needBytes)+moveDiskMarginBytes {
			finishDataDirMove(errs.New(fmt.Sprintf("not enough free space at the target: the copy needs about %s and %s is free. Nothing was changed.",
				FormatFileSize(needBytes+moveDiskMarginBytes), FormatFileSize(int64(free))), "target", target))
			return
		}
	}

	// Step 3: copy every file to a temporary name. If any copy fails, the temporary
	// files are removed and the target is exactly as it was.
	cleanupTmp := func() {
		for _, p := range plans {
			removeDBFile(p.destPath + moveTmpSuffix)
		}
	}
	for _, p := range plans {
		if p.action != moveActionCopy && p.action != moveActionRefresh && p.action != moveActionReplace {
			continue
		}
		setDataDirMovePhase("copying " + p.filename)
		tmp := p.destPath + moveTmpSuffix
		// VACUUM INTO refuses an existing file; one can be left by an interrupted move.
		removeDBFile(tmp)
		if err := vacuumInto(p.pool, tmp); err != nil {
			cleanupTmp()
			finishDataDirMove(errs.WrapMessage("copying "+p.filename+" failed; nothing at the target was changed", err, "path", p.destPath))
			return
		}
	}

	// Step 4: put the copies in place.
	setDataDirMovePhase("finalizing")
	stamp := time.Now().Format("20060102-150405")
	moveID := newMoveID()
	now := time.Now()
	sourceRec, targetRec := readMoveRecord(sourceDir), readMoveRecord(target)
	var recreated, kept, refreshed []string
	var replaced []DataDirMoveBackup
	for _, p := range plans {
		tmp := p.destPath + moveTmpSuffix
		switch p.action {
		case moveActionKeep:
			logger.Info("Data dir move keeping existing database at target, nothing to copy from the current location", "file", p.filename, "path", p.destPath, "pool_open", p.pool != nil, "stat_error", p.statErr)
			kept = append(kept, p.filename)
			continue
		case moveActionRecreate:
			// A zero-byte leftover (e.g. from a previously interrupted move) isn't
			// worth keeping — clear it so the fresh database starts clean.
			os.Remove(p.destPath)
			if err := createEmptyDB(p.destPath); err != nil {
				cleanupTmp()
				finishDataDirMove(errs.WrapMessage("copying "+p.filename+": source unavailable and could not create a fresh database", err, "path", p.destPath))
				return
			}
			logger.Warn("Data dir move source unavailable, created a fresh empty database at target instead of copying", "file", p.filename, "pool_open", p.pool != nil, "stat_error", p.statErr, "path", p.destPath)
			recreated = append(recreated, p.filename)
			// A fresh database descends from no earlier copy.
			delete(targetRec.Files, p.filename)
			delete(targetRec.Known, p.filename)
			continue
		case moveActionReplace:
			backup := moveBackupPath(p.destPath, stamp)
			if err := os.Rename(p.destPath, backup); err != nil {
				cleanupTmp()
				finishDataDirMove(errs.WrapMessage("backing up "+p.filename+" at the target failed", err, "path", p.destPath, "backup", backup))
				return
			}
			// Keep the write-ahead log with its database so the backup opens complete.
			for _, suffix := range []string{"-wal", "-shm"} {
				if _, err := os.Stat(p.destPath + suffix); err == nil {
					os.Rename(p.destPath+suffix, backup+suffix)
				}
			}
			if err := os.Rename(tmp, p.destPath); err != nil {
				// Put the original back so the target is not left without this file.
				os.Rename(backup, p.destPath)
				for _, suffix := range []string{"-wal", "-shm"} {
					os.Rename(backup+suffix, p.destPath+suffix)
				}
				cleanupTmp()
				finishDataDirMove(errs.WrapMessage("replacing "+p.filename+" at the target failed; the original was put back", err, "path", p.destPath))
				return
			}
			logger.Info("Data dir move backed up and replaced existing database at target", "file", p.filename, "path", p.destPath, "backup", backup)
			replaced = append(replaced, DataDirMoveBackup{File: p.filename, Path: backup})
		default: // copy, refresh
			// Side files of the old database must not sit next to the new one; a
			// zero-byte leftover has none and the rename replaces it.
			os.Remove(p.destPath + "-wal")
			os.Remove(p.destPath + "-shm")
			if err := os.Rename(tmp, p.destPath); err != nil {
				cleanupTmp()
				finishDataDirMove(errs.WrapMessage("putting "+p.filename+" in place at the target failed", err, "path", p.destPath))
				return
			}
			if p.action == moveActionRefresh {
				refreshed = append(refreshed, p.filename)
			}
		}

		// Record the copy on both sides so a later move from here can tell this file
		// is an untouched older copy and refresh it without asking.
		entry := moveRecordEntry{ID: moveID, At: now, From: sourceDir}
		var err error
		if entry.Size, entry.ModTimeNS, entry.SHA256, err = fingerprintFile(p.destPath); err != nil {
			logger.Warn("Data dir move could not fingerprint the copy, a later move to this target will ask before refreshing it", "file", p.filename, "error", err)
			delete(targetRec.Files, p.filename)
			continue
		}
		targetRec.Files[p.filename] = entry
		sourceRec.Known[p.filename] = addKnownMoveID(sourceRec.Known[p.filename], moveID)
		targetRec.Known[p.filename] = addKnownMoveID(nil, sourceRec.Known[p.filename]...)
	}
	// The record is only an aid for later moves; failing to write it costs a prompt.
	if err := writeMoveRecord(target, targetRec); err != nil {
		logger.Warn("Data dir move could not write the move record at the target", "error", err, "target", target)
	} else if err := writeMoveRecord(sourceDir, sourceRec); err != nil {
		logger.Warn("Data dir move could not write the move record at the current location", "error", err, "dir", sourceDir)
	}

	if err := os.WriteFile(locationOverridePath(), []byte(target+"\n"), 0o644); err != nil {
		finishDataDirMove(errs.WrapMessage("finalizing: failed to write location override file", err, "path", locationOverridePath()))
		return
	}

	backups := make([]string, len(replaced))
	for i, b := range replaced {
		backups[i] = b.Path
	}
	logger.Info("Data dir move finished, restart to use it", "target", target, "recreated", joinOrNone(recreated), "kept_existing", joinOrNone(kept), "refreshed", joinOrNone(refreshed), "replaced_backups", joinOrNone(backups))
	snap := GetDataDirMoveSnapshot()
	snap.Active = false
	snap.Done = true
	snap.Phase = "done"
	snap.FinishedAt = time.Now()
	snap.SourceDir = sourceDir
	snap.Recreated = recreated
	snap.Kept = kept
	snap.Refreshed = refreshed
	snap.Replaced = replaced
	setDataDirMove(snap)

	// A restart drops in-flight MCP streams and the dashboard connection (see
	// RestartProcess's doc comment) — require an explicit follow-up action (the
	// dashboard's "Restart now" button, wired to RestartProcess directly) rather than
	// triggering it automatically here.
}

func joinOrNone(items []string) string {
	if len(items) == 0 {
		return "none"
	}
	return strings.Join(items, ", ")
}

// createEmptyDB opens (creating if needed) a fresh SQLite database file at path and
// closes it immediately — used when a move's source file is missing and there is
// nothing to copy.
func createEmptyDB(path string) error {
	conn, err := sql.Open("sqlite3", path)
	if err != nil {
		return err
	}
	defer conn.Close()
	return conn.Ping()
}

func finishDataDirMove(err error) {
	logger.Warn("Data dir move failed", "error", err)
	snap := GetDataDirMoveSnapshot()
	snap.Active = false
	snap.Done = false
	snap.Phase = "error"
	snap.Error = err.Error()
	snap.FinishedAt = time.Now()
	setDataDirMove(snap)
}
