package db

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// This file decides what a data-directory move does with a database that already sits
// at the target. The rule is: refresh it without asking only when it can be shown to
// hold nothing the current database lacks; otherwise ask.
//
// Row contents alone cannot show that. A row that exists only at the target was either
// deleted here after the copy was made (the target is merely behind) or written there
// after the two parted ways (the target has diverged), and the two look the same. So
// there are two proofs, and anything neither covers is treated as diverged:
//
//  1. Move record. Each move writes moveRecordFile into both directories. The target's
//     entry holds a copy id and a fingerprint of the file as copied; the source keeps
//     the id. A target whose file still matches its fingerprint, and whose copy id the
//     current directory knows, is exactly what this directory held at that moment, so
//     it is behind. This costs one stat and at most a few MiB of hashing, whatever the
//     file size.
//  2. Row for row. For files up to moveRowCompareMaxBytes, every row at the target must
//     exist identically in the current database, with no newer schema, extra table or
//     extra column. This covers a target that has no usable move record.

const (
	moveRecordFile = ".astcache-move.json"
	// moveTmpSuffix marks a copy still being written. A leftover one (a move that was
	// interrupted) is deleted by the next move to the same target.
	moveTmpSuffix = ".move-tmp"
	// moveBackupInfix names the file a replaced target is renamed to:
	// index.db.replaced-20260102-150405.
	moveBackupInfix = ".replaced-"
	// moveRowCompareMaxBytes caps the row-for-row check. Above it the comparison would
	// read gigabytes, so a large file with no move record is never called "behind".
	moveRowCompareMaxBytes = 256 << 20
	// moveFullHashMaxBytes: files up to this size are fingerprinted with a hash of the
	// whole file; larger ones with the size, modification time and a hash of the first
	// and last moveHashEdgeBytes.
	moveFullHashMaxBytes = 64 << 20
	moveHashEdgeBytes    = 1 << 20
	moveRecordMaxKnown   = 50
	// moveDiskMarginBytes is kept free on top of the copy size.
	moveDiskMarginBytes = 64 << 20
	moveDetailLimit     = 5

	moveCompareSourceParams  = "?_busy_timeout=15000"
	moveAttachTargetQuery    = `ATTACH DATABASE ? AS tgt`
	moveDetachTargetQuery    = `DETACH DATABASE tgt`
	moveQueryOnlyQuery       = `PRAGMA query_only = ON`
	moveUserVersionMainQuery = `PRAGMA main.user_version`
	moveUserVersionTgtQuery  = `PRAGMA tgt.user_version`
	moveTargetTablesQuery    = `SELECT name, COALESCE(sql, '') FROM tgt.sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name`
	moveSourceHasTableQuery  = `SELECT COUNT(*) FROM main.sqlite_master WHERE type = 'table' AND name = ?`
	moveTableColumnsQuery    = `SELECT name FROM pragma_table_info(?, ?)`
	moveTablePKColumnsQuery  = `SELECT name FROM pragma_table_info(?, ?) WHERE pk > 0 ORDER BY pk`
	moveCountSharedTemplate  = `SELECT COUNT(*) FROM tgt.%s AS t WHERE EXISTS (SELECT 1 FROM main.%s AS s WHERE %s)`
	moveCountRowsTemplate    = `SELECT COUNT(*) FROM tgt.%s`
	moveCountMissingTemplate = `SELECT COUNT(*) FROM (SELECT %s FROM tgt.%s EXCEPT SELECT %s FROM main.%s)`
)

// DataDirMoveConflict describes one database at the target that the move will not
// overwrite without being told to.
type DataDirMoveConflict struct {
	File string `json:"file"`
	// Reason is one sentence saying why the target could not be shown to be behind.
	Reason string `json:"reason"`
	// Details lists what differs, e.g. "context_notes: 3 of 40 rows are not in the current database".
	Details        []string  `json:"details,omitempty"`
	TargetPath     string    `json:"target_path"`
	TargetBytes    int64     `json:"target_bytes"`
	TargetModified time.Time `json:"target_modified"`
	// Rebuildable is true for index.db, whose contents can be recreated by re-indexing.
	Rebuildable bool `json:"rebuildable"`
}

// DataDirMoveBackup records where a replaced target database was moved to.
type DataDirMoveBackup struct {
	File string `json:"file"`
	Path string `json:"path"`
}

// moveRecord is the content of moveRecordFile in a data directory.
type moveRecord struct {
	// Known lists, per database file, the copy ids this directory's file is known to
	// descend from: copies made from it, and copies it was itself made from.
	Known map[string][]string `json:"known,omitempty"`
	// Files describes, per database file, the copy that last wrote it here as a move
	// target, with a fingerprint taken right after the copy.
	Files map[string]moveRecordEntry `json:"files,omitempty"`
}

type moveRecordEntry struct {
	ID        string    `json:"id"`
	At        time.Time `json:"at"`
	From      string    `json:"from"`
	Size      int64     `json:"size"`
	ModTimeNS int64     `json:"mod_time_ns"`
	SHA256    string    `json:"sha256"`
}

func readMoveRecord(dir string) moveRecord {
	var rec moveRecord
	data, err := os.ReadFile(filepath.Join(dir, moveRecordFile))
	if err == nil {
		// An unreadable record proves nothing, which only means the move asks.
		if json.Unmarshal(data, &rec) != nil {
			rec = moveRecord{}
		}
	}
	if rec.Known == nil {
		rec.Known = map[string][]string{}
	}
	if rec.Files == nil {
		rec.Files = map[string]moveRecordEntry{}
	}
	return rec
}

func writeMoveRecord(dir string, rec moveRecord) error {
	data, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(dir, moveRecordFile)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func addKnownMoveID(known []string, ids ...string) []string {
	for _, id := range ids {
		if id != "" && !slices.Contains(known, id) {
			known = append(known, id)
		}
	}
	if len(known) > moveRecordMaxKnown {
		known = known[len(known)-moveRecordMaxKnown:]
	}
	return known
}

func newMoveID() string {
	b := make([]byte, 12)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("t%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}

// fingerprintFile returns the size, modification time and content hash of path.
func fingerprintFile(path string) (size, modTimeNS int64, sum string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, "", err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return 0, 0, "", err
	}
	h := sha256.New()
	if fi.Size() <= moveFullHashMaxBytes {
		if _, err := io.Copy(h, f); err != nil {
			return 0, 0, "", err
		}
	} else {
		if _, err := io.CopyN(h, f, moveHashEdgeBytes); err != nil {
			return 0, 0, "", err
		}
		if _, err := f.Seek(-moveHashEdgeBytes, io.SeekEnd); err != nil {
			return 0, 0, "", err
		}
		if _, err := io.CopyN(h, f, moveHashEdgeBytes); err != nil {
			return 0, 0, "", err
		}
	}
	return fi.Size(), fi.ModTime().UnixNano(), hex.EncodeToString(h.Sum(nil)), nil
}

// unchangedSinceCopy reports whether the database at path is still the file the move
// record entry describes: same size, time and hash, and no write-ahead log holding
// changes that have not reached the main file.
func unchangedSinceCopy(path string, e moveRecordEntry) bool {
	if e.ID == "" || e.SHA256 == "" {
		return false
	}
	if fi, err := os.Stat(path + "-wal"); err == nil && fi.Size() > 0 {
		return false
	}
	size, mod, sum, err := fingerprintFile(path)
	return err == nil && size == e.Size && mod == e.ModTimeNS && sum == e.SHA256
}

// moveCompareResult is what compareMoveTarget found.
type moveCompareResult struct {
	// SchemaNewer is set when the target has a higher schema version, or a table or
	// column the current database lacks.
	SchemaNewer string
	// TargetRows counts rows at the target in ordinary tables; MissingRows counts those
	// with no identical row in the current database. Both stay zero unless rows was set.
	TargetRows  int64
	MissingRows int64
	// SharedKeyRows counts target rows whose primary key (or rowid) also exists in the
	// current database, whatever the rest of the row says.
	SharedKeyRows int64
	// Details has one line per table with missing rows, capped at moveDetailLimit.
	Details []string
}

func quoteIdent(name string) string {
	return `"` + strings.ReplaceAll(name, `"`, `""`) + `"`
}

// compareMoveTarget opens the current database on its own connection, sets it
// query-only so neither file can be written, attaches the target, and compares the two. Schema checks always run and are cheap.
// With rows set it also counts, per ordinary table, the target rows that have no
// identical row in the current database; virtual tables and their shadow tables are
// skipped because they are derived from ordinary tables and their layout varies.
func compareMoveTarget(sourcePath, targetPath string, rows bool) (moveCompareResult, error) {
	var res moveCompareResult
	ctx := context.Background()
	pool, err := sql.Open("sqlite3", sourcePath+moveCompareSourceParams)
	if err != nil {
		return res, err
	}
	defer pool.Close()
	conn, err := pool.Conn(ctx)
	if err != nil {
		return res, err
	}
	defer conn.Close()
	if _, err := conn.ExecContext(ctx, moveQueryOnlyQuery); err != nil {
		return res, err
	}
	if _, err := conn.ExecContext(ctx, moveAttachTargetQuery, targetPath); err != nil {
		return res, err
	}
	defer conn.ExecContext(ctx, moveDetachTargetQuery) //nolint:errcheck // best effort; the connection closes next

	var srcVersion, tgtVersion int
	if err := conn.QueryRowContext(ctx, moveUserVersionMainQuery).Scan(&srcVersion); err != nil {
		return res, err
	}
	if err := conn.QueryRowContext(ctx, moveUserVersionTgtQuery).Scan(&tgtVersion); err != nil {
		return res, err
	}
	if tgtVersion > srcVersion {
		res.SchemaNewer = fmt.Sprintf("it has schema version %d and the current database has %d", tgtVersion, srcVersion)
		return res, nil
	}

	type table struct {
		name    string
		virtual bool
	}
	var tables []table
	tr, err := conn.QueryContext(ctx, moveTargetTablesQuery)
	if err != nil {
		return res, err
	}
	for tr.Next() {
		var name, ddl string
		if err := tr.Scan(&name, &ddl); err != nil {
			tr.Close()
			return res, err
		}
		tables = append(tables, table{name, strings.HasPrefix(strings.ToUpper(strings.TrimSpace(ddl)), "CREATE VIRTUAL TABLE")})
	}
	if err := tr.Close(); err != nil {
		return res, err
	}
	var virtual []string
	for _, t := range tables {
		if t.virtual {
			virtual = append(virtual, t.name)
		}
	}
	isShadow := func(name string) bool {
		for _, v := range virtual {
			if strings.HasPrefix(name, v+"_") {
				return true
			}
		}
		return false
	}
	columns := func(query, name, schema string) ([]string, error) {
		cr, err := conn.QueryContext(ctx, query, name, schema)
		if err != nil {
			return nil, err
		}
		defer cr.Close()
		var cols []string
		for cr.Next() {
			var c string
			if err := cr.Scan(&c); err != nil {
				return nil, err
			}
			cols = append(cols, c)
		}
		return cols, cr.Err()
	}

	for _, t := range tables {
		if t.virtual || isShadow(t.name) {
			continue
		}
		q := quoteIdent(t.name)
		var srcHas int
		if err := conn.QueryRowContext(ctx, moveSourceHasTableQuery, t.name).Scan(&srcHas); err != nil {
			return res, err
		}
		if srcHas == 0 {
			var n int64
			if err := conn.QueryRowContext(ctx, fmt.Sprintf(moveCountRowsTemplate, q)).Scan(&n); err != nil {
				return res, err
			}
			if n > 0 {
				res.SchemaNewer = fmt.Sprintf("it has a table %q with %d rows that the current database does not have", t.name, n)
				return res, nil
			}
			continue
		}
		tgtCols, err := columns(moveTableColumnsQuery, t.name, "tgt")
		if err != nil {
			return res, err
		}
		srcCols, err := columns(moveTableColumnsQuery, t.name, "main")
		if err != nil {
			return res, err
		}
		for _, c := range tgtCols {
			if !slices.Contains(srcCols, c) {
				res.SchemaNewer = fmt.Sprintf("its table %q has a column %q that the current database does not have", t.name, c)
				return res, nil
			}
		}
		if !rows || len(tgtCols) == 0 {
			continue
		}
		quoted := make([]string, len(tgtCols))
		for i, c := range tgtCols {
			quoted[i] = quoteIdent(c)
		}
		list := strings.Join(quoted, ", ")
		var n, missing int64
		if err := conn.QueryRowContext(ctx, fmt.Sprintf(moveCountRowsTemplate, q)).Scan(&n); err != nil {
			return res, err
		}
		if n == 0 {
			continue
		}
		if err := conn.QueryRowContext(ctx, fmt.Sprintf(moveCountMissingTemplate, list, q, list, q)).Scan(&missing); err != nil {
			return res, err
		}
		// Same key on both sides: the primary key columns, or the rowid without one.
		pk, err := columns(moveTablePKColumnsQuery, t.name, "tgt")
		if err != nil {
			return res, err
		}
		match := "s.rowid = t.rowid"
		if len(pk) > 0 {
			conds := make([]string, len(pk))
			for i, c := range pk {
				conds[i] = fmt.Sprintf("s.%s IS t.%s", quoteIdent(c), quoteIdent(c))
			}
			match = strings.Join(conds, " AND ")
		}
		var shared int64
		if err := conn.QueryRowContext(ctx, fmt.Sprintf(moveCountSharedTemplate, q, q, match)).Scan(&shared); err != nil {
			return res, err
		}
		res.TargetRows += n
		res.MissingRows += missing
		res.SharedKeyRows += shared
		if missing > 0 && len(res.Details) < moveDetailLimit {
			res.Details = append(res.Details, fmt.Sprintf("%s: %d of %d rows are not in the current database", t.name, missing, n))
		}
	}
	return res, nil
}

// classifyMoveTarget decides whether the non-empty database at targetPath can be
// refreshed without asking. It returns a nil conflict and a short proof name when the
// target is shown to be behind the current database, and a conflict otherwise.
func classifyMoveTarget(filename, sourceDir, sourcePath, targetDir, targetPath string) (proof string, conflict *DataDirMoveConflict) {
	fi, err := os.Stat(targetPath)
	if err != nil {
		return "", &DataDirMoveConflict{File: filename, TargetPath: targetPath, Reason: fmt.Sprintf("It could not be read: %v.", err)}
	}
	c := &DataDirMoveConflict{
		File:           filename,
		TargetPath:     targetPath,
		TargetBytes:    fi.Size(),
		TargetModified: fi.ModTime(),
		Rebuildable:    filename == indexFile,
	}
	small := fi.Size() <= moveRowCompareMaxBytes

	entry := readMoveRecord(targetDir).Files[filename]
	recorded := entry.ID != "" &&
		slices.Contains(readMoveRecord(sourceDir).Known[filename], entry.ID) &&
		unchangedSinceCopy(targetPath, entry)

	if !recorded && !small {
		c.Reason = fmt.Sprintf("It is too large to compare row by row (%s), and there is no record that it was copied from the current location and left unchanged since.", FormatFileSize(fi.Size()))
		return "", c
	}

	cmp, err := compareMoveTarget(sourcePath, targetPath, small)
	if err != nil {
		c.Reason = fmt.Sprintf("It could not be compared with the current database: %v.", err)
		return "", c
	}
	if cmp.SchemaNewer != "" {
		c.Reason = "It looks newer than the current database: " + cmp.SchemaNewer + "."
		return "", c
	}
	if recorded {
		// The record says this file is an untouched earlier copy from this directory.
		// On a small file, also check the current database still knows some of it: if
		// not one of its rows has a counterpart here by key, the current database was
		// replaced or started fresh since, and the old copy may be the only one. This
		// is a backstop, not a proof: a fresh database can share a few default rows.
		if small && cmp.TargetRows > 0 && cmp.SharedKeyRows == 0 {
			c.Reason = "It is an earlier copy from the current location, but none of its rows are in the current database, which may have been started fresh since."
			c.Details = cmp.Details
			return "", c
		}
		return "move record", nil
	}
	if cmp.MissingRows == 0 {
		return "row for row", nil
	}
	c.Reason = fmt.Sprintf("%d of its %d rows are not in the current database. They were either deleted or changed here since, or written there separately; the two cannot be told apart.", cmp.MissingRows, cmp.TargetRows)
	c.Details = cmp.Details
	return "", c
}

// moveSourceBytes is the room a VACUUM INTO copy of the database at path can need:
// the main file plus its write-ahead log.
func moveSourceBytes(path string) int64 {
	var total int64
	for _, p := range []string{path, path + "-wal"} {
		if fi, err := os.Stat(p); err == nil {
			total += fi.Size()
		}
	}
	return total
}

// removeDBFile removes a database file and its SQLite side files.
func removeDBFile(path string) {
	for _, suffix := range []string{"", "-wal", "-shm", "-journal"} {
		os.Remove(path + suffix)
	}
}

// moveBackupPath returns a path next to targetPath that does not exist yet.
func moveBackupPath(targetPath, stamp string) string {
	base := targetPath + moveBackupInfix + stamp
	path := base
	for i := 2; ; i++ {
		if _, err := os.Stat(path); os.IsNotExist(err) {
			return path
		}
		path = fmt.Sprintf("%s-%d", base, i)
	}
}
