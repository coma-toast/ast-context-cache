// Package purge removes a project's data from the local caches and sweeps for
// projects whose directory has been deleted from disk.
//
// There are two removals. IndexOnly drops what can be rebuilt from the files on
// disk (symbols, edges, vectors, indexed-file rows, summaries, pending embed
// work, the watcher) and keeps everything an agent saved. It is what a project
// going dormant, a missing folder and the Prune / Spaces Refresh actions use.
// ProjectData is the full delete: the index plus notes, structured memory,
// context functions, handoffs and usage history. Only an explicit human action in
// the dashboard reaches it. See docs/adr/0001.
//
// WTG spaces are created and thrown away constantly, so without the sweep the
// index accumulates rows for checkouts that no longer exist.
package purge

import (
	"database/sql"
	"fmt"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/cache"
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/embedqueue"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/projectmeta"
	"github.com/coma-toast/ast-context-cache/internal/search"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

const (
	deleteProjectQueriesQuery      = "DELETE FROM queries WHERE project_path = ?"
	deleteProjectMemoryAccessQuery = "DELETE FROM memory_access WHERE project_path = ?"
	deleteSessionsUnderPathQuery   = "DELETE FROM sessions WHERE file_path LIKE ?"
	selectSymbolCountsQuery        = `SELECT (SELECT count(*) FROM symbols WHERE project_path = ?), (SELECT count(*) FROM symbols)`
	countProjectRowsQueryTemplate  = "SELECT count(*) FROM %s WHERE project_path = ?"
	// A chunk is one statement inside the purge's single transaction, so the
	// progress the dashboard shows moves while a large project is removed.
	deleteProjectChunkQueryTemplate = "DELETE FROM %[1]s WHERE rowid IN (SELECT rowid FROM %[1]s WHERE project_path = ? LIMIT ?)"
	selectFreePagesQuery            = "PRAGMA freelist_count"
	selectPageSizeQuery             = "PRAGMA page_size"
	selectNoteRefsQuery             = `SELECT ref FROM context_notes WHERE project_path = ? AND ref != ''`
	selectMemoryRefsQuery           = `SELECT ref FROM structured_memory WHERE project_path = ? AND ref != ''`
	deleteRefVectorQuery            = `DELETE FROM vectors WHERE doc_type = ? AND source_file = ?`
	deleteNoteFTSQuery              = `DELETE FROM context_notes_fts WHERE ref = ?`
	deleteProjectNotesQuery         = `DELETE FROM context_notes WHERE project_path = ?`
	// Revision bodies have no project_path of their own, so they are keyed by the
	// note refs collected for the purge — the same order that clears the FTS mirrors.
	deleteNoteRevisionsQuery = `DELETE FROM context_note_revisions WHERE ref = ?`
	// Context functions carry project_path directly, so they purge in one statement —
	// an unscoped function is shared and survives.
	deleteProjectFnsQuery            = `DELETE FROM context_fns WHERE project_path = ?`
	deleteMemoryFTSQuery             = `DELETE FROM structured_memory_fts WHERE ref = ?`
	deleteProjectMemoryQuery         = `DELETE FROM structured_memory WHERE project_path = ?`
	deleteProjectKVRepairEventsQuery = `DELETE FROM kv_repair_events WHERE project_path = ?`
	deleteFromQueryPrefix            = "DELETE FROM "
	whereProjectPathQuerySuffix      = " WHERE project_path = ?"
	// Handoff rows go whole-tree for trees rooted in the project, plus any handoff or child row
	// that names the project itself. Dependents are deleted before the rows the subqueries read.
	projectTreeIDsSubquery           = `(SELECT tree_id FROM handoff_trees WHERE project_path = ?)`
	whereProjectTreeQuerySuffix      = ` WHERE tree_id IN ` + projectTreeIDsSubquery
	whereProjectOrTreeQuerySuffix    = ` WHERE project_path = ? OR tree_id IN ` + projectTreeIDsSubquery
	deleteProjectSnapshotItemsQuery  = `DELETE FROM handoff_snapshot_items WHERE handoff_ref IN (SELECT ref FROM handoffs` + whereProjectOrTreeQuerySuffix + `)`
	deleteProjectHandoffResultsQuery = `DELETE FROM handoff_results WHERE child_session_id IN (SELECT child_session_id FROM handoff_children` + whereProjectOrTreeQuerySuffix + `)`
	deleteProjectHandoffTreesQuery   = `DELETE FROM handoff_trees WHERE project_path = ?`
)

// indexTable is one index.db table cleared for a project, in delete order.
type indexTable struct {
	name, phase string
	// chunked tables have an index on project_path, so deleting a slice at a time
	// costs no extra scan. The others are cleared in one statement.
	chunked bool
}

// indexTables are cleared before symbols. They carry no FTS triggers.
var indexTables = []indexTable{
	{"edges", PhaseEdges, true},
	{"vectors", PhaseVectors, true},
	{"indexed_files", PhaseFiles, false},
	{"summaries", PhaseSummaries, false},
	{"embed_pending", PhasePending, true},
}

// deleteChunkRows is how many rows one chunk removes. A var so tests can shrink it.
var deleteChunkRows = 10000

var (
	handoffTreeKeyedTables = []string{"scratchpad_entries", "handoff_claims", "handoff_claim_queue", "handoff_claim_grants"}
	handoffProjectTables   = []string{"handoff_children", "handoffs"}
)

// IndexOnly drops projectPath's index and nothing else: symbols, edges, vectors,
// indexed-file rows, summaries, pending embed work and the watcher. Notes,
// structured memory, context functions, handoffs, usage history, pins, retention
// and project links are kept, and no delete tombstone is written, so the next
// tool call on the path rebuilds the index through the normal first-index path.
//
// The removal is listed in Removals while it runs and afterwards; opts say why it
// is happening and never change what is removed.
func IndexOnly(projectPath string, opts ...Option) error {
	projectPath = watcher.NormalizeProjectPath(projectPath)
	if projectPath == "" {
		dropJob(opts)
		return errs.NewCode(errs.CodeInvalidInput, "project_path required")
	}
	return runRemoval(projectPath, ScopeIndex, opts, func(p *progress) error { return indexOnly(projectPath, p) })
}

func indexOnly(projectPath string, p *progress) error {
	// Stop the watcher and pending embeds first, or the next file event or queued
	// job repopulates the rows deleted below.
	watcher.DeleteWatcher(projectPath)
	embedqueue.RemoveProject(projectPath)
	if err := deleteIndexData(projectPath, contextRefs{}, p); err != nil {
		return errs.WrapMessage("failed to drop index data", err, "project_path", projectPath)
	}
	// RemoveProject marks the project cancelled for embeds; clear the mark so the
	// re-index that follows the next tool call is not ignored.
	embedqueue.UnmarkProjectCancelled(projectPath)
	cache.Candidates.ClearProject(projectPath)
	search.Cache.DeleteByProject(projectPath)
	return nil
}

// ProjectData is the full delete. It removes all indexed and remembered data for
// projectPath: symbols, edges, vectors, indexed files, summaries, query history,
// context sessions, stored notes, structured memory, context functions, handoff
// trees and the project's retention and activity record.
//
// Nothing here is recoverable from the project directory alone. Only an explicit
// human action in the dashboard may call it; automatic paths (the deleted-project
// sweep, dormancy, Prune, Spaces Refresh) use IndexOnly.
//
// Like IndexOnly, the removal is listed in Removals; opts only describe it.
func ProjectData(projectPath string, opts ...Option) error {
	projectPath = watcher.NormalizeProjectPath(projectPath)
	if projectPath == "" {
		dropJob(opts)
		return errs.NewCode(errs.CodeInvalidInput, "project_path required")
	}
	return runRemoval(projectPath, ScopeEverything, opts, func(p *progress) error { return projectData(projectPath, p) })
}

// dropJob takes a queued job off the list when its removal is refused up front.
func dropJob(opts []Option) {
	var o removalOpts
	for _, opt := range opts {
		opt(&o)
	}
	o.job.Drop()
}

func projectData(projectPath string, p *progress) error {
	embedqueue.RemoveProject(projectPath)

	// Stop any active watcher immediately — otherwise the next file-save event under
	// this directory silently repopulates the index we're about to wipe below, with
	// no explicit tool call involved. Un-pin too, since a still-pinned deleted project
	// gets auto-watched (and thus re-indexed) again the next time ast-mcp starts.
	watcher.DeleteWatcher(projectPath)
	db.TogglePinnedProject(projectPath, false)
	// Tombstone the path so passive filesystem discovery (DiscoverPaths, run at every
	// ast-mcp startup) doesn't re-surface it in the dashboard's project list either.
	// Only an explicit tool call against this exact path should bring it back.
	projectmeta.MarkDeleted(projectPath)
	// Drop parent/child monorepo-container links involving this path — otherwise a
	// stale row survives the delete and, since validateLink refuses to link a parent
	// that's "already linked under another container", can block a legitimate new
	// link from ever being created at this path again.
	projectlinks.RemoveLinksForPath(projectPath)

	refs, err := collectContextRefs(projectPath)
	if err != nil {
		return errs.WrapMessage("failed to list notes and memory", err, "project_path", projectPath)
	}
	if err := deleteIndexData(projectPath, refs, p); err != nil {
		return errs.WrapMessage("failed to purge index data", err, "project_path", projectPath)
	}
	refs.dropCachedVectors()
	p.phase(PhaseSaved)

	if db.DB != nil {
		db.DB.Exec(deleteProjectQueriesQuery, projectPath)
		db.DB.Exec(deleteProjectMemoryAccessQuery, projectPath)
		// sessions has no project_path column (it tracks get_context_capsule dedup by
		// session_id, not by project), so scope by the file_path prefix instead.
		db.DB.Exec(deleteSessionsUnderPathQuery, projectPath+"/%")
	}
	purgeContextData(projectPath, refs)
	db.DeleteProjectLifecycle(projectPath)

	cache.Candidates.ClearProject(projectPath)
	search.Cache.DeleteByProject(projectPath)
	logger.Info("Deleted all indexed data and memory for project", "project_path", projectPath)
	return nil
}

// afterSymbolDelete, when set by tests, runs inside deleteIndexData's transaction
// right after the project's symbols are deleted; a non-nil error aborts the purge.
var afterSymbolDelete func() error

// deleteIndexData removes projectPath's rows from index.db in one write
// transaction on the index writer. The symbol FTS indexes are therefore either
// fully updated or untouched: a failed statement rolls everything back, and a WAL
// quiesce can't land part-way through, because it flushes the index writer (and
// so waits for this transaction) before closing the pool.
//
// The project's note and memory vectors go in the same transaction, because they
// are keyed by ref rather than project_path and the notes themselves are deleted
// from context.db afterwards, when index writes may already be quiesced. If the
// transaction fails, ProjectData stops before touching context.db and the
// project's symbols are still indexed, so the deleted-project sweep retries it.
//
// Progress goes to p as the transaction proceeds: the row total is counted first,
// then the large tables are deleted a chunk at a time. The chunks are statements
// inside the same transaction, so it is still all or nothing and holds the write
// lock exactly as long as one statement per table did.
func deleteIndexData(projectPath string, refs contextRefs, p *progress) error {
	// The index refuses writes while it is quiesced for maintenance, which a large
	// delete brings on by itself: the WAL it leaves behind gets checkpointed. A
	// refused write changed nothing, so wait for the index and try again; a sweep
	// would otherwise drop its first project and fail every one after it.
	deadline := time.Now().Add(maintenanceWait)
	for {
		err := deleteIndexDataOnce(projectPath, refs, p)
		if !db.IsIndexQuiesced(err) || time.Now().After(deadline) {
			return err
		}
		p.phase(PhaseMaintenance)
		time.Sleep(maintenancePoll)
	}
}

// How long a removal waits for index maintenance to end, and how often it
// looks. Vars so tests can shorten them.
var (
	maintenanceWait = 5 * time.Minute
	maintenancePoll = 500 * time.Millisecond
)

func deleteIndexDataOnce(projectPath string, refs contextRefs, p *progress) error {
	return db.IndexWrite(func(tx *sql.Tx) error {
		p.phase(PhaseCounting)
		freeBefore := freePages(tx)
		var projectSymbols, totalSymbols int
		if err := tx.QueryRow(selectSymbolCountsQuery, projectPath).Scan(&projectSymbols, &totalSymbols); err != nil {
			return errs.WrapMessage("failed to count symbols", err)
		}
		rows := int64(projectSymbols)
		for _, table := range indexTables {
			var n int64
			if err := tx.QueryRow(fmt.Sprintf(countProjectRowsQueryTemplate, table.name), projectPath).Scan(&n); err != nil {
				return errs.WrapMessage("failed to count table rows", err, "table", table.name)
			}
			rows += n
		}
		p.total(rows)

		for _, table := range indexTables {
			p.phase(table.phase)
			if err := deleteProjectRows(tx, table.name, table.chunked, projectPath, p); err != nil {
				return err
			}
		}
		if err := refs.deleteVectors(tx); err != nil {
			return err
		}
		p.phase(PhaseSymbols)
		deleteSymbols := func() error {
			if err := deleteProjectRows(tx, "symbols", true, projectPath, p); err != nil {
				return err
			}
			if afterSymbolDelete != nil {
				return afterSymbolDelete()
			}
			return nil
		}
		// A full FTS rebuild re-tokenizes every remaining symbol, while the delete
		// triggers only touch this project's rows, so the rebuild only pays off when
		// this project is most of the index. A deleted worktree is usually a few
		// thousand symbols out of hundreds of thousands.
		var err error
		if projectSymbols*2 > totalSymbols {
			err = db.WithoutFTSTriggers(tx, func() error {
				if err := deleteSymbols(); err != nil {
					return err
				}
				p.phase(PhaseSearchIndex)
				return nil
			})
		} else {
			err = deleteSymbols()
		}
		if err != nil {
			return err
		}
		if freeBefore >= 0 {
			if freeAfter := freePages(tx); freeAfter >= freeBefore {
				p.freed((freeAfter - freeBefore) * pageSize(tx))
			}
		}
		// Returning commits, which on a large delete takes a while by itself.
		p.phase(PhaseCommitting)
		return nil
	})
}

// deleteProjectRows removes projectPath's rows from table and reports how many.
func deleteProjectRows(tx *sql.Tx, table string, chunked bool, projectPath string, p *progress) error {
	if !chunked {
		res, err := tx.Exec(deleteFromQueryPrefix+table+whereProjectPathQuerySuffix, projectPath)
		if err != nil {
			return errs.WrapMessage("failed to delete table rows", err, "table", table)
		}
		n, _ := res.RowsAffected()
		p.removed(n)
		return nil
	}
	query := fmt.Sprintf(deleteProjectChunkQueryTemplate, table)
	for {
		res, err := tx.Exec(query, projectPath, deleteChunkRows)
		if err != nil {
			return errs.WrapMessage("failed to delete table rows", err, "table", table)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return errs.WrapMessage("failed to count deleted rows", err, "table", table)
		}
		p.removed(n)
		if n < int64(deleteChunkRows) {
			return nil
		}
	}
}

// freePages is the database's free-page count as this transaction sees it, or -1.
func freePages(tx *sql.Tx) int64 {
	var n int64
	if err := tx.QueryRow(selectFreePagesQuery).Scan(&n); err != nil {
		return -1
	}
	return n
}

func pageSize(tx *sql.Tx) int64 {
	var n int64
	if err := tx.QueryRow(selectPageSizeQuery).Scan(&n); err != nil {
		return 0
	}
	return n
}

// contextRefs are the refs of a project's stored notes and structured memory.
// Their vectors live in index.db under doc_type note/memory with source_file
// "note:<ref>" / "mem:<ref>", and project_path set to the session ID.
type contextRefs struct {
	notes, memories []string
}

func collectContextRefs(projectPath string) (contextRefs, error) {
	var refs contextRefs
	if db.ContextDB == nil {
		return refs, nil
	}
	var err error
	if refs.notes, err = queryRefs(selectNoteRefsQuery, projectPath); err != nil {
		return refs, errs.WrapMessage("failed to query context notes", err)
	}
	if refs.memories, err = queryRefs(selectMemoryRefsQuery, projectPath); err != nil {
		return refs, errs.WrapMessage("failed to query structured memory", err)
	}
	return refs, nil
}

func (r contextRefs) noteKeys() []string   { return prefixed("note:", r.notes) }
func (r contextRefs) memoryKeys() []string { return prefixed("mem:", r.memories) }

func (r contextRefs) deleteVectors(tx *sql.Tx) error {
	del := func(docType string, keys []string) error {
		for _, key := range keys {
			if _, err := tx.Exec(deleteRefVectorQuery, docType, key); err != nil {
				return errs.WrapMessage("failed to delete vector", err, "doc_type", docType, "source_file", key)
			}
		}
		return nil
	}
	if err := del("note", r.noteKeys()); err != nil {
		return err
	}
	return del("memory", r.memoryKeys())
}

func (r contextRefs) dropCachedVectors() {
	search.Cache.DeleteBySourceFiles("note", r.noteKeys())
	search.Cache.DeleteBySourceFiles("memory", r.memoryKeys())
}

// purgeContextData removes stored notes, structured memory, and handoff trees for the project.
// Both carry standalone FTS mirrors keyed by ref rather than by project_path, so
// they are cleaned up by the refs collected at the start of the purge. Their
// vectors were already deleted with the rest of the index data.
func purgeContextData(projectPath string, refs contextRefs) {
	if db.ContextDB == nil {
		return
	}
	for _, ref := range refs.notes {
		db.ContextDB.Exec(deleteNoteFTSQuery, ref)
		db.ContextDB.Exec(deleteNoteRevisionsQuery, ref)
	}
	db.ContextDB.Exec(deleteProjectNotesQuery, projectPath)

	for _, ref := range refs.memories {
		db.ContextDB.Exec(deleteMemoryFTSQuery, ref)
	}
	db.ContextDB.Exec(deleteProjectMemoryQuery, projectPath)

	db.ContextDB.Exec(deleteProjectFnsQuery, projectPath)

	db.ContextDB.Exec(deleteProjectKVRepairEventsQuery, projectPath)

	if err := db.HandoffTx(func(tx *sql.Tx) error { return deleteHandoffData(tx, projectPath) }); err != nil {
		logger.Warn("Failed to purge handoff trees for project", "project_path", projectPath, "error", err)
	}
}

// deleteHandoffData removes the project's handoff trees in one handoff write transaction, so a
// tree is either gone or intact. The child sessions' notes and memory carry project_path and
// were deleted above with the rest of the project's notes.
func deleteHandoffData(tx *sql.Tx, projectPath string) error {
	for _, q := range []string{deleteProjectSnapshotItemsQuery, deleteProjectHandoffResultsQuery} {
		if _, err := tx.Exec(q, projectPath, projectPath); err != nil {
			return errs.WrapMessage("failed to delete handoff rows", err)
		}
	}
	for _, table := range handoffTreeKeyedTables {
		if _, err := tx.Exec(deleteFromQueryPrefix+table+whereProjectTreeQuerySuffix, projectPath); err != nil {
			return errs.WrapMessage("failed to delete handoff rows", err, "table", table)
		}
	}
	for _, table := range handoffProjectTables {
		if _, err := tx.Exec(deleteFromQueryPrefix+table+whereProjectOrTreeQuerySuffix, projectPath, projectPath); err != nil {
			return errs.WrapMessage("failed to delete handoff rows", err, "table", table)
		}
	}
	if _, err := tx.Exec(deleteProjectHandoffTreesQuery, projectPath); err != nil {
		return errs.WrapMessage("failed to delete handoff trees", err)
	}
	return nil
}

func queryRefs(query, projectPath string) ([]string, error) {
	rows, err := db.ContextDB.Query(query, projectPath)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var ref string
		if err := rows.Scan(&ref); err != nil {
			return nil, err
		}
		out = append(out, ref)
	}
	return out, rows.Err()
}

func prefixed(prefix string, refs []string) []string {
	out := make([]string, len(refs))
	for i, ref := range refs {
		out[i] = prefix + ref
	}
	return out
}
