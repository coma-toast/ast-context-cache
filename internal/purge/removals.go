package purge

import (
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// Why an index was removed. The dashboard turns these into words.
const (
	ReasonDormant       = "went_dormant"
	ReasonDeleted       = "deleted"
	ReasonReset         = "reset"
	ReasonFolderMissing = "folder_missing"
	ReasonPrune         = "prune"
	ReasonSpaceRoot     = "space_root"
	ReasonOther         = "other"
)

// What a removal takes: the index alone (IndexOnly) or everything (ProjectData).
const (
	ScopeIndex      = "index"
	ScopeEverything = "everything"
)

// Where a removal is in its life.
const (
	StateQueued  = "queued"
	StateRunning = "running"
	StateDone    = "done"
	StateError   = "error"
)

// The step a running removal is on.
const (
	PhaseStopping = "stopping_watcher"
	// PhaseMaintenance: the index is quiesced for a WAL checkpoint or a VACUUM,
	// and the removal waits for it to come back instead of failing.
	PhaseMaintenance = "waiting_for_maintenance"
	PhaseCounting    = "counting"
	PhaseEdges       = "removing_edges"
	PhaseVectors     = "removing_vectors"
	PhaseFiles       = "removing_files"
	PhaseSummaries   = "removing_summaries"
	PhasePending     = "removing_pending_embeds"
	PhaseSymbols     = "removing_symbols"
	PhaseSearchIndex = "rebuilding_search_index"
	PhaseCommitting  = "committing"
	PhaseSaved       = "removing_notes_and_memory"
	// PhaseCompactWait: the delete is done and the compaction waits for the
	// removals queued behind it, so one compaction covers them all.
	PhaseCompactWait = "waiting_to_compact"
	PhaseCompacting  = "compacting"
)

// How the bytes of a finished removal were freed: BytesReusable are free pages
// inside the database file, reused by later indexing; BytesDisk means a
// compaction ran afterwards and the database files really did shrink.
const (
	BytesReusable = "reusable"
	BytesDisk     = "disk"
)

const (
	// maxRecentRemovals bounds the finished removals kept for the dashboard.
	maxRecentRemovals = 50
	// settingRecentRemovals holds them as JSON, so the list survives a restart.
	settingRecentRemovals = "removals_recent"
)

// Removal is one index removal: queued, running or finished.
type Removal struct {
	ID          string `json:"id"`
	ProjectPath string `json:"project_path"`
	Reason      string `json:"reason"`
	Scope       string `json:"scope"`
	State       string `json:"state"`
	Phase       string `json:"phase,omitempty"`
	// QueuePosition is 1 for the next removal to start; 0 once it has started.
	QueuePosition int `json:"queue_position,omitempty"`
	// BatchIndex of BatchSize: "project 2 of 5" for removals queued together by
	// one sweep. Both are 0 for a removal queued on its own.
	BatchIndex int `json:"batch_index,omitempty"`
	BatchSize  int `json:"batch_size,omitempty"`
	// RowsTotal is counted inside the delete transaction before anything is
	// removed; RowsRemoved grows as the delete proceeds.
	RowsTotal   int64 `json:"rows_total"`
	RowsRemoved int64 `json:"rows_removed"`
	// BytesFreed is the space the delete released in the index database, nil
	// when it was not measured (the removal failed before the delete finished).
	BytesFreed *int64 `json:"bytes_freed,omitempty"`
	BytesKind  string `json:"bytes_kind,omitempty"`
	// Compaction is the outcome of the VACUUM that followed this removal: the
	// database files' size before and after, or why it failed and when it will be
	// tried again. Nil when no compaction ran for it.
	Compaction *db.CompactResult `json:"compaction,omitempty"`
	QueuedAt   time.Time         `json:"queued_at"`
	StartedAt  *time.Time        `json:"started_at,omitempty"`
	FinishedAt *time.Time        `json:"finished_at,omitempty"`
	// ElapsedMs is how long a running removal has run, measured on the server so
	// a dashboard on another machine's clock shows the same figure.
	ElapsedMs  int64  `json:"elapsed_ms,omitempty"`
	DurationMs int64  `json:"duration_ms,omitempty"`
	Error      string `json:"error,omitempty"`
}

// RemovalsSnapshot is what the dashboard shows: removals queued or running, in
// the order they run, and the most recent finished ones, newest first.
type RemovalsSnapshot struct {
	Active []Removal `json:"active"`
	Recent []Removal `json:"recent"`
	// ReclaimableBytes is the free space inside index.db that a compaction would
	// return to the disk, and IndexBytes the size of that file. Both are nil when
	// the index could not be read (it is quiesced, or not open yet).
	ReclaimableBytes *int64 `json:"reclaimable_bytes,omitempty"`
	IndexBytes       *int64 `json:"index_bytes,omitempty"`
	// LastCompaction is the most recent compaction on this instance since it
	// started, whatever asked for it.
	LastCompaction *db.CompactResult `json:"last_compaction,omitempty"`
}

// Job is a handle on a queued removal. Enqueue returns one per path; pass it to
// IndexOnly or ProjectData with ForJob, or Drop it if the removal will not run.
type Job struct{ id string }

// ID is the removal's id in RemovalsSnapshot.
func (j *Job) ID() string {
	if j == nil {
		return ""
	}
	return j.id
}

type removalOpts struct {
	reason           string
	job              *Job
	compact          bool
	compactIfWorthIt bool
}

// Option adjusts how IndexOnly and ProjectData report a removal. None of them
// changes what is removed.
type Option func(*removalOpts)

// Because records why the index is being removed (a Reason constant).
func Because(reason string) Option { return func(o *removalOpts) { o.reason = reason } }

// ForJob runs the removal as a job queued earlier with Enqueue.
func ForJob(j *Job) Option { return func(o *removalOpts) { o.job = j } }

// ThenCompact compacts the databases after the delete, in the background, and
// keeps the removal listed as running ("reclaiming disk space") until that ends.
// The compaction waits for removals queued behind this one, and a removal that
// arrives while it runs waits for it: VACUUM locks the databases, so a delete
// started in the middle of one fails.
func ThenCompact() Option { return func(o *removalOpts) { o.compact = true } }

// thenCompactIfWorthIt is ThenCompact for the automatic sweeps: it compacts only
// when the index holds enough free space to be worth a VACUUM (see
// compactionWorthIt). Sweeps put it on their last project, so a sweep that
// removed many indexes compacts once.
func thenCompactIfWorthIt() Option { return func(o *removalOpts) { o.compactIfWorthIt = true } }

// ThenCompactIfWorthIt is the exported form, for sweeps in other packages.
func ThenCompactIfWorthIt() Option { return thenCompactIfWorthIt() }

// A VACUUM rewrites the whole database and needs about as much free disk as its
// size, so the automatic sweeps ask for one only when it pays: this much free
// space in index.db, or this share of the file (and at least the floor). Vars so
// tests can change them.
var (
	compactWorthBytes    int64 = 256 << 20
	compactWorthShare          = 0.25
	compactWorthMinBytes int64 = 32 << 20
	// compactFailureBackoff: after a failed compaction the retry timer in db owns
	// the next attempts; a sweep does not pile another request on top.
	compactFailureBackoff = time.Hour
)

// compactionWorthIt reports whether index.db holds enough free space for an
// automatic compaction. Swapped by tests.
var compactionWorthIt = func() bool {
	if last, ok := db.LastCompaction(); ok && last.Error != "" && removalNow().Sub(last.At) < compactFailureBackoff {
		return false
	}
	free, total, err := db.IndexFreeBytes()
	if err != nil {
		return false
	}
	if free >= compactWorthBytes {
		return true
	}
	return free >= compactWorthMinBytes && total > 0 && float64(free) >= compactWorthShare*float64(total)
}

var (
	removalMu sync.Mutex
	// removalTurn wakes removals waiting for their turn.
	removalTurn = sync.NewCond(&removalMu)
	// removalLive holds queued and running removals in the order they were queued.
	removalLive []*Removal
	// removalDeleting is true while one removal holds the delete turn. A removal
	// that is compacting has given the turn back.
	removalDeleting bool
	// removalCompacting counts compactions running for removals. No delete takes
	// its turn while it is above zero.
	removalCompacting int
	removalRecent     []Removal
	removalLoaded     bool
	removalSeq        int
	// removalBackground counts compaction phases still running, for tests.
	removalBackground sync.WaitGroup

	// compactAndWait is swapped by tests.
	compactAndWait = db.CompactAndWait
	// removalNow is swapped by tests.
	removalNow = time.Now
)

// Enqueue lists a removal as queued for each path, in order, and returns their
// jobs. More than one path is one batch ("project 2 of 5"). The caller must run
// every job (ForJob) or Drop it: a job left queued holds up the ones behind it.
func Enqueue(reason, scope string, paths ...string) []*Job {
	removalMu.Lock()
	defer removalMu.Unlock()
	now := removalNow()
	jobs := make([]*Job, 0, len(paths))
	for i, p := range paths {
		removalSeq++
		r := &Removal{
			ID:          fmt.Sprintf("rm_%d_%d", now.UnixNano(), removalSeq),
			ProjectPath: watcher.NormalizeProjectPath(p),
			Reason:      reason,
			Scope:       scope,
			State:       StateQueued,
			QueuedAt:    now,
		}
		if len(paths) > 1 {
			r.BatchIndex, r.BatchSize = i+1, len(paths)
		}
		removalLive = append(removalLive, r)
		jobs = append(jobs, &Job{id: r.ID})
	}
	return jobs
}

// Drop takes a removal that never started off the queue. It is a no-op for a
// job that is running or finished, so it is safe to defer.
func (j *Job) Drop() {
	if j == nil {
		return
	}
	removalMu.Lock()
	defer removalMu.Unlock()
	for i, r := range removalLive {
		if r.ID == j.id && r.State == StateQueued {
			removalLive = append(removalLive[:i], removalLive[i+1:]...)
			removalTurn.Broadcast()
			return
		}
	}
}

// ActiveRemoval returns the queued or running removal for projectPath, if any.
func ActiveRemoval(projectPath string) (Removal, bool) {
	projectPath = watcher.NormalizeProjectPath(projectPath)
	removalMu.Lock()
	defer removalMu.Unlock()
	for _, r := range removalLive {
		if r.ProjectPath == projectPath {
			return *r, true
		}
	}
	return Removal{}, false
}

// Removals returns the queued, running and recently finished removals.
func Removals() RemovalsSnapshot {
	removalMu.Lock()
	defer removalMu.Unlock()
	loadRecentLocked()
	now := removalNow()
	snap := RemovalsSnapshot{Active: make([]Removal, 0, len(removalLive)), Recent: make([]Removal, len(removalRecent))}
	queued := 0
	for _, r := range removalLive {
		c := *r
		switch c.State {
		case StateQueued:
			queued++
			c.QueuePosition = queued
		case StateRunning:
			if c.StartedAt != nil {
				c.ElapsedMs = now.Sub(*c.StartedAt).Milliseconds()
			}
		}
		snap.Active = append(snap.Active, c)
	}
	copy(snap.Recent, removalRecent)
	if free, total, err := db.IndexFreeBytes(); err == nil {
		snap.ReclaimableBytes, snap.IndexBytes = &free, &total
	}
	if last, ok := db.LastCompaction(); ok {
		snap.LastCompaction = &last
	}
	return snap
}

// progress is how a running removal reports its steps. A nil progress is valid
// and records nothing.
type progress struct{ id string }

func (p *progress) update(fn func(r *Removal)) {
	if p == nil {
		return
	}
	removalMu.Lock()
	defer removalMu.Unlock()
	for _, r := range removalLive {
		if r.ID == p.id {
			fn(r)
			return
		}
	}
}

func (p *progress) phase(name string)  { p.update(func(r *Removal) { r.Phase = name }) }
func (p *progress) total(rows int64)   { p.update(func(r *Removal) { r.RowsTotal = rows }) }
func (p *progress) removed(rows int64) { p.update(func(r *Removal) { r.RowsRemoved += rows }) }
func (p *progress) freed(bytes int64) {
	p.update(func(r *Removal) {
		r.BytesFreed, r.BytesKind = &bytes, BytesReusable
	})
}

// runRemoval lists the removal, waits for its turn (one delete at a time, in the
// order queued), runs fn and records the outcome. With ThenCompact the removal
// stays listed while the databases are compacted in the background.
func runRemoval(projectPath, scope string, opts []Option, fn func(p *progress) error) (err error) {
	o := removalOpts{reason: ReasonOther}
	for _, opt := range opts {
		opt(&o)
	}
	job := o.job
	if job == nil {
		job = Enqueue(o.reason, scope, projectPath)[0]
	}
	p := &progress{id: job.id}
	if !takeTurn(job.id) {
		// The job was dropped or already ran; run unlisted rather than not at all.
		return fn(nil)
	}
	deleting, compact := true, false
	defer func() {
		if rec := recover(); rec != nil {
			err = fmt.Errorf("removal panicked: %v", rec)
		}
		if deleting {
			releaseTurn()
		}
		if err != nil || !compact {
			finishRemoval(job.id, err)
		}
	}()
	if err = fn(p); err != nil {
		return err
	}
	// Decided after the delete, so the space it just freed counts.
	compact = o.compact || (o.compactIfWorthIt && compactionWorthIt())
	if compact {
		p.phase(PhaseCompactWait)
		releaseTurn()
		deleting = false
		removalBackground.Add(1)
		go func() {
			defer removalBackground.Done()
			defer func() {
				if rec := recover(); rec != nil {
					finishRemoval(job.id, fmt.Errorf("compaction panicked: %v", rec))
				}
			}()
			beginCompaction()
			p.phase(PhaseCompacting)
			result := compactAndWait()
			endCompaction()
			p.update(func(r *Removal) {
				r.Compaction = &result
				// A VACUUM can lose to a busy database, so only one that worked and
				// left smaller files counts as space returned to the disk.
				if result.Error == "" && result.AfterBytes < result.BeforeBytes && r.BytesFreed != nil {
					r.BytesKind = BytesDisk
				}
			})
			finishRemoval(job.id, nil)
		}()
	}
	return nil
}

// takeTurn blocks until id is the first queued removal and no other delete is
// running, then marks it running. It reports false when id is not queued.
func takeTurn(id string) bool {
	removalMu.Lock()
	defer removalMu.Unlock()
	for {
		var first, mine *Removal
		for _, r := range removalLive {
			if r.State == StateQueued && first == nil {
				first = r
			}
			if r.ID == id {
				mine = r
			}
		}
		if mine == nil || mine.State != StateQueued {
			return false
		}
		if !removalDeleting && removalCompacting == 0 && first == mine {
			now := removalNow()
			mine.State, mine.StartedAt, mine.Phase = StateRunning, &now, PhaseStopping
			removalDeleting = true
			return true
		}
		removalTurn.Wait()
	}
}

func releaseTurn() {
	removalMu.Lock()
	removalDeleting = false
	removalTurn.Broadcast()
	removalMu.Unlock()
}

// beginCompaction waits until no removal is deleting or queued, then holds
// deletes off until endCompaction.
func beginCompaction() {
	removalMu.Lock()
	defer removalMu.Unlock()
	for removalDeleting || anyQueuedLocked() {
		removalTurn.Wait()
	}
	removalCompacting++
}

func endCompaction() {
	removalMu.Lock()
	removalCompacting--
	removalTurn.Broadcast()
	removalMu.Unlock()
}

func anyQueuedLocked() bool {
	for _, r := range removalLive {
		if r.State == StateQueued {
			return true
		}
	}
	return false
}

// finishRemoval moves a removal from the live list to the recent ones.
func finishRemoval(id string, err error) {
	removalMu.Lock()
	var done *Removal
	for i, r := range removalLive {
		if r.ID == id {
			done = r
			removalLive = append(removalLive[:i], removalLive[i+1:]...)
			break
		}
	}
	if done == nil {
		removalMu.Unlock()
		return
	}
	now := removalNow()
	done.FinishedAt = &now
	if done.StartedAt != nil {
		done.DurationMs = now.Sub(*done.StartedAt).Milliseconds()
	}
	done.State, done.Phase, done.ElapsedMs, done.QueuePosition = StateDone, "", 0, 0
	if err != nil {
		done.State, done.Error = StateError, err.Error()
	}
	loadRecentLocked()
	removalRecent = append([]Removal{*done}, removalRecent...)
	if len(removalRecent) > maxRecentRemovals {
		removalRecent = removalRecent[:maxRecentRemovals]
	}
	recent := append([]Removal(nil), removalRecent...)
	removalTurn.Broadcast()
	removalMu.Unlock()

	storeRecent(recent)
	realtime.Notify(realtime.IndexHealth | realtime.Settings)
}

// loadRecentLocked reads the stored history once. removalMu must be held.
func loadRecentLocked() {
	if removalLoaded || db.DB == nil {
		return
	}
	removalLoaded = true
	raw := db.GetSetting(settingRecentRemovals, "")
	if raw == "" {
		return
	}
	var stored []Removal
	if json.Unmarshal([]byte(raw), &stored) != nil {
		return
	}
	// Anything finished in this process before the first load is newer.
	removalRecent = append(removalRecent, stored...)
	if len(removalRecent) > maxRecentRemovals {
		removalRecent = removalRecent[:maxRecentRemovals]
	}
}

func storeRecent(recent []Removal) {
	if db.DB == nil {
		return
	}
	b, err := json.Marshal(recent)
	if err != nil {
		return
	}
	if err := db.SetSetting(settingRecentRemovals, string(b)); err != nil {
		logger.Warn("Failed to store recent removals", "error", err)
	}
}

// WaitForRemovals blocks until no removal is queued or running, including a
// background compaction. It is for tests and shutdown paths.
func WaitForRemovals() {
	removalMu.Lock()
	for len(removalLive) > 0 {
		removalTurn.Wait()
	}
	removalMu.Unlock()
	removalBackground.Wait()
}

// ResetRemovalsForTest forgets every removal, so a test starts from an empty
// list and reads history from its own database.
func ResetRemovalsForTest() {
	removalBackground.Wait()
	removalMu.Lock()
	removalLive, removalRecent, removalLoaded, removalDeleting, removalCompacting = nil, nil, false, false, 0
	removalMu.Unlock()
}
