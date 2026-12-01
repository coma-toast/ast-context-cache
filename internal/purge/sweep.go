package purge

import (
	"os"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/projectmeta"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

const (
	selectIndexedProjectPathsQuery = `SELECT DISTINCT project_path FROM indexed_files WHERE project_path IS NOT NULL AND project_path != ''`
)

const (
	// sweepInterval is deliberately slower than the watcher's 30s idle tick: this
	// sweep destroys data, so it trades reaction time for caution.
	sweepInterval = 5 * time.Minute
	// missesBeforePurge is how many consecutive sweeps a directory must be absent
	// before its data is dropped (~15 minutes), so an unmounted volume or a wtg
	// operation mid-flight does not trigger a purge.
	missesBeforePurge = 3
)

var (
	missMu     sync.Mutex
	missCounts = map[string]int{}
)

// StartDeletedProjectSweep runs the deleted-project sweep on a ticker.
func StartDeletedProjectSweep() {
	go func() {
		ticker := time.NewTicker(sweepInterval)
		defer ticker.Stop()
		for range ticker.C {
			SweepDeletedProjects()
		}
	}()
}

// SweepDeletedProjects drops the index of every known project whose directory has
// been missing for missesBeforePurge consecutive sweeps. Returns the paths swept.
//
// Only the index goes (IndexOnly): notes, structured memory and handoffs recorded
// under the path stay and follow their own expiry, because agent spaces are
// retired constantly and their saved context must outlive them.
//
// Pinned projects are not exempt: there is no index worth keeping once the
// directory is gone. The pin itself is kept.
func SweepDeletedProjects() []string {
	return purgePaths(recordScan(KnownProjectPaths(), dirExists), ReasonFolderMissing)
}

// SweepDeletedProjectsNow drops the index (IndexOnly) of every known project whose directory is missing right
// now, skipping the consecutive-miss debounce SweepDeletedProjects applies for the
// unattended background ticker (which exists so a momentarily unmounted volume or a
// wtg operation mid-flight doesn't look like a deletion). An explicit, user-initiated
// cleanup — the Prune action — doesn't need that caution: clicking it is itself the
// confirmation that "gone right now" means gone, and spaces that are created and
// destroyed frequently shouldn't have to wait out up to three 5-minute ticks before
// their index is reclaimed. Returns the paths swept.
func SweepDeletedProjectsNow() []string {
	return sweepMissingNow(KnownProjectPaths(), ReasonPrune)
}

// SweepDeletedSpaceProjectsNow is SweepDeletedProjectsNow scoped to WTG spaces
// (paths under projectmeta.SpacesRoot()) — used by the dashboard's Spaces
// card "Refresh" button to reconcile ast-context-cache's indexed projects
// against what's actually still on disk. Spaces are created and destroyed
// constantly (see package doc), so a project no longer on disk under the
// spaces root needs no confirmation: "gone" is unambiguous. Like the other
// sweeps it drops the index only. Returns the paths swept.
func SweepDeletedSpaceProjectsNow() []string {
	root := projectmeta.SpacesRoot()
	if root == "" {
		return nil
	}
	prefix := root + string(os.PathSeparator)
	var scoped []string
	for _, p := range KnownProjectPaths() {
		if strings.HasPrefix(p, prefix) {
			scoped = append(scoped, p)
		}
	}
	return sweepMissingNow(scoped, ReasonFolderMissing)
}

func sweepMissingNow(paths []string, reason string) []string {
	var due []string
	for _, p := range paths {
		if !dirExists(p) {
			due = append(due, p)
		}
	}
	purged := purgePaths(due, reason)
	if len(purged) > 0 {
		missMu.Lock()
		for _, p := range purged {
			delete(missCounts, p)
		}
		missMu.Unlock()
	}
	return purged
}

// purgePaths drops the index of each missing project. It is index-only: see the
// package doc. Links to and from the path go too, because a stale link row can
// stop a new project at the same path from being linked.
//
// Every path is queued up front, so the dashboard shows the sweep as "project N
// of M" with the rest waiting behind the one being removed.
func purgePaths(due []string, reason string) []string {
	var purged []string
	jobs := Enqueue(reason, ScopeIndex, due...)
	defer func() {
		for _, j := range jobs {
			j.Drop()
		}
	}()
	for i, p := range due {
		opts := []Option{ForJob(jobs[i])}
		if i == len(due)-1 {
			// The folders are gone for good, so give their space back to the disk:
			// one compaction after the last project, when there is enough to reclaim.
			opts = append(opts, thenCompactIfWorthIt())
		}
		if err := IndexOnly(p, opts...); err != nil {
			logger.Warn("Failed to drop index for deleted project", "project_path", p, "error", err)
			continue
		}
		projectlinks.RemoveLinksForPath(p)
		logger.Info("Dropped index for deleted project; notes, memory and handoffs kept", "project_path", p)
		purged = append(purged, p)
	}
	if len(purged) > 0 {
		realtime.Notify(realtime.IndexHealth)
	}
	return purged
}

// recordScan updates the consecutive-miss counters for one sweep and returns the
// paths that have now been missing long enough to purge. It is pure bookkeeping —
// no database or filesystem work — so the debounce is testable without a ticker.
func recordScan(paths []string, exists func(string) bool) []string {
	missMu.Lock()
	defer missMu.Unlock()

	seen := make(map[string]bool, len(paths))
	var due []string
	for _, p := range paths {
		if p == "" {
			continue
		}
		seen[p] = true
		if exists(p) {
			// Reappeared (or never gone): start over.
			delete(missCounts, p)
			continue
		}
		missCounts[p]++
		if missCounts[p] >= missesBeforePurge {
			delete(missCounts, p)
			due = append(due, p)
		}
	}
	// Forget counters for paths that are no longer tracked at all.
	for p := range missCounts {
		if !seen[p] {
			delete(missCounts, p)
		}
	}
	return due
}

// ResetMissCounts clears debounce state (tests, and after a manual purge).
func ResetMissCounts() {
	missMu.Lock()
	defer missMu.Unlock()
	missCounts = map[string]int{}
}

// MissCount reports consecutive misses recorded for a path.
func MissCount(projectPath string) int {
	missMu.Lock()
	defer missMu.Unlock()
	return missCounts[watcher.NormalizeProjectPath(projectPath)]
}

func dirExists(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	return info.IsDir()
}

// KnownProjectPaths returns every project path the server tracks: watched
// projects plus projects that are indexed but not currently watched.
func KnownProjectPaths() []string {
	seen := map[string]bool{}
	var out []string
	add := func(p string) {
		p = watcher.NormalizeProjectPath(p)
		if p == "" || p == "." || seen[p] {
			return
		}
		seen[p] = true
		out = append(out, p)
	}

	status := watcher.GetStatus()
	if watchers, ok := status["watchers"].([]map[string]interface{}); ok {
		for _, w := range watchers {
			pp, _ := w["project_path"].(string)
			add(pp)
		}
	}
	for _, p := range projectlinks.IndexedProjectPaths() {
		add(p)
	}
	for _, p := range indexedFileProjectPaths() {
		add(p)
	}
	return out
}

// indexedFileProjectPaths covers projects whose files are recorded but whose
// symbols were all removed, which projectlinks.IndexedProjectPaths would miss.
func indexedFileProjectPaths() []string {
	conn, err := db.IndexReader()
	if err != nil {
		return nil
	}
	rows, err := conn.Query(selectIndexedProjectPathsQuery)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var p string
		if rows.Scan(&p) == nil {
			out = append(out, p)
		}
	}
	return out
}
