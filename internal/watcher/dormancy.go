package watcher

import (
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
)

// keptWarmGrace is how long a watcher that never idles out (a pinned project, or
// idle unloading switched off) must have been quiet before it stops counting as
// "in use" for dormancy.
const keptWarmGrace = 10 * time.Minute

// wakeIfDormant runs when a watcher starts. Starting a watcher is the one path
// every first index goes through (tool calls, the dashboard, ast-mcp index), so
// clearing the dormant marker here wakes the project whichever way it was
// reached; the catch-up that follows rebuilds the index, copying unchanged files
// from an indexed sibling checkout when there is one.
func wakeIfDormant(projectPath string) {
	now := time.Now()
	if !db.WakeProject(projectPath, now, "") {
		return
	}
	// Waking is activity: without this the next sweep would see the old clock and
	// put the project straight back to sleep.
	db.TouchProjectActivity(projectPath, now)
	logger.Info("Project woke; re-indexing in the background", "project", projectPath)
	realtime.Notify(realtime.IndexHealth)
}

// BusyReason says why a project must not go dormant right now, or "" when its
// watcher is no obstacle:
//
//   - a catch-up or debounced re-index is pending or running, or
//   - its watcher is running and has not gone quiet.
//
// A watcher normally stops by itself after idle_unload_minutes, so a running one
// means recent use. The exception is a watcher that never idles out (the project
// is pinned, or idle unloading is off): it is kept warm, not in use, and blocks
// dormancy only for keptWarmGrace after its last file event or tool call.
// Otherwise a pinned project could never reach the end of its retention.
func BusyReason(projectPath string, now time.Time) string {
	projectPath = NormalizeProjectPath(projectPath)
	if projectPath == "" {
		return ""
	}
	if n, _ := Pending(projectPath); n > 0 {
		return "re-index in progress"
	}
	mu.Lock()
	_, running := activeWatchers[projectPath]
	last, seen := lastActivity[projectPath]
	mu.Unlock()
	if !running {
		return ""
	}
	keptWarm := idleTimeout() == 0 || db.IsPinnedProject(projectPath)
	if keptWarm && seen && now.Sub(last) > keptWarmGrace {
		return ""
	}
	return "watcher active"
}
