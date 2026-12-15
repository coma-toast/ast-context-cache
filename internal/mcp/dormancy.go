package mcp

import (
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
	"github.com/coma-toast/ast-context-cache/internal/retention"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

const (
	setRetentionTool = "set_project_retention"
	retentionViaMCP  = "mcp"
	// retentionDefaultArg clears an explicit retention so the defaults apply again.
	retentionDefaultArg = "default"
	// wakingSettle is how long after a wake the notice keeps showing even when no
	// re-index is pending yet: the catch-up starts on its own goroutine.
	wakingSettle = 3 * time.Second
)

var (
	wakingMu    sync.Mutex
	wakingSince = map[string]time.Time{}
	// nowFn is the clock for retention and dormancy; tests replace it.
	nowFn = time.Now
)

func init() {
	retention.RegisterBusyProbe(indexJobBusyReason)
}

// indexJobBusyReason keeps a project with a queued or running index_files
// directory job from going dormant.
func indexJobBusyReason(projectPath string) string {
	indexJobsMu.Lock()
	defer indexJobsMu.Unlock()
	for _, j := range indexJobs {
		if j.active() && (j.ProjectPath == projectPath || pathWithin(j.Path, projectPath)) {
			return "index job running"
		}
	}
	return ""
}

// touchProject is what every tool call naming a project does before the tool
// runs: it records the call as activity, makes sure the project is watched, and,
// when that woke a dormant project, returns the notice to add to the response.
//
// set_project_retention is administrative: it neither counts as activity nor
// wakes anything, so an agent can set retentions on dormant projects without
// re-indexing them.
func touchProject(toolName, projectPath string) string {
	if projectPath == "" || toolName == setRetentionTool {
		return ""
	}
	now := nowFn()
	db.TouchProjectActivity(projectPath, now)

	// The common case has no dormant or waking project anywhere: skip the
	// directory read IndexTargets needs.
	var dormant []string
	if db.DormantProjectCount() > 0 {
		for _, p := range projectlinks.IndexTargets(projectPath) {
			if db.IsProjectDormant(p) {
				dormant = append(dormant, p)
			}
		}
	}
	watcher.EnsureWatcher(projectPath)

	wakingMu.Lock()
	for _, p := range dormant {
		if !db.IsProjectDormant(p) {
			wakingSince[p] = now
		}
	}
	tracked := len(wakingSince) > 0
	wakingMu.Unlock()
	if !tracked {
		return ""
	}
	var waking []string
	for _, p := range projectlinks.IndexTargets(projectPath) {
		if isWaking(p, now) {
			waking = append(waking, p)
		}
	}
	return wakingNotice(waking)
}

// isWaking reports whether a woken project is still rebuilding its index.
func isWaking(projectPath string, now time.Time) bool {
	wakingMu.Lock()
	since, ok := wakingSince[projectPath]
	wakingMu.Unlock()
	if !ok {
		return false
	}
	if pending, _ := watcher.Pending(projectPath); pending > 0 || now.Sub(since) < wakingSettle {
		return true
	}
	wakingMu.Lock()
	delete(wakingSince, projectPath)
	wakingMu.Unlock()
	return false
}

// wakingNotice is the text appended to a tool response for projects that were
// dormant and are re-indexing, in the same bracketed style as claims_granted.
func wakingNotice(paths []string) string {
	if len(paths) == 0 {
		return ""
	}
	sort.Strings(paths)
	return "[project_waking] " + strings.Join(paths, ", ") +
		" was dormant and is re-indexing in the background (unchanged files are copied from an indexed sibling checkout when one exists). " +
		"Results are partial until it finishes; index_status shows progress."
}

// addRetentionStatus adds retention and dormancy to an index_status result: the
// project's own block when one is named, and the instance's settings and
// dormant projects when none is.
func addRetentionStatus(out map[string]interface{}, projectPath string) {
	now := nowFn()
	r := retention.NewResolver(now)
	if projectPath != "" {
		out["retention"] = r.Status(projectPath)
		if isWaking(projectPath, now) {
			out["waking"] = true
		}
		return
	}
	dormancy := map[string]interface{}{
		"settings":         r.Settings,
		"dormant_projects": r.DormantStatuses(),
	}
	if report, ok := retention.LastReport(); ok {
		dormancy["last_sweep"] = map[string]interface{}{
			"at": report.At, "checked": report.Checked, "would_go_dormant": report.WouldGo,
			"went_dormant": report.WentDormant, "skipped": report.Skipped,
		}
	}
	out["dormancy"] = dormancy
}

func setRetentionToolDef() Tool {
	return Tool{
		Name: setRetentionTool,
		Description: "Set how long a project may go without activity before it goes dormant: a number of days, \"never\", or \"default\" to clear an earlier setting. " +
			"Activity is a file change under the project or a tool call that names it. A dormant project loses only its index (symbols, vectors); notes, memory and handoffs stay, and its next tool call wakes it with a background re-index. " +
			"project_path may be a space folder: the retention then covers every checkout in it that has none of its own. " +
			"The change is recorded with actor and time. This call does not wake a dormant project and does not count as activity. index_status shows the result.",
		InputSchema: map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"project_path": map[string]string{"type": "string", "description": "Absolute path of the project (a checkout) or of a space folder"},
				"retention":    map[string]interface{}{"type": []string{"string", "integer"}, "description": "Days without activity before the project goes dormant (e.g. 30), \"never\", or \"default\" to go back to the instance default"},
				"actor":        map[string]string{"type": "string", "description": "Who is making the change (agent or person name); defaults to session_id"},
				"session_id":   map[string]string{"type": "string", "description": "Conversation session ID, recorded as the actor when actor is not given"},
			},
			"required": []string{"project_path", "retention"},
		},
		Tier: TierExtended,
	}
}

func handleSetProjectRetention(args map[string]interface{}, projectPath string) interface{} {
	if projectPath == "" {
		return map[string]string{"error": "project_path required"}
	}
	if info, err := os.Stat(projectPath); err != nil || !info.IsDir() {
		return map[string]string{"error": "project_path is not a directory: " + projectPath}
	}
	raw, ok := args["retention"]
	if !ok || raw == nil {
		return map[string]string{"error": `retention required: a number of days, "never" or "default"`}
	}
	actor, _ := args["actor"].(string)
	if actor = strings.TrimSpace(actor); actor == "" {
		actor = sessionArg(args)
	}
	if actor == "" {
		actor = "agent"
	}
	now := nowFn()
	previous := retention.StatusFor(projectPath, now)
	if s, isStr := raw.(string); isStr && strings.EqualFold(strings.TrimSpace(s), retentionDefaultArg) {
		if err := retention.Clear(projectPath, actor, retentionViaMCP, now); err != nil {
			return map[string]string{"error": err.Error()}
		}
	} else {
		ret, err := retention.ParseArg(raw)
		if err != nil {
			return map[string]string{"error": err.Error()}
		}
		if err := retention.Set(projectPath, ret, actor, retentionViaMCP, now); err != nil {
			return map[string]string{"error": err.Error()}
		}
	}
	realtime.Notify(realtime.Settings)
	logger.Info("Project retention set", "project", projectPath, "retention", raw, "actor", actor, "via", retentionViaMCP)
	return map[string]interface{}{
		"status":             "ok",
		"project_path":       projectPath,
		"previous_retention": previous.Retention,
		"previous_source":    previous.Source,
		"retention":          retention.StatusFor(projectPath, now),
	}
}
