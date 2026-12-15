package dashboard

import (
	"encoding/json"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/purge"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
	"github.com/coma-toast/ast-context-cache/internal/retention"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

const (
	retentionViaDashboard = "dashboard"
	retentionViaCLI       = "cli"
	retentionDefaultArg   = "default"
	retentionEventLimit   = 50
)

// retentionNow is the clock for the retention API; tests replace it.
var retentionNow = time.Now

// retentionProject is one row of the dashboard's retention table.
type retentionProject struct {
	retention.Status
	Files   int `json:"files"`
	Symbols int `json:"symbols"`
}

// envLockedRetentionSettings lists the settings an environment variable pins on
// this instance, so the dashboard can show them read-only.
func envLockedRetentionSettings() []string {
	locked := []string{}
	for key, env := range map[string]string{
		retention.SettingEnabled:        retention.EnvEnabled,
		retention.SettingDefault:        retention.EnvDefault,
		retention.SettingPinned:         retention.EnvPinned,
		retention.SettingBaseClone:      retention.EnvBaseClone,
		retention.SettingBaseCloneRoots: retention.EnvBaseCloneRoots,
	} {
		if strings.TrimSpace(os.Getenv(env)) != "" {
			locked = append(locked, key)
		}
	}
	sort.Strings(locked)
	return locked
}

// handleRetention reads retention for every indexed and dormant project (GET, or
// one project with ?project_path=) and sets one project's retention (POST).
//
//	POST {"project_path": "/abs/path", "retention": "30" | "never" | "default", "actor": "name", "via": "cli"}
func handleRetention(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	switch r.Method {
	case http.MethodGet:
		now := retentionNow()
		if p := watcher.NormalizeProjectPath(r.URL.Query().Get("project_path")); p != "" {
			json.NewEncoder(w).Encode(map[string]interface{}{
				"project": retention.StatusFor(p, now),
				"events":  db.ProjectLifecycleEvents(p, retentionEventLimit),
			})
			return
		}
		json.NewEncoder(w).Encode(retentionOverview(now))
	case http.MethodPost:
		var req struct {
			ProjectPath string      `json:"project_path"`
			Retention   interface{} `json:"retention"`
			Actor       string      `json:"actor"`
			Via         string      `json:"via"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			retentionError(w, http.StatusBadRequest, "invalid request: "+err.Error())
			return
		}
		st, err := setRetention(req.ProjectPath, req.Retention, req.Actor, req.Via)
		if err != nil {
			retentionError(w, http.StatusBadRequest, err.Error())
			return
		}
		json.NewEncoder(w).Encode(map[string]interface{}{"status": "ok", "project": st})
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func retentionError(w http.ResponseWriter, code int, msg string) {
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func setRetention(projectPath string, value interface{}, actor, via string) (retention.Status, error) {
	projectPath = watcher.NormalizeProjectPath(projectPath)
	if projectPath == "" {
		return retention.Status{}, errs.NewCode(errs.CodeInvalidInput, "project_path required")
	}
	if via != retentionViaCLI {
		via = retentionViaDashboard
	}
	if actor = strings.TrimSpace(actor); actor == "" {
		actor = via
	}
	now := retentionNow()
	if s, ok := value.(string); ok && (strings.TrimSpace(s) == "" || strings.EqualFold(strings.TrimSpace(s), retentionDefaultArg)) {
		if err := retention.Clear(projectPath, actor, via, now); err != nil {
			return retention.Status{}, err
		}
	} else {
		ret, err := retention.ParseArg(value)
		if err != nil {
			return retention.Status{}, err
		}
		if err := retention.Set(projectPath, ret, actor, via, now); err != nil {
			return retention.Status{}, err
		}
	}
	logger.Info("Project retention set", "project", projectPath, "retention", value, "actor", actor, "via", via)
	realtime.Notify(realtime.Settings)
	return retention.StatusFor(projectPath, now), nil
}

func retentionOverview(now time.Time) map[string]interface{} {
	r := retention.NewResolver(now)
	projects := []retentionProject{}
	for _, p := range purge.IndexedProjects() {
		if db.IsProjectDormant(p) {
			continue
		}
		row := retentionProject{Status: r.Status(p)}
		row.Symbols, row.Files = projectlinks.LinkStats(p)
		projects = append(projects, row)
	}
	out := map[string]interface{}{
		"settings":   r.Settings,
		"env_locked": envLockedRetentionSettings(),
		"projects":   projects,
		"dormant":    r.DormantStatuses(),
		"events":     db.ProjectLifecycleEvents("", retentionEventLimit),
	}
	if report, ok := retention.LastReport(); ok {
		out["report"] = report
	}
	return out
}

// handleRetentionSettings saves the per-instance dormancy settings: the on/off
// switch, the three default retentions and the extra base-clone roots. Only the
// fields present in the request change.
//
//	POST {"enabled": true, "retention_default": "14", "retention_pinned": "90", "retention_base_clone": "never", "base_clone_roots": ["/srv/clones"]}
func handleRetentionSettings(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		Enabled        *bool        `json:"enabled"`
		Default        *interface{} `json:"retention_default"`
		Pinned         *interface{} `json:"retention_pinned"`
		BaseClone      *interface{} `json:"retention_base_clone"`
		BaseCloneRoots *[]string    `json:"base_clone_roots"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		retentionError(w, http.StatusBadRequest, "invalid request: "+err.Error())
		return
	}
	// Validate everything before writing anything.
	updates := map[string]string{}
	for key, v := range map[string]*interface{}{
		retention.SettingDefault: req.Default, retention.SettingPinned: req.Pinned, retention.SettingBaseClone: req.BaseClone,
	} {
		if v == nil {
			continue
		}
		ret, err := retention.ParseArg(*v)
		if err != nil {
			retentionError(w, http.StatusBadRequest, key+": "+err.Error())
			return
		}
		updates[key] = ret.String()
	}
	if req.BaseCloneRoots != nil {
		roots := []string{}
		for _, raw := range *req.BaseCloneRoots {
			if strings.TrimSpace(raw) == "" {
				continue
			}
			parsed := retention.ParseRoots(raw)
			if len(parsed) != 1 {
				retentionError(w, http.StatusBadRequest, "base_clone_roots: not an absolute path: "+raw)
				return
			}
			roots = append(roots, parsed[0])
		}
		b, _ := json.Marshal(roots)
		updates[retention.SettingBaseCloneRoots] = string(b)
	}
	if req.Enabled != nil {
		updates[retention.SettingEnabled] = strconv.FormatBool(*req.Enabled)
	}
	for key, value := range updates {
		if err := db.SetSetting(key, value); err != nil {
			retentionError(w, http.StatusInternalServerError, err.Error())
			return
		}
	}
	if req.Enabled != nil {
		logger.Info("Dormancy switch changed", "enabled", *req.Enabled)
	}
	retention.ResetCaches()
	realtime.Notify(realtime.Settings)
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status": "ok", "settings": retention.LoadSettings(), "env_locked": envLockedRetentionSettings(),
	})
}

// sweepStatus is what the dashboard's sweep card reads: the instance switch, the
// sweep in progress (if any) and the last stored report.
func sweepStatus() map[string]interface{} {
	out := map[string]interface{}{"enabled": retention.LoadSettings().Enabled}
	if cur, ok := retention.Current(); ok {
		out["running"] = cur
	}
	if report, ok := retention.LastReport(); ok {
		out["report"] = report
	}
	return out
}

func sweepFinished(report retention.Report) {
	if report.WentDormant > 0 {
		invalidateProjectsCache()
	}
}

// handleRetentionSweep reports on the dormancy sweep (GET) or runs one now (POST).
// dry_run (the default) previews and changes nothing; with dry_run false it is the
// same sweep the daily job runs, so it still only reports unless dormancy is
// enabled on this instance. scope limits it to standalone projects ("projects") or
// to checkouts inside spaces ("spaces"); the default is "all". With background
// true the sweep runs on its own and the call returns 202 at once, or 409 while
// another sweep is running; GET then shows it as running and, later, its report.
//
//	POST {"dry_run": true, "scope": "all", "background": false}
func handleRetentionSweep(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method == http.MethodGet {
		json.NewEncoder(w).Encode(sweepStatus())
		return
	}
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	req := struct {
		DryRun     *bool  `json:"dry_run"`
		Scope      string `json:"scope"`
		Background bool   `json:"background"`
	}{}
	if r.ContentLength != 0 {
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			retentionError(w, http.StatusBadRequest, "invalid request: "+err.Error())
			return
		}
	}
	scope, ok := retention.ParseScope(req.Scope)
	if !ok {
		retentionError(w, http.StatusBadRequest, "scope must be all, projects or spaces")
		return
	}
	opts := retention.SweepOptions{DryRun: req.DryRun == nil || *req.DryRun, Scope: scope}
	if req.Background {
		if !retention.StartBackground(retentionNow(), opts, sweepFinished) {
			retentionError(w, http.StatusConflict, "a dormancy sweep is already running")
			return
		}
		logger.Info("Dormancy sweep started from the dashboard", "dry_run", opts.DryRun, "scope", scope)
		w.WriteHeader(http.StatusAccepted)
		json.NewEncoder(w).Encode(sweepStatus())
		return
	}
	report := retention.Sweep(retentionNow(), opts)
	sweepFinished(report)
	json.NewEncoder(w).Encode(report)
}
