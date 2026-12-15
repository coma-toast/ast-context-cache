package retention

import (
	"encoding/json"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/embedqueue"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/purge"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// What the sweep did, or would do, with a project whose retention has elapsed.
const (
	OutcomeWouldGoDormant = "would_go_dormant"
	OutcomeWentDormant    = "went_dormant"
	OutcomeBusy           = "busy"
	OutcomeCopySource     = "kept_as_copy_source"
	OutcomeError          = "error"
)

// SweepInterval is how often the dormancy sweep runs after the one at startup.
const SweepInterval = 24 * time.Hour

// maxReportCandidates bounds the report kept in settings and sent to the dashboard.
const maxReportCandidates = 1000

// Which projects a sweep looks at. A space checkout is a project that sits
// directly inside a space folder; every other project is a standalone one.
const (
	ScopeAll      = "all"
	ScopeProjects = "projects"
	ScopeSpaces   = "spaces"
)

// ParseScope turns a request value into a scope; empty means every project.
func ParseScope(s string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", ScopeAll:
		return ScopeAll, true
	case ScopeProjects:
		return ScopeProjects, true
	case ScopeSpaces:
		return ScopeSpaces, true
	}
	return "", false
}

func inScope(scope string, st Status) bool {
	switch scope {
	case ScopeProjects:
		return st.Space == ""
	case ScopeSpaces:
		return st.Space != ""
	}
	return true
}

// Candidate is one project whose retention has elapsed, and what happened to it.
type Candidate struct {
	Status
	IdleDays int    `json:"idle_days"`
	Outcome  string `json:"outcome"`
	Reason   string `json:"reason,omitempty"`
}

// Report is the result of one dormancy sweep.
type Report struct {
	At time.Time `json:"at"`
	// Enabled is the instance switch at the time of the sweep. DryRun is true for
	// a sweep someone asked for as a preview; it drops nothing even when enabled.
	Enabled bool `json:"enabled"`
	DryRun  bool `json:"dry_run"`
	// Scope is which projects the sweep looked at: all, projects or spaces.
	Scope string `json:"scope"`
	// Checked is how many indexed projects in scope were looked at.
	Checked      int         `json:"checked"`
	WouldGo      int         `json:"would_go_dormant"`
	WentDormant  int         `json:"went_dormant"`
	Skipped      int         `json:"skipped"`
	Candidates   []Candidate `json:"candidates"`
	Truncated    bool        `json:"truncated,omitempty"`
	ForgotMarker []string    `json:"forgot_missing,omitempty"`
}

// SweepOptions controls one sweep.
type SweepOptions struct {
	// DryRun previews: nothing is dropped, recorded or stored, whatever the
	// instance switch says.
	DryRun bool
	// Scope limits the sweep to standalone projects or to space checkouts; empty
	// means all. The copy-source rule still counts every project.
	Scope string
}

// Running describes the sweep that is in progress.
type Running struct {
	StartedAt time.Time `json:"started_at"`
	DryRun    bool      `json:"dry_run"`
	Scope     string    `json:"scope"`
}

var (
	runMu      sync.Mutex
	running    *Running
	background atomic.Bool
)

// Current returns the sweep in progress, or false when none is running.
func Current() (Running, bool) {
	runMu.Lock()
	defer runMu.Unlock()
	if running == nil {
		return Running{}, false
	}
	return *running, true
}

func setRunning(r *Running) {
	runMu.Lock()
	running = r
	runMu.Unlock()
}

// StartBackground runs one sweep on its own goroutine and returns at once. It
// returns false, starting nothing, while another sweep is running. done, when
// given, gets the finished report.
func StartBackground(now time.Time, opts SweepOptions, done func(Report)) bool {
	if !background.CompareAndSwap(false, true) {
		return false
	}
	if _, busy := Current(); busy {
		background.Store(false)
		return false
	}
	// Shown as running from this moment, before the goroutine takes the sweep lock.
	scope, _ := ParseScope(opts.Scope)
	setRunning(&Running{StartedAt: time.Now(), DryRun: opts.DryRun, Scope: scope})
	go func() {
		defer background.Store(false)
		defer func() {
			if rec := recover(); rec != nil {
				setRunning(nil)
				logger.Error("Dormancy sweep panicked", "panic", rec)
			}
		}()
		report := Sweep(now, opts)
		if done != nil {
			done(report)
		}
	}()
	return true
}

var (
	// busyReason is swapped by tests.
	busyReason = defaultBusyReason

	probeMu    sync.Mutex
	busyProbes []func(projectPath string) string

	sweepMu sync.Mutex
)

// RegisterBusyProbe adds a check the sweep runs before making a project dormant.
// A probe returns why the project is busy, or "". Packages retention cannot
// import (the MCP server's index jobs) register theirs at startup.
func RegisterBusyProbe(probe func(projectPath string) string) {
	probeMu.Lock()
	busyProbes = append(busyProbes, probe)
	probeMu.Unlock()
}

func defaultBusyReason(projectPath string, now time.Time) string {
	if reason := watcher.BusyReason(projectPath, now); reason != "" {
		return reason
	}
	if embedqueue.ProjectBusy(projectPath) {
		return "embedding in progress"
	}
	probeMu.Lock()
	probes := append([]func(string) string(nil), busyProbes...)
	probeMu.Unlock()
	for _, probe := range probes {
		if reason := probe(projectPath); reason != "" {
			return reason
		}
	}
	return ""
}

func dirExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// Sweep looks at every indexed project and finds the ones whose retention has
// elapsed. With dormancy enabled on this instance (and not a dry run) each one
// goes dormant: its index is dropped and it is marked so the next tool call
// wakes it. Otherwise the sweep is report-only.
//
// A project is never made dormant while it is busy (see watcher.BusyReason, a
// running embed job, a running index job), and when a repository has no indexed
// base clone its most recently active checkout is kept as the copy source for
// the others.
func Sweep(now time.Time, opts SweepOptions) Report {
	sweepMu.Lock()
	defer sweepMu.Unlock()
	scope, ok := ParseScope(opts.Scope)
	if !ok {
		scope = ScopeAll
	}
	setRunning(&Running{StartedAt: time.Now(), DryRun: opts.DryRun, Scope: scope})
	defer setRunning(nil)

	db.FlushProjectActivity()
	settings := LoadSettings()
	apply := settings.Enabled && !opts.DryRun
	report := Report{At: now, Enabled: settings.Enabled, DryRun: opts.DryRun, Scope: scope, Candidates: []Candidate{}}

	var projects []string
	for _, p := range purge.IndexedProjects() {
		// A space folder is never a project of its own, a missing folder belongs to
		// the deleted-project sweep, and a dormant project has nothing left to drop.
		if projectlinks.IsSpaceRoot(p) || !dirExists(p) || db.IsProjectDormant(p) {
			continue
		}
		projects = append(projects, p)
	}

	r := NewResolver(now)
	if !opts.DryRun {
		// Store the estimate once, so that later re-indexing (which rewrites
		// indexed_at) cannot keep moving an idle project's clock forward.
		seeded := false
		for _, p := range projects {
			if l := r.life[p]; l.LastActivity.IsZero() {
				if at, _ := r.ownActivity(p); !at.IsZero() {
					db.SeedProjectActivity(p, at)
					seeded = true
				}
			}
		}
		if seeded {
			r = NewResolver(now)
		}
	}

	statuses := make(map[string]Status, len(projects))
	var due []string
	for _, p := range projects {
		st := r.Status(p)
		statuses[p] = st
		if !inScope(scope, st) {
			continue
		}
		report.Checked++
		if st.Due(now) {
			due = append(due, p)
		}
	}
	// Every project counts here, in scope or not: a repository's copy source is
	// picked among all its checkouts.
	kept := copySources(projects, statuses, now)

	// Queue every project that is about to go dormant before the first one starts,
	// so the dashboard shows the sweep as "project N of M". One that turns out to
	// be busy when its turn comes is dropped from the queue.
	jobs := map[string]*purge.Job{}
	var going []string
	if apply {
		for _, p := range due {
			if !kept[p] {
				going = append(going, p)
			}
		}
		for i, j := range purge.Enqueue(purge.ReasonDormant, purge.ScopeIndex, going...) {
			jobs[going[i]] = j
		}
		defer func() {
			for _, j := range jobs {
				j.Drop()
			}
		}()
	}

	for _, p := range due {
		st := statuses[p]
		c := Candidate{Status: st, IdleDays: int(now.Sub(*st.LastActivity).Hours() / 24)}
		switch {
		case kept[p]:
			c.Outcome, c.Reason = OutcomeCopySource, "most recently active checkout of a repository with no indexed base clone"
			report.Skipped++
		default:
			if reason := busyReason(p, now); reason != "" {
				jobs[p].Drop()
				c.Outcome, c.Reason = OutcomeBusy, reason
				report.Skipped++
				break
			}
			if !apply {
				c.Outcome = OutcomeWouldGoDormant
				report.WouldGo++
				break
			}
			// One compaction after the sweep's last project, when it is worth one.
			last := len(going) > 0 && going[len(going)-1] == p
			if err := goDormant(p, st, now, jobs[p], last); err != nil {
				c.Outcome, c.Reason = OutcomeError, err.Error()
				report.Skipped++
				break
			}
			c.Outcome = OutcomeWentDormant
			c.Dormant, c.DormantSince, c.DaysUntilDormant = true, &now, nil
			report.WentDormant++
		}
		logCandidate(c, settings.Enabled, opts.DryRun)
		if len(report.Candidates) < maxReportCandidates {
			report.Candidates = append(report.Candidates, c)
		} else {
			report.Truncated = true
		}
	}

	if !opts.DryRun {
		// A dormant project whose folder is gone will never be woken; forget it.
		for _, p := range db.DormantProjects() {
			if !dirExists(p) {
				db.ClearProjectDormant(p)
				report.ForgotMarker = append(report.ForgotMarker, p)
			}
		}
		storeReport(report)
	}
	logger.Info("Dormancy sweep finished", "enabled", settings.Enabled, "dry_run", opts.DryRun, "scope", scope, "checked", report.Checked,
		"would_go_dormant", report.WouldGo, "went_dormant", report.WentDormant, "skipped", report.Skipped)
	if report.WentDormant > 0 {
		realtime.Notify(realtime.IndexCommitted | realtime.IndexHealth | realtime.WatchersChanged)
	}
	return report
}

func logCandidate(c Candidate, enabled, dryRun bool) {
	args := []any{
		"project", c.ProjectPath, "retention", c.Retention, "source", c.Source,
		"idle_days", c.IdleDays, "last_activity", c.LastActivity.Format(time.RFC3339), "estimated", c.ActivityEstimated,
	}
	switch c.Outcome {
	case OutcomeWentDormant:
		logger.Info("Project went dormant; index dropped, notes and memory kept", args...)
	case OutcomeWouldGoDormant:
		msg := "Project would go dormant (dormancy is off on this instance)"
		if enabled && dryRun {
			msg = "Project would go dormant (dry run)"
		}
		logger.Info(msg, args...)
	default:
		logger.Info("Project is past its retention but was kept", append(args, "outcome", c.Outcome, "reason", c.Reason)...)
	}
}

func goDormant(projectPath string, st Status, now time.Time, job *purge.Job, last bool) error {
	opts := []purge.Option{purge.Because(purge.ReasonDormant)}
	if job != nil {
		opts = append(opts, purge.ForJob(job))
	}
	if last {
		opts = append(opts, purge.ThenCompactIfWorthIt())
	}
	if err := purge.IndexOnly(projectPath, opts...); err != nil {
		return err
	}
	detail := "retention " + st.Retention + " (" + st.Source + "), last activity " + st.LastActivity.Format(time.RFC3339)
	return db.MarkProjectDormant(projectPath, now, detail)
}

// copySources returns the projects that must stay indexed so their repository
// keeps a copy source: for each repository with two or more known checkouts
// (indexed or dormant) and no indexed base clone that is staying, the most
// recently active indexed checkout. A repository with a single checkout has
// nothing to copy to, so the rule does not apply to it.
func copySources(projects []string, statuses map[string]Status, now time.Time) map[string]bool {
	type repo struct {
		members []string
		known   int
		hasBase bool
	}
	repos := map[string]*repo{}
	get := func(key string) *repo {
		if repos[key] == nil {
			repos[key] = &repo{}
		}
		return repos[key]
	}
	for _, p := range projects {
		g := get(RepoKey(p))
		g.members = append(g.members, p)
		g.known++
		if st := statuses[p]; st.BaseClone && !st.Due(now) {
			g.hasBase = true
		}
	}
	for _, p := range db.DormantProjects() {
		if dirExists(p) {
			get(RepoKey(p)).known++
		}
	}
	kept := map[string]bool{}
	for _, g := range repos {
		if g.hasBase || g.known < 2 || len(g.members) == 0 {
			continue
		}
		sort.SliceStable(g.members, func(a, b int) bool {
			ta, tb := statuses[g.members[a]].LastActivity, statuses[g.members[b]].LastActivity
			if ta == nil || tb == nil {
				return ta != nil
			}
			return ta.After(*tb)
		})
		kept[g.members[0]] = true
	}
	return kept
}

func storeReport(report Report) {
	b, err := json.Marshal(report)
	if err != nil {
		return
	}
	if err := db.SetSetting(settingLastReport, string(b)); err != nil {
		logger.Warn("Failed to store dormancy report", "error", err)
	}
	realtime.Notify(realtime.Settings)
}

// LastReport returns the most recent stored sweep report, or false when no sweep
// has run on this instance yet.
func LastReport() (Report, bool) {
	raw := db.GetSetting(settingLastReport, "")
	if raw == "" {
		return Report{}, false
	}
	var report Report
	if json.Unmarshal([]byte(raw), &report) != nil {
		return Report{}, false
	}
	if report.Candidates == nil {
		report.Candidates = []Candidate{}
	}
	return report, true
}

// RunScheduled is the background entry point: one sweep at the current time.
func RunScheduled() {
	defer func() {
		if rec := recover(); rec != nil {
			logger.Error("Dormancy sweep panicked", "panic", rec)
		}
	}()
	Sweep(time.Now(), SweepOptions{})
}
