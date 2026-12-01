package retention

import (
	"math"
	"sort"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
)

// Status is everything the surfaces (index_status, dashboard, CLI) show about one
// project's retention.
type Status struct {
	ProjectPath string `json:"project_path"`
	// Retention is "never" or a number of days, as text.
	Retention string `json:"retention"`
	// Source says where the retention came from: default, pinned, base_clone,
	// space or explicit. SourcePath is the space folder when Source is space.
	Source     string `json:"source"`
	SourcePath string `json:"source_path,omitempty"`
	// SetBy, SetVia and SetAt describe an explicit retention (the project's own,
	// or its space's): who set it, through which surface, and when.
	SetBy  string     `json:"set_by,omitempty"`
	SetVia string     `json:"set_via,omitempty"`
	SetAt  *time.Time `json:"set_at,omitempty"`
	// LastActivity is the newest activity of the project, or of any checkout in
	// its space. ActivityEstimated is true until a file change or tool call has
	// been recorded; ActivityFrom names the path the time came from when it is
	// not the project itself.
	LastActivity      *time.Time `json:"last_activity,omitempty"`
	ActivityEstimated bool       `json:"last_activity_estimated,omitempty"`
	ActivityFrom      string     `json:"last_activity_from,omitempty"`
	// DaysUntilDormant is absent for a retention of never, for a dormant project
	// and when there is no activity to count from.
	DaysUntilDormant *int       `json:"days_until_dormant,omitempty"`
	Dormant          bool       `json:"dormant"`
	DormantSince     *time.Time `json:"dormant_since,omitempty"`
	Pinned           bool       `json:"pinned,omitempty"`
	BaseClone        bool       `json:"base_clone,omitempty"`
	Space            string     `json:"space,omitempty"`

	retention Retention
}

// RetentionValue is the resolved retention.
func (s Status) RetentionValue() Retention { return s.retention }

// Due reports whether the retention has elapsed at now.
func (s Status) Due(now time.Time) bool {
	if s.retention.Never || s.LastActivity == nil {
		return false
	}
	return !now.Before(s.LastActivity.Add(s.retention.Duration()))
}

// Resolver answers retention questions against one snapshot of settings, pins,
// stored lifecycle rows and the clock. Build one per request or sweep.
type Resolver struct {
	Now      time.Time
	Settings Settings

	life      map[string]db.ProjectLifecycle
	pinned    map[string]bool
	estimates map[string]time.Time
	spaces    map[string]string
	kids      map[string][]string
}

// NewResolver snapshots the stored state at now.
func NewResolver(now time.Time) *Resolver {
	r := &Resolver{
		Now:      now,
		Settings: LoadSettings(),
		life:     db.ListProjectLifecycles(),
		pinned:   map[string]bool{},
		spaces:   map[string]string{},
		kids:     map[string][]string{},
	}
	for _, p := range db.GetPinnedProjects() {
		r.pinned[p] = true
	}
	return r
}

func (r *Resolver) spaceOf(p string) string {
	if s, ok := r.spaces[p]; ok {
		return s
	}
	s := spaceOf(p)
	r.spaces[p] = s
	return s
}

func (r *Resolver) checkouts(space string) []string {
	if k, ok := r.kids[space]; ok {
		return k
	}
	k := projectlinks.SpaceCheckouts(space)
	r.kids[space] = k
	return k
}

// ownActivity is a project's recorded last activity, or the estimate when
// nothing is recorded yet.
func (r *Resolver) ownActivity(p string) (time.Time, bool) {
	if l := r.life[p]; !l.LastActivity.IsZero() {
		return l.LastActivity, l.ActivityEstimated
	}
	if r.estimates == nil {
		r.estimates = db.EstimateAllProjectActivity()
	}
	return r.estimates[p], true
}

// activity is the newest activity that counts for p: its own, its space
// folder's, or that of any checkout in the same space.
func (r *Resolver) activity(p string) (at time.Time, estimated bool, from string) {
	at, estimated = r.ownActivity(p)
	from = p
	consider := func(q string) {
		if t, est := r.ownActivity(q); t.After(at) {
			at, estimated, from = t, est, q
		}
	}
	space := r.spaceOf(p)
	if space == "" {
		// p may itself be a space folder: its checkouts' activity is its own.
		for _, k := range r.checkouts(p) {
			consider(k)
		}
		return at, estimated, from
	}
	consider(space)
	for _, k := range r.checkouts(space) {
		consider(k)
	}
	return at, estimated, from
}

func explicitRetention(l db.ProjectLifecycle) (Retention, bool) {
	if l.Retention == "" {
		return Retention{}, false
	}
	ret, err := Parse(l.Retention)
	return ret, err == nil
}

// Status resolves p's retention. The first rule that matches wins:
//
//  1. an explicit retention on the project
//  2. the project is a base clone
//  3. the project is pinned
//  4. an explicit retention on the project's space folder
//  5. the project's space folder is pinned
//  6. the instance default
//
// So a checkout's own retention or pin beats its space's, and a base clone keeps
// its long default unless someone sets a retention on it directly.
func (r *Resolver) Status(p string) Status {
	own := r.life[p]
	st := Status{ProjectPath: p, Pinned: r.pinned[p], Space: r.spaceOf(p)}
	st.BaseClone = IsBaseClone(p, r.Settings.BaseCloneRoots)
	setBy := func(l db.ProjectLifecycle) {
		st.SetBy, st.SetVia = l.RetentionSetBy, l.RetentionSetVia
		if !l.RetentionSetAt.IsZero() {
			t := l.RetentionSetAt
			st.SetAt = &t
		}
	}
	spaceLife := r.life[st.Space]
	if ret, ok := explicitRetention(own); ok {
		st.retention, st.Source = ret, SourceExplicit
		setBy(own)
	} else if st.BaseClone {
		st.retention, st.Source = r.Settings.BaseClone, SourceBaseClone
	} else if st.Pinned {
		st.retention, st.Source = r.Settings.Pinned, SourcePinned
	} else if ret, ok := explicitRetention(spaceLife); ok && st.Space != "" {
		st.retention, st.Source, st.SourcePath = ret, SourceSpace, st.Space
		setBy(spaceLife)
	} else if st.Space != "" && r.pinned[st.Space] {
		st.retention, st.Source, st.SourcePath = r.Settings.Pinned, SourceSpace, st.Space
	} else {
		st.retention, st.Source = r.Settings.Default, SourceDefault
	}
	st.Retention = st.retention.String()

	if at, est, from := r.activity(p); !at.IsZero() {
		st.LastActivity, st.ActivityEstimated = &at, est
		if from != p {
			st.ActivityFrom = from
		}
	}
	if !own.DormantAt.IsZero() {
		t := own.DormantAt
		st.Dormant, st.DormantSince = true, &t
	}
	if !st.Dormant && !st.retention.Never && st.LastActivity != nil {
		left := st.LastActivity.Add(st.retention.Duration()).Sub(r.Now)
		days := int(math.Ceil(left.Hours() / 24))
		if days < 0 {
			days = 0
		}
		st.DaysUntilDormant = &days
	}
	return st
}

// StatusFor resolves one project at now.
func StatusFor(projectPath string, now time.Time) Status {
	return NewResolver(now).Status(projectPath)
}

// DormantStatuses lists every dormant project, sorted by path.
func (r *Resolver) DormantStatuses() []Status {
	out := []Status{}
	for _, p := range db.DormantProjects() {
		out = append(out, r.Status(p))
	}
	sort.Slice(out, func(a, b int) bool { return out[a].ProjectPath < out[b].ProjectPath })
	return out
}

// Set stores an explicit retention for a project or space folder and records who
// set it, through which surface (mcp, dashboard, cli), and when.
func Set(projectPath string, ret Retention, actor, via string, now time.Time) error {
	return db.SetProjectRetention(projectPath, ret.String(), actor, via, now)
}

// Clear removes an explicit retention so the defaults apply again. The change is
// recorded the same way as Set.
func Clear(projectPath, actor, via string, now time.Time) error {
	return db.SetProjectRetention(projectPath, "", actor, via, now)
}
