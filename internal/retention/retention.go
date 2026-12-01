// Package retention decides how long a project may go without activity before it
// goes dormant, and runs the dormancy sweep. See GLOSSARY.md for the terms
// (project, space, base clone, activity, retention, dormant project, wake) and
// docs/adr/0001 for why going dormant drops the index and never notes or memory.
package retention

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/projectlinks"
	"github.com/coma-toast/ast-context-cache/internal/repokey"
)

// Settings keys (usage.db settings table) and their environment overrides. All
// are per instance.
const (
	// SettingEnabled switches dormancy on. Off (the default) is report-first: the
	// sweep records and logs what it would make dormant and drops nothing.
	SettingEnabled = "dormancy_enabled"
	EnvEnabled     = "AST_DORMANCY_ENABLED"
	// SettingDefault, SettingPinned and SettingBaseClone hold a retention each:
	// a number of days, or "never".
	SettingDefault   = "retention_default"
	EnvDefault       = "AST_RETENTION_DEFAULT"
	SettingPinned    = "retention_pinned"
	EnvPinned        = "AST_RETENTION_PINNED"
	SettingBaseClone = "retention_base_clone"
	EnvBaseClone     = "AST_RETENTION_BASE_CLONE"
	// SettingBaseCloneRoots lists extra directories whose direct children are
	// base clones (JSON array, or one path per line).
	SettingBaseCloneRoots = "base_clone_roots"
	EnvBaseCloneRoots     = "AST_BASE_CLONE_ROOTS"
	settingLastReport     = "dormancy_last_report"
)

// Built-in defaults, shipped the same on every instance.
const (
	DefaultDays       = 14
	DefaultPinnedDays = 90
)

// Where a project's retention came from.
const (
	SourceDefault   = "default"
	SourcePinned    = "pinned"
	SourceBaseClone = "base_clone"
	SourceSpace     = "space"
	SourceExplicit  = "explicit"
)

const neverLabel = "never"

// Retention is how long a project may go without activity before it goes
// dormant: a number of days, or never.
type Retention struct {
	Never bool
	Days  int
}

// Never is the retention that keeps a project indexed indefinitely.
var Never = Retention{Never: true}

// Days returns a retention of n days.
func Days(n int) Retention { return Retention{Days: n} }

// String is the stored and displayed form: "never" or the number of days.
func (r Retention) String() string {
	if r.Never {
		return neverLabel
	}
	return strconv.Itoa(r.Days)
}

// Duration is the retention as a duration; it is meaningless for Never.
func (r Retention) Duration() time.Duration { return time.Duration(r.Days) * 24 * time.Hour }

// MaxDays bounds a retention so a typo cannot overflow a duration.
const MaxDays = 36500

// Parse reads "never" or a positive number of days ("30", "30d").
func Parse(s string) (Retention, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	if s == neverLabel {
		return Never, nil
	}
	n, err := strconv.Atoi(strings.TrimSuffix(s, "d"))
	if err != nil || n <= 0 || n > MaxDays {
		return Retention{}, errs.NewCode(errs.CodeInvalidInput, `retention must be a number of days (1 or more) or "never"`, "value", s)
	}
	return Days(n), nil
}

// ParseArg reads a retention given as a JSON value: a number of days, or a string
// Parse accepts.
func ParseArg(v interface{}) (Retention, error) {
	switch x := v.(type) {
	case string:
		return Parse(x)
	case float64:
		if x != math.Trunc(x) {
			return Retention{}, errs.NewCode(errs.CodeInvalidInput, "retention days must be a whole number")
		}
		return Parse(strconv.Itoa(int(x)))
	case int:
		return Parse(strconv.Itoa(x))
	}
	return Retention{}, errs.NewCode(errs.CodeInvalidInput, `retention must be a number of days or "never"`)
}

// Settings is one instance's dormancy configuration.
type Settings struct {
	Enabled        bool      `json:"enabled"`
	Default        Retention `json:"-"`
	Pinned         Retention `json:"-"`
	BaseClone      Retention `json:"-"`
	BaseCloneRoots []string  `json:"base_clone_roots"`
}

// MarshalJSON renders retentions in their string form.
func (s Settings) MarshalJSON() ([]byte, error) {
	roots := s.BaseCloneRoots
	if roots == nil {
		roots = []string{}
	}
	return json.Marshal(map[string]interface{}{
		"enabled":              s.Enabled,
		"retention_default":    s.Default.String(),
		"retention_pinned":     s.Pinned.String(),
		"retention_base_clone": s.BaseClone.String(),
		"base_clone_roots":     roots,
	})
}

func settingRetention(key, env string, def Retention) Retention {
	for _, raw := range []string{os.Getenv(env), db.GetSetting(key, "")} {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		// Same rule as db.SettingInt: a value that is set but invalid yields the
		// default instead of falling through to the next source.
		if r, err := Parse(raw); err == nil {
			return r
		}
		return def
	}
	return def
}

// LoadSettings reads the instance's dormancy settings: environment first, then
// the settings table, then the built-in defaults.
func LoadSettings() Settings {
	return Settings{
		Enabled:        db.SettingBool(SettingEnabled, EnvEnabled, false),
		Default:        settingRetention(SettingDefault, EnvDefault, Days(DefaultDays)),
		Pinned:         settingRetention(SettingPinned, EnvPinned, Days(DefaultPinnedDays)),
		BaseClone:      settingRetention(SettingBaseClone, EnvBaseClone, Never),
		BaseCloneRoots: baseCloneRoots(),
	}
}

func baseCloneRoots() []string {
	raw := strings.TrimSpace(os.Getenv(EnvBaseCloneRoots))
	if raw == "" {
		raw = strings.TrimSpace(db.GetSetting(SettingBaseCloneRoots, ""))
	}
	return ParseRoots(raw)
}

// ParseRoots reads a list of directories given as a JSON array or as paths
// separated by newlines, commas or the OS path-list separator. "~" expands to
// the home directory.
func ParseRoots(raw string) []string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	var parts []string
	if strings.HasPrefix(raw, "[") {
		if json.Unmarshal([]byte(raw), &parts) != nil {
			return nil
		}
	} else {
		parts = strings.FieldsFunc(raw, func(r rune) bool { return r == '\n' || r == ',' || r == os.PathListSeparator })
	}
	var out []string
	seen := map[string]bool{}
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "~" || strings.HasPrefix(p, "~/") {
			if home, err := os.UserHomeDir(); err == nil {
				p = filepath.Join(home, strings.TrimPrefix(p, "~"))
			}
		}
		if p == "" || !filepath.IsAbs(p) {
			continue
		}
		p = filepath.Clean(p)
		if !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	return out
}

// repoFacts are the git facts about a path the rules need. Resolving them runs
// git, so they are cached for longer than repokey's own cache: a project's main
// worktree does not change while the server runs.
type repoFacts struct {
	at   time.Time
	key  string
	main bool
}

const repoFactsTTL = 10 * time.Minute

var (
	repoMu    sync.Mutex
	repoCache = map[string]repoFacts{}
)

// ResetCaches clears cached git facts (tests, and after settings change).
func ResetCaches() {
	repoMu.Lock()
	repoCache = map[string]repoFacts{}
	repoMu.Unlock()
}

func factsFor(projectPath string) repoFacts {
	repoMu.Lock()
	f, ok := repoCache[projectPath]
	repoMu.Unlock()
	if ok && time.Since(f.at) < repoFactsTTL {
		return f
	}
	f = repoFacts{at: time.Now(), key: repokey.Key(projectPath)}
	real := projectPath
	if r, err := filepath.EvalSymlinks(projectPath); err == nil {
		real = r
	}
	// repokey.Key is the repository's common git dir. For the main worktree that
	// is its own .git directory; a linked worktree's lives elsewhere.
	f.main = f.key == filepath.Join(real, ".git")
	repoMu.Lock()
	repoCache[projectPath] = f
	repoMu.Unlock()
	return f
}

// RepoKey is the identity shared by every checkout of one repository.
func RepoKey(projectPath string) string { return factsFor(projectPath).key }

// spaceOf returns the space folder that holds projectPath as one of its
// checkouts, or "".
func spaceOf(projectPath string) string {
	dir := filepath.Dir(projectPath)
	if dir == projectPath || dir == "" {
		return ""
	}
	for _, k := range projectlinks.SpaceCheckouts(dir) {
		if k == projectPath {
			return projectlinks.NormalizePath(dir)
		}
	}
	return ""
}

// IsBaseClone reports whether projectPath is a base clone: the main worktree of
// its repository (its own .git directory is the repository's common git dir)
// that is not a checkout inside a space, or any direct child of one of roots.
//
// The rule follows git instead of a path convention, so ~/git/<repo> on a Mac and
// /home/paperclip/git/<repo> on the Paperclip host both match with no
// configuration. roots (the base_clone_roots setting) covers layouts the rule
// misses, such as bare repositories whose every checkout is a linked worktree.
func IsBaseClone(projectPath string, roots []string) bool {
	parent := filepath.Dir(projectPath)
	for _, r := range roots {
		if parent == r {
			return true
		}
	}
	if spaceOf(projectPath) != "" {
		return false
	}
	return factsFor(projectPath).main
}
