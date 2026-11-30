package retention

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

func TestParse(t *testing.T) {
	for in, want := range map[string]Retention{
		"never": Never, " NEVER ": Never, "14": Days(14), "30d": Days(30), "1": Days(1),
	} {
		got, err := Parse(in)
		require.NoError(t, err, in)
		assert.Equal(t, want, got, in)
	}
	for _, bad := range []string{"", "0", "-3", "forever", "1.5", "99999999"} {
		_, err := Parse(bad)
		assert.Error(t, err, bad)
	}
	assert.Equal(t, "never", Never.String())
	assert.Equal(t, "14", Days(14).String())

	got, err := ParseArg(float64(45))
	require.NoError(t, err)
	assert.Equal(t, Days(45), got)
	_, err = ParseArg(1.5)
	assert.Error(t, err)
	_, err = ParseArg(true)
	assert.Error(t, err)
}

// The defaults every instance ships with: 14 days unpinned, 90 pinned, never for
// base clones, and dormancy switched off.
func TestDefaultSettings(t *testing.T) {
	newWorld(t)
	s := LoadSettings()
	assert.False(t, s.Enabled, "dormancy is report-first until switched on")
	assert.Equal(t, Days(14), s.Default)
	assert.Equal(t, Days(90), s.Pinned)
	assert.Equal(t, Never, s.BaseClone)
	assert.Empty(t, s.BaseCloneRoots)

	require.NoError(t, db.SetSetting(SettingDefault, "21"))
	require.NoError(t, db.SetSetting(SettingPinned, "never"))
	require.NoError(t, db.SetSetting(SettingBaseClone, "365"))
	s = LoadSettings()
	assert.Equal(t, Days(21), s.Default)
	assert.Equal(t, Never, s.Pinned)
	assert.Equal(t, Days(365), s.BaseClone)

	// The environment wins over the stored setting; a bad value falls back to the default.
	t.Setenv(EnvDefault, "7")
	assert.Equal(t, Days(7), LoadSettings().Default)
	t.Setenv(EnvDefault, "soon")
	assert.Equal(t, Days(14), LoadSettings().Default)
}

func TestBaseCloneRule(t *testing.T) {
	w := newWorld(t)
	base := w.baseClone("api")
	space := w.space("task")
	wt := w.checkout(base, space)
	// A full clone made directly inside a space is that repository's main
	// worktree, but it is a space checkout, not a base clone.
	cloneInSpace := w.cloneAt(filepath.Join(space, "web"))
	plain := filepath.Join(w.root, "notes")
	writeGo(t, filepath.Join(plain, "a.go"), "A")

	assert.True(t, IsBaseClone(base, nil), "the main worktree outside any space is the base clone")
	assert.False(t, IsBaseClone(wt, nil), "a linked worktree is never a base clone")
	assert.False(t, IsBaseClone(cloneInSpace, nil), "a main worktree inside a space folder is a space checkout")
	assert.False(t, IsBaseClone(plain, nil), "a folder that is not a git checkout is not a base clone")

	// base_clone_roots covers layouts the git rule misses.
	assert.True(t, IsBaseClone(plain, []string{w.root}), "a direct child of an extra root is a base clone")
	assert.False(t, IsBaseClone(wt, []string{w.root}), "only direct children of the root count")

	assert.Equal(t, RepoKey(base), RepoKey(wt), "a checkout and its base clone share a repository key")
	assert.NotEqual(t, RepoKey(base), RepoKey(cloneInSpace))
}

func TestParseRoots(t *testing.T) {
	t.Setenv("HOME", "/home/tester")
	assert.Equal(t, []string{"/srv/clones", "/home/tester/git"}, ParseRoots(`["/srv/clones", "~/git", "relative/skipped", "/srv/clones/"]`))
	assert.Equal(t, []string{"/a", "/b"}, ParseRoots("/a\n/b,/a"))
	assert.Nil(t, ParseRoots("  "))
}

// The resolution order, one rule at a time. Each case changes one thing and
// states which rule now wins.
func TestRetentionResolutionOrder(t *testing.T) {
	w := newWorld(t)
	api := w.baseClone("api")
	web := w.baseClone("web")
	space := w.space("task")
	apiWT := w.checkout(api, space)
	webWT := w.checkout(web, space)
	status := func(p string) Status { return StatusFor(p, testNow) }

	// 6. Nothing set: the instance default.
	st := status(apiWT)
	assert.Equal(t, "14", st.Retention)
	assert.Equal(t, SourceDefault, st.Source)
	assert.Equal(t, space, st.Space)
	assert.False(t, st.BaseClone)

	// 2. A base clone defaults to never.
	st = status(api)
	assert.Equal(t, "never", st.Retention)
	assert.Equal(t, SourceBaseClone, st.Source)
	assert.True(t, st.BaseClone)
	assert.Nil(t, st.DaysUntilDormant)

	// 5. A pin on the space folder covers its checkouts.
	require.NoError(t, db.TogglePinnedProject(space, true))
	st = status(webWT)
	assert.Equal(t, "90", st.Retention)
	assert.Equal(t, SourceSpace, st.Source)
	assert.Equal(t, space, st.SourcePath)

	// 4. A retention on the space folder beats the space's pin, and says who set it.
	require.NoError(t, Set(space, Days(60), "monica", "mcp", daysAgo(3)))
	st = status(webWT)
	assert.Equal(t, "60", st.Retention)
	assert.Equal(t, SourceSpace, st.Source)
	assert.Equal(t, space, st.SourcePath)
	assert.Equal(t, "monica", st.SetBy)
	assert.Equal(t, "mcp", st.SetVia)
	require.NotNil(t, st.SetAt)
	assert.True(t, daysAgo(3).Equal(*st.SetAt))

	// 3. A checkout's own pin beats anything set on the space.
	require.NoError(t, db.TogglePinnedProject(apiWT, true))
	st = status(apiWT)
	assert.Equal(t, "90", st.Retention)
	assert.Equal(t, SourcePinned, st.Source)
	assert.Empty(t, st.SourcePath)
	assert.Equal(t, "60", status(webWT).Retention, "the other checkout still follows the space")

	// 1. A checkout's own retention beats its pin and the space.
	require.NoError(t, Set(apiWT, Never, "jason", "dashboard", daysAgo(1)))
	st = status(apiWT)
	assert.Equal(t, "never", st.Retention)
	assert.Equal(t, SourceExplicit, st.Source)
	assert.Equal(t, "jason", st.SetBy)
	assert.Equal(t, "dashboard", st.SetVia)

	// 1 again: an explicit retention on a base clone beats the base-clone default.
	require.NoError(t, Set(api, Days(7), "jason", "cli", daysAgo(1)))
	st = status(api)
	assert.Equal(t, "7", st.Retention)
	assert.Equal(t, SourceExplicit, st.Source)

	// A pinned base clone keeps the base-clone default: rule 2 comes before rule 3.
	require.NoError(t, db.TogglePinnedProject(web, true))
	st = status(web)
	assert.Equal(t, "never", st.Retention)
	assert.Equal(t, SourceBaseClone, st.Source)

	// Clearing goes back down the list.
	require.NoError(t, Clear(apiWT, "jason", "dashboard", testNow))
	assert.Equal(t, SourcePinned, status(apiWT).Source)
	require.NoError(t, Clear(space, "jason", "dashboard", testNow))
	assert.Equal(t, "90", status(webWT).Retention, "back to the space's pin")
	require.NoError(t, db.TogglePinnedProject(space, false))
	assert.Equal(t, SourceDefault, status(webWT).Source)

	// A checkout in another space is never covered by this space.
	other := w.checkout(api, w.space("other"))
	require.NoError(t, Set(space, Never, "monica", "mcp", testNow))
	assert.Equal(t, SourceDefault, status(other).Source)
}

// Activity in any checkout of a space, or a tool call on the space folder,
// counts for every checkout in it.
func TestSpaceActivityCoversEveryCheckout(t *testing.T) {
	w := newWorld(t)
	api, web := w.baseClone("api"), w.baseClone("web")
	space := w.space("task")
	apiWT, webWT := w.checkout(api, space), w.checkout(web, space)
	lonely := w.checkout(api, w.space("elsewhere"))
	db.TouchProjectActivity(apiWT, daysAgo(20))
	db.TouchProjectActivity(webWT, daysAgo(2))
	db.TouchProjectActivity(lonely, daysAgo(20))

	st := StatusFor(apiWT, testNow)
	require.NotNil(t, st.LastActivity)
	assert.True(t, daysAgo(2).Equal(*st.LastActivity), "the sibling checkout's activity counts")
	assert.Equal(t, webWT, st.ActivityFrom)
	assert.False(t, st.Due(testNow))
	require.NotNil(t, st.DaysUntilDormant)
	assert.Equal(t, 12, *st.DaysUntilDormant)

	st = StatusFor(lonely, testNow)
	assert.True(t, daysAgo(20).Equal(*st.LastActivity), "a checkout in another space is on its own clock")
	assert.Empty(t, st.ActivityFrom)
	assert.True(t, st.Due(testNow))
	assert.Equal(t, 0, *st.DaysUntilDormant)

	// A tool call that names the space folder counts for all of its checkouts.
	db.TouchProjectActivity(space, daysAgo(1))
	st = StatusFor(apiWT, testNow)
	assert.True(t, daysAgo(1).Equal(*st.LastActivity))
	assert.Equal(t, space, st.ActivityFrom)

	// The space folder's own status reports its checkouts' activity.
	db.TouchProjectActivity(webWT, testNow.Add(-time.Hour))
	st = StatusFor(space, testNow)
	assert.True(t, testNow.Add(-time.Hour).Equal(*st.LastActivity))
}

// Until activity has been recorded, it is estimated from the index and the
// query log, and marked as an estimate.
func TestActivityIsEstimatedUntilRecorded(t *testing.T) {
	w := newWorld(t)
	p := w.checkout(w.baseClone("api"), w.space("task"))

	st := StatusFor(p, testNow)
	assert.Nil(t, st.LastActivity, "nothing indexed, nothing queried: unknown")
	assert.Nil(t, st.DaysUntilDormant)
	assert.False(t, st.Due(testNow), "a project with unknown activity never comes due")

	seedIndex(t, p, daysAgo(20))
	st = StatusFor(p, testNow)
	require.NotNil(t, st.LastActivity)
	assert.True(t, daysAgo(20).Equal(*st.LastActivity))
	assert.True(t, st.ActivityEstimated)
	assert.True(t, st.Due(testNow))

	// A newer query moves the estimate.
	_, err := db.DB.Exec(`INSERT INTO queries (timestamp, tool_name, project_path) VALUES (?, 'index_status', ?)`, daysAgo(5).Format(time.RFC3339), p)
	require.NoError(t, err)
	st = StatusFor(p, testNow)
	assert.True(t, daysAgo(5).Equal(*st.LastActivity))
	assert.True(t, st.ActivityEstimated)
	assert.Equal(t, 9, *st.DaysUntilDormant)

	// Recorded activity replaces the estimate for good.
	db.TouchProjectActivity(p, daysAgo(1))
	st = StatusFor(p, testNow)
	assert.True(t, daysAgo(1).Equal(*st.LastActivity))
	assert.False(t, st.ActivityEstimated)
}
