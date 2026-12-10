package codec

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
)

func TestStorePersistenceAcrossRestart(t *testing.T) {
	dbtest.Init(t)

	const sid = "sess-persist-1"
	const project = "/tmp/demo"
	paths1 := []string{
		"internal/dashboard/components/metrics.go",
		"internal/dashboard/components/health.go",
		"internal/dashboard/components/wal_ui.go",
		"internal/dashboard/components/charts.go",
		"internal/dashboard/components/stats.go",
		"internal/dashboard/components/recent.go",
		"internal/dashboard/components/memory.go",
		"internal/dashboard/components/settings.go",
	}
	doc1 := strings.Join([]string{
		`### internal/dashboard/components/metrics.go:1-20`,
		"\t\"github.com/coma-toast/ast-context-cache/internal/db\"",
		"\t\"github.com/coma-toast/ast-context-cache/internal/errs\"",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed query\", err)\n\t}",
		`### internal/dashboard/components/health.go:1-20`,
		"\t\"github.com/coma-toast/ast-context-cache/internal/db\"",
		"\t\"github.com/coma-toast/ast-context-cache/internal/errs\"",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed query\", err)\n\t}",
	}, "\n")

	s1 := NewStore()
	enc1, delta1, stats1, err := s1.ObserveAndEncode(sid, project, paths1, doc1)
	require.NoError(t, err)
	require.NotEmpty(t, delta1)
	require.Greater(t, stats1.EntriesTotal, 0)
	assert.True(t, strings.HasPrefix(enc1, delta1))

	dec1, changed, err := s1.DecodeForSession(sid, strings.TrimPrefix(enc1, delta1))
	require.NoError(t, err)
	assert.True(t, changed)
	assert.Equal(t, doc1, dec1)

	snap1, ok, err := s1.SnapshotForSession(sid)
	require.NoError(t, err)
	require.True(t, ok)

	// Simulate server restart: fresh Store instance reading the same SQLite database.
	s2 := NewStore()
	snap2, ok, err := s2.SnapshotForSession(sid)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, snap1.Entries, snap2.Entries)
	assert.Equal(t, snap1.EmittedCount, snap2.EmittedCount)

	// Same input in turn 2 must NOT re-emit already-emitted legend entries.
	enc2, delta2, stats2, err := s2.ObserveAndEncode(sid, project, paths1, doc1)
	require.NoError(t, err)
	assert.Empty(t, delta2)
	assert.Equal(t, 0, stats2.DeltaEntries)
	assert.Equal(t, strings.TrimPrefix(enc1, delta1), enc2)

	dec2, changed2, err := s2.DecodeForSession(sid, enc2)
	require.NoError(t, err)
	assert.True(t, changed2)
	assert.Equal(t, doc1, dec2)

	st := s2.Stats()
	assert.Equal(t, 1, st.ActiveSessions)
	assert.Equal(t, snap1.EmittedCount, st.TotalEntries)
	assert.Equal(t, AlphabetHybrid, st.Alphabet)
}

func TestStoreHandoffResolutionAndJSONDecode(t *testing.T) {
	dbtest.Init(t)

	_, err := db.ContextDB.Exec(`INSERT INTO handoff_trees (tree_id, root_session_id, project_path, created_at, last_access_at)
		VALUES ('hft_1', 'parent-root-1', '/tmp/p', datetime('now'), datetime('now'))`)
	require.NoError(t, err)
	_, err = db.ContextDB.Exec(`INSERT INTO handoffs (ref, tree_id, parent_session_id, depth, mode, label, brief, project_path, child_count, created_at, last_access_at)
		VALUES ('hof_1', 'hft_1', 'parent-root-1', 1, 'fresh', 'l', 'b', '/tmp/p', 1, datetime('now'), datetime('now'))`)
	require.NoError(t, err)
	_, err = db.ContextDB.Exec(`INSERT INTO handoff_children (child_session_id, handoff_ref, tree_id, status)
		VALUES ('hof_1.c1', 'hof_1', 'hft_1', 'open')`)
	require.NoError(t, err)

	s := NewStore()
	assert.Equal(t, "parent-root-1", s.ResolveSessionKey("hof_1.c1"))
	assert.Equal(t, "unlinked-sess", s.ResolveSessionKey("unlinked-sess"))

	paths := make([]string, 0, 12)
	for i := 0; i < 12; i++ {
		paths = append(paths, fmt.Sprintf("internal/contextnotes/file_%d.go", i))
	}
	doc := strings.Join([]string{
		"internal/contextnotes/file_0.go",
		"internal/contextnotes/file_1.go",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed to load\", err)\n\t}",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed to load\", err)\n\t}",
	}, "\n")

	rootKey := s.ResolveSessionKey("parent-root-1")
	enc, delta, _, err := s.ObserveAndEncode(rootKey, "/tmp/p", paths, doc)
	require.NoError(t, err)
	require.NotEmpty(t, delta)

	snap, ok, err := s.SnapshotForSession(s.ResolveSessionKey("hof_1.c1"))
	require.NoError(t, err)
	require.True(t, ok)
	cb := LoadSnapshot(snap)

	symPath := cb.EncodePath("internal/contextnotes/file_0.go")
	require.NotEqual(t, "internal/contextnotes/file_0.go", symPath)
	bodyOnly := strings.TrimPrefix(enc, delta)

	args := map[string]any{
		"file":   symPath,
		"nested": map[string]any{"patch": bodyOnly},
		"items":  []any{symPath, 42, true},
	}
	decodedArgs, changed, err := s.DecodeJSONArgs(s.ResolveSessionKey("hof_1.c1"), args)
	require.NoError(t, err)
	assert.True(t, changed)
	assert.Equal(t, "internal/contextnotes/file_0.go", decodedArgs["file"])
	assert.Equal(t, doc, decodedArgs["nested"].(map[string]any)["patch"])
	assert.Equal(t, []any{"internal/contextnotes/file_0.go", 42, true}, decodedArgs["items"])
	// Original map must not be mutated in place.
	assert.Equal(t, symPath, args["file"])

	// Unmodified args return changed=false without error.
	plain := map[string]any{"query": "LoadLimits"}
	gotPlain, changedPlain, err := s.DecodeJSONArgs(rootKey, plain)
	require.NoError(t, err)
	assert.False(t, changedPlain)
	assert.Equal(t, plain, gotPlain)
}

func TestStoreConcurrentAccessRace(t *testing.T) {
	dbtest.Init(t)
	s := NewStore()

	paths := []string{
		"internal/dashboard/components/metrics.go",
		"internal/dashboard/components/health.go",
		"internal/dashboard/components/wal_ui.go",
		"internal/dashboard/components/charts.go",
		"internal/dashboard/components/stats.go",
		"internal/dashboard/components/recent.go",
		"internal/dashboard/components/memory.go",
		"internal/dashboard/components/settings.go",
	}
	doc := "\t\"github.com/coma-toast/ast-context-cache/internal/db\"\n\t\"github.com/coma-toast/ast-context-cache/internal/db\"\n"

	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			sid := fmt.Sprintf("race-sess-%d", id%2)
			for step := 0; step < 5; step++ {
				enc, delta, _, err := s.ObserveAndEncode(sid, "/tmp/p", paths, doc)
				assert.NoError(t, err)
				body := strings.TrimPrefix(enc, delta)
				dec, _, err := s.DecodeForSession(sid, body)
				assert.NoError(t, err)
				assert.Equal(t, doc, dec)
				_, _, err = s.SnapshotForSession(sid)
				assert.NoError(t, err)
				_ = s.Stats()
			}
		}(g)
	}
	wg.Wait()
}

func TestStoreRepoManifestPersistenceAndRestart(t *testing.T) {
	dbtest.Init(t)

	proj := t.TempDir()
	manifestYAML := `version: 1
auto_templates: true
patterns:
  - symbol: "网"
    template: "func $1(w http.ResponseWriter, r *http.Request)"
  - symbol: "标"
    template: "\tw.Header().Set(\"Content-Type\", \"application/json\")"
`
	require.NoError(t, os.WriteFile(filepath.Join(proj, ".ast-codec.yaml"), []byte(manifestYAML), 0o644))

	doc := `func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
}
func handleStatus(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
}
`
	s1 := NewStore()
	enc, delta, stats, err := s1.ObserveAndEncode("sess-manifest-1", proj, nil, doc)
	require.NoError(t, err)
	assert.Contains(t, delta, "网($1)=")
	assert.Contains(t, enc, "网(handleHealth) {")
	assert.Contains(t, enc, "标")
	assert.GreaterOrEqual(t, stats.EntriesTotal, 2)

	// Fresh Store simulating server restart reloads KindTemplate + Arity cleanly from SQLite.
	s2 := NewStore()
	snap, ok, err := s2.SnapshotForSession("sess-manifest-1")
	require.NoError(t, err)
	require.True(t, ok)

	foundTmpl := false
	for _, e := range snap.Entries {
		if e.Symbol == "网" {
			assert.Equal(t, KindTemplate, e.Kind)
			assert.Equal(t, 1, e.Arity)
			foundTmpl = true
		}
	}
	assert.True(t, foundTmpl, "expected persisted template entry with Arity=1 after restart")

	bodyOnly := strings.TrimPrefix(enc, delta)
	dec, changed, err := s2.DecodeForSession("sess-manifest-1", bodyOnly)
	require.NoError(t, err)
	assert.True(t, changed)
	assert.Equal(t, doc, dec)

	// Tool JSON decoding also expands template calls after restart.
	args, changedArgs, err := s2.DecodeJSONArgs("sess-manifest-1", map[string]any{
		"content": "网(handleNew) {\n标\n}",
	})
	require.NoError(t, err)
	assert.True(t, changedArgs)
	assert.Equal(t, "func handleNew(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n}", args["content"])

	// Broken YAML manifest fails open without failing ObserveAndEncode.
	badProj := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(badProj, ".ast-codec.yaml"), []byte("version: [broken"), 0o644))
	encBad, _, _, err := s2.ObserveAndEncode("sess-manifest-bad", badProj, nil, "hello world")
	require.NoError(t, err)
	assert.Equal(t, "hello world", encBad)
}

func TestStoreChildSessionReceivesFullLegend(t *testing.T) {
	dbtest.Init(t)
	s := NewStore()

	paths := make([]string, 0, 12)
	for i := 0; i < 12; i++ {
		paths = append(paths, fmt.Sprintf("internal/contextnotes/file_%d.go", i))
	}
	doc1 := strings.Join([]string{
		"internal/contextnotes/file_0.go",
		"internal/contextnotes/file_1.go",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed to load\", err)\n\t}",
		"\tif err != nil {\n\t\treturn nil, errs.WrapMessage(\"failed to load\", err)\n\t}",
	}, "\n")

	// Parent populates the root codebook and advances parent's emittedCount.
	_, parentDelta, parentStats, err := s.ObserveAndEncodeForCaller("parent-root", "parent-root", "/tmp/p", paths, doc1)
	require.NoError(t, err)
	require.NotEmpty(t, parentDelta)
	require.Greater(t, parentStats.EntriesTotal, 0)

	// Fresh child without SeedCallerLegend receives the full legend on its first ObserveAndEncodeForCaller call,
	// without advancing parent's cursor, and receives no duplicate legend on a second call with the same entries.
	encChild1, childDelta1, stChild1, err := s.ObserveAndEncodeForCaller("hof_1.c1", "parent-root", "/tmp/p", paths, doc1)
	require.NoError(t, err)
	assert.Contains(t, childDelta1, "[codec:")
	assert.Equal(t, parentStats.EntriesTotal, stChild1.DeltaEntries)
	dec1, changed1, err := s.DecodeForSession("parent-root", strings.TrimPrefix(encChild1, childDelta1))
	require.NoError(t, err)
	assert.True(t, changed1)
	assert.Equal(t, doc1, dec1)

	_, childDelta2, stChild2, err := s.ObserveAndEncodeForCaller("hof_1.c1", "parent-root", "/tmp/p", paths, doc1)
	require.NoError(t, err)
	assert.Empty(t, childDelta2)
	assert.Equal(t, 0, stChild2.DeltaEntries)

	// Fresh child seeded via SeedCallerLegend gets the active full legend upfront,
	// and subsequent ObserveAndEncodeForCaller with only existing entries emits empty delta,
	// while newly mined entries emit only the delta.
	seeded := s.SeedCallerLegend("hof_1.c2", "parent-root", false)
	assert.Contains(t, seeded, "[codec:")
	_, c2DeltaSame, _, err := s.ObserveAndEncodeForCaller("hof_1.c2", "parent-root", "/tmp/p", paths, doc1)
	require.NoError(t, err)
	assert.Empty(t, c2DeltaSame)

	extraPaths := append([]string(nil), paths...)
	for i := 0; i < 8; i++ {
		extraPaths = append(extraPaths, fmt.Sprintf("internal/contextnotes/subdir/nested_%d.go", i))
	}
	doc2 := doc1 + "\ninternal/contextnotes/subdir/nested_0.go\n\treturn fmt.Errorf(\"unexpected storage state encountered during replay\")\n\treturn fmt.Errorf(\"unexpected storage state encountered during replay\")\n"
	_, c2DeltaNew, stC2New, err := s.ObserveAndEncodeForCaller("hof_1.c2", "parent-root", "/tmp/p", extraPaths, doc2)
	require.NoError(t, err)
	if stC2New.EntriesTotal > parentStats.EntriesTotal {
		assert.NotEmpty(t, c2DeltaNew)
		assert.Equal(t, stC2New.EntriesTotal-parentStats.EntriesTotal, stC2New.DeltaEntries)
	}

	// Forked child inherits parent's cursor and SeedCallerLegend returns "".
	forkSeeded := s.SeedCallerLegend("hof_1.c3", "parent-root", true)
	assert.Empty(t, forkSeeded)
	_, c3Delta, stC3, err := s.ObserveAndEncodeForCaller("hof_1.c3", "parent-root", "/tmp/p", paths, doc1)
	require.NoError(t, err)
	if stC2New.EntriesTotal > parentStats.EntriesTotal {
		assert.Equal(t, stC2New.EntriesTotal-parentStats.EntriesTotal, stC3.DeltaEntries)
		assert.NotEmpty(t, c3Delta)
	}
}

func TestStoreTemplatesOnlyAndCrossFileMining(t *testing.T) {
	dbtest.Init(t)
	s := NewStore()

	// Cross-file single-file reads without .ast-codec.yaml and with TemplatesOnly=true:
	// mines balanced KindTemplate entries across separate files while suppressing unguided n-grams.
	file1 := "func handleAlpha(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\twriteJSONResponse(w, http.StatusOK, map[string]string{\"route\": \"alpha\"})\n}\n// unbalanced trailing bait for n-gram exclusion if err !=\n"
	file2 := "func handleBeta(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\twriteJSONResponse(w, http.StatusOK, map[string]string{\"route\": \"beta\"})\n}\n// unbalanced trailing bait for n-gram exclusion if err !=\n"

	_, _, _, err := s.ObserveAndEncodeForCallerWithOptions("tmpl-s1", "tmpl-s1", "/tmp/cross-proj", []string{"api/alpha.go"}, file1, ObserveOptions{TemplatesOnly: true})
	require.NoError(t, err)

	enc2, delta2, stats2, err := s.ObserveAndEncodeForCallerWithOptions("tmpl-s1", "tmpl-s1", "/tmp/cross-proj", []string{"api/beta.go"}, file2, ObserveOptions{TemplatesOnly: true})
	require.NoError(t, err)
	assert.NotEmpty(t, delta2)
	assert.Greater(t, stats2.EntriesTotal, 0)

	snap, ok, err := s.SnapshotForSession("tmpl-s1")
	require.NoError(t, err)
	require.True(t, ok)

	hasTmpl := false
	for _, e := range snap.Entries {
		if e.Kind == KindTemplate {
			hasTmpl = true
		}
		// TemplatesOnly suppresses unguided macros completely.
		assert.NotEqual(t, KindMacro, e.Kind, "unguided KindMacro should not be mined in TemplatesOnly mode")
	}
	assert.True(t, hasTmpl, "expected balanced KindTemplate entries from cross-file reads")

	body2 := strings.TrimPrefix(enc2, delta2)
	dec2, changed2, err := s.DecodeForSession("tmpl-s1", body2)
	require.NoError(t, err)
	assert.True(t, changed2)
	assert.Equal(t, file2, dec2)

	// Manifest with AutoTemplates=true and nil UnguidedMacros disables unguided KindMacro by default.
	proj := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(proj, ".ast-codec.yaml"), []byte("version: 1\nauto_templates: true\npatterns: []\n"), 0o644))
	_, _, _, err = s.ObserveAndEncodeForCallerWithOptions("tmpl-manifest", "tmpl-manifest", proj, nil, file1+"\n"+file2, ObserveOptions{})
	require.NoError(t, err)
	msnap, mok, err := s.SnapshotForSession("tmpl-manifest")
	require.NoError(t, err)
	require.True(t, mok)
	for _, e := range msnap.Entries {
		assert.NotEqual(t, KindMacro, e.Kind)
	}
}
