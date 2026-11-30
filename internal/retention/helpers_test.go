package retention

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/watcher"
)

// testNow is the injected clock: every test resolves and sweeps at this instant.
var testNow = time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

func daysAgo(n int) time.Time { return testNow.Add(-time.Duration(n) * 24 * time.Hour) }

// world is a throwaway machine: a data directory, base clones under <root>/git
// and spaces under <root>/spaces, laid out the way wtg does it.
type world struct {
	t    *testing.T
	root string
}

func newWorld(t *testing.T) *world {
	t.Helper()
	dbtest.Init(t)
	t.Cleanup(watcher.StopAll)
	t.Setenv("GIT_CONFIG_GLOBAL", os.DevNull)
	t.Setenv("GIT_CONFIG_NOSYSTEM", "1")
	for _, env := range []string{EnvEnabled, EnvDefault, EnvPinned, EnvBaseClone, EnvBaseCloneRoots} {
		t.Setenv(env, "")
	}
	ResetCaches()
	t.Cleanup(ResetCaches)
	prev := busyReason
	busyReason = func(string, time.Time) string { return "" }
	t.Cleanup(func() { busyReason = prev })
	return &world{t: t, root: watcher.NormalizeProjectPath(t.TempDir())}
}

func (w *world) git(args ...string) {
	w.t.Helper()
	if out, err := exec.Command("git", args...).CombinedOutput(); err != nil {
		w.t.Skipf("git unavailable: %v: %s", err, out)
	}
}

func writeGo(t *testing.T, path, fn string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, os.WriteFile(path, []byte("package p\n\nfunc "+fn+"() {}\n"), 0o644))
}

// baseClone creates <root>/git/<name> with one committed Go file.
func (w *world) baseClone(name string) string {
	w.t.Helper()
	return w.cloneAt(filepath.Join(w.root, "git", name))
}

func (w *world) cloneAt(dir string) string {
	w.t.Helper()
	writeGo(w.t, filepath.Join(dir, "main.go"), "Main")
	w.git("init", "-q", dir)
	w.git("-C", dir, "config", "user.email", "test@example.com")
	w.git("-C", dir, "config", "user.name", "test")
	w.git("-C", dir, "add", "-A")
	w.git("-C", dir, "commit", "-q", "-m", "init")
	return watcher.NormalizeProjectPath(dir)
}

// space returns <root>/spaces/<name>, created with the wtg markers.
func (w *world) space(name string) string {
	w.t.Helper()
	dir := filepath.Join(w.root, "spaces", name)
	require.NoError(w.t, os.MkdirAll(dir, 0o755))
	require.NoError(w.t, os.WriteFile(filepath.Join(dir, "go.work"), []byte("go 1.23\n"), 0o644))
	return watcher.NormalizeProjectPath(dir)
}

// checkout adds a linked worktree of base inside space, on its own branch.
func (w *world) checkout(base, space string) string {
	w.t.Helper()
	dir := filepath.Join(space, filepath.Base(base))
	w.git("-C", base, "worktree", "add", "-q", "-b", filepath.Base(space)+"-"+filepath.Base(base), dir)
	return watcher.NormalizeProjectPath(dir)
}

// seedIndex gives a project an index whose newest file was indexed at indexedAt,
// plus a note and a memory an agent saved under it.
func seedIndex(t *testing.T, projectPath string, indexedAt time.Time) {
	t.Helper()
	file := filepath.Join(projectPath, "main.go")
	exec := func(err error) { t.Helper(); require.NoError(t, err) }
	_, err := db.IndexDB.Exec(`INSERT INTO symbols (name, kind, file, start_line, end_line, project_path) VALUES ('Main','function',?,3,3,?)`, file, projectPath)
	exec(err)
	_, err = db.IndexDB.Exec(`INSERT INTO indexed_files (file, project_path, indexed_at) VALUES (?, ?, ?)`, file, projectPath, indexedAt.Format(time.RFC3339))
	exec(err)
	_, err = db.IndexDB.Exec(`INSERT INTO vectors (content_hash, vector, doc_type, source_file, name, kind, project_path) VALUES (?, ?, 'code', ?, 'Main', 'function', ?)`,
		"h-"+projectPath, []byte{1, 2, 3, 4}, file, projectPath)
	exec(err)
	_, err = db.ContextDB.Exec(`INSERT INTO structured_memory (ref, kind, scope, project_path, subject, predicate, object) VALUES (?, 'fact', 'project', ?, 's', 'p', 'o')`,
		"mem-"+projectPath, projectPath)
	exec(err)
	_, err = db.ContextDB.Exec(`INSERT INTO context_notes (ref, session_id, project_path, label, content, content_hash) VALUES (?, 'sess', ?, 'l', 'c', 'h')`,
		"note-"+projectPath, projectPath)
	exec(err)
}

func indexRows(t *testing.T, projectPath string) int {
	t.Helper()
	var symbols, files, vectors int
	require.NoError(t, db.IndexDB.QueryRow(`SELECT COUNT(*) FROM symbols WHERE project_path = ?`, projectPath).Scan(&symbols))
	require.NoError(t, db.IndexDB.QueryRow(`SELECT COUNT(*) FROM indexed_files WHERE project_path = ?`, projectPath).Scan(&files))
	require.NoError(t, db.IndexDB.QueryRow(`SELECT COUNT(*) FROM vectors WHERE project_path = ? AND doc_type = 'code'`, projectPath).Scan(&vectors))
	return symbols + files + vectors
}

func savedRows(t *testing.T, projectPath string) int {
	t.Helper()
	var notes, memories int
	require.NoError(t, db.ContextDB.QueryRow(`SELECT COUNT(*) FROM context_notes WHERE project_path = ?`, projectPath).Scan(&notes))
	require.NoError(t, db.ContextDB.QueryRow(`SELECT COUNT(*) FROM structured_memory WHERE project_path = ?`, projectPath).Scan(&memories))
	return notes + memories
}

func enable(t *testing.T) {
	t.Helper()
	require.NoError(t, db.SetSetting(SettingEnabled, "true"))
}

func outcomes(r Report) map[string]string {
	out := map[string]string{}
	for _, c := range r.Candidates {
		out[c.ProjectPath] = c.Outcome
	}
	return out
}
