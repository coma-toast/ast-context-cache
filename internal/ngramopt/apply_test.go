package ngramopt

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func initFixtureGitRepo(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	run := func(args ...string) {
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		out, err := cmd.CombinedOutput()
		require.NoError(t, err, "git %v: %s", args, string(out))
	}
	run("init")
	run("config", "user.email", "test@example.com")
	run("config", "user.name", "Test User")
	for rel, content := range files {
		abs := filepath.Join(dir, rel)
		require.NoError(t, os.MkdirAll(filepath.Dir(abs), 0o755))
		require.NoError(t, os.WriteFile(abs, []byte(content), 0o644))
	}
	run("add", ".")
	run("commit", "-m", "init")
	return dir
}

func TestApplyDirtyGuardAndRollback(t *testing.T) {
	aOrig := "package main\nfunc f1(cfg int) int { return cfg + 1 }\n"
	bOrig := "package main\nfunc f2(tmpVal int) int { return tmpVal + 1 }\n"
	repo := initFixtureGitRepo(t, map[string]string{
		"a.go": aOrig,
		"b.go": bOrig,
	})

	// Dirty tree without AllowDirty fails with wtg guidance and leaves files untouched.
	require.NoError(t, os.WriteFile(filepath.Join(repo, "a.go"), []byte(aOrig+"// dirty\n"), 0o644))
	_, err := ApplyClusters(repo, []CandidateCluster{
		{
			ID:            "syn_config",
			Kind:          ClusterSynonymLocal,
			CanonicalName: "config",
			Edits: []ByteEdit{
				{File: "a.go", StartByte: 21, EndByte: 24, OldText: "cfg", NewText: "config"},
			},
			SimDelta: SimDelta{SavedDecodeSteps: 3},
		},
	}, ApplyOptions{TestCmd: "true"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "wtg")

	// Restore clean tree, then apply 2 clusters: cluster 1 passes test-cmd, cluster 2 fails and reverts.
	require.NoError(t, os.WriteFile(filepath.Join(repo, "a.go"), []byte(aOrig), 0o644))

	clusters := []CandidateCluster{
		{
			ID:            "syn_config",
			Kind:          ClusterSynonymLocal,
			CanonicalName: "config",
			Edits: []ByteEdit{
				{File: "a.go", StartByte: 21, EndByte: 24, OldText: "cfg", NewText: "config"},
				{File: "a.go", StartByte: 43, EndByte: 46, OldText: "cfg", NewText: "config"},
			},
			SimDelta: SimDelta{SavedDecodeSteps: 5},
		},
		{
			ID:            "syn_broken",
			Kind:          ClusterSynonymLocal,
			CanonicalName: "broken",
			Edits: []ByteEdit{
				{File: "b.go", StartByte: 21, EndByte: 27, OldText: "tmpVal", NewText: "broken"},
				{File: "b.go", StartByte: 46, EndByte: 52, OldText: "tmpVal", NewText: "broken"},
			},
			SimDelta: SimDelta{SavedDecodeSteps: 2},
		},
	}

	rep, err := ApplyClusters(repo, clusters, ApplyOptions{
		TestCmd:        "sh -c '! grep -q broken b.go'",
		TestTimeoutSec: 10,
	})
	require.NoError(t, err)
	require.Len(t, rep.Results, 2)
	assert.Equal(t, "kept", rep.Results[0].Status)
	assert.Equal(t, "reverted", rep.Results[1].Status)
	assert.Equal(t, 5, rep.NetSavedSteps)

	aAfter, err := os.ReadFile(filepath.Join(repo, "a.go"))
	require.NoError(t, err)
	assert.Contains(t, string(aAfter), "config")
	assert.NotContains(t, string(aAfter), "cfg")

	bAfter, err := os.ReadFile(filepath.Join(repo, "b.go"))
	require.NoError(t, err)
	assert.Equal(t, bOrig, string(bAfter), "failed cluster must auto-revert cleanly")
}
