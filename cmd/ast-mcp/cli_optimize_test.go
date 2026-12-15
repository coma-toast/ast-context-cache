package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/ngramopt"
)

func TestCLIOptimizeConvertDryRunAndWrite(t *testing.T) {
	dir := t.TempDir()
	runGit := func(args ...string) {
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		out, err := cmd.CombinedOutput()
		require.NoError(t, err, "git %v: %s", args, string(out))
	}
	files := map[string]string{
		"go.mod": "module example.com/cliopt\n\ngo 1.22\n",
		"svc.go": `package cliopt

func getProfile(userID string) string { return userID }
func fetchOrder(userID string) string {
	cfg := userID + "_ord"
	return cfg
}
func loadInvoice(userId string) string {
	config := userId + "_inv"
	return config
}
func runAll() string {
	return getProfile("a") + fetchOrder("b") + loadInvoice("c")
}
`,
		"svc_test.go": `package cliopt

import "testing"

func TestSvc(t *testing.T) {
	if got := runAll(); got != "ab_ordc_inv" {
		t.Fatalf("got %q", got)
	}
}
`,
	}
	for rel, content := range files {
		require.NoError(t, os.WriteFile(filepath.Join(dir, rel), []byte(content), 0o644))
	}
	runGit("init")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "Test User")
	runGit("add", ".")
	runGit("commit", "-m", "init")

	var stdout, stderr bytes.Buffer
	code := runOptimize([]string{"convert", dir, "--json"}, &stdout, &stderr)
	require.Equal(t, exitOK, code, "stderr: %s", stderr.String())

	var dryRep ngramopt.ConvertReport
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &dryRep))
	assert.False(t, dryRep.Applied)
	assert.NotEmpty(t, dryRep.Diff.UnifiedDiff)

	stdout.Reset()
	stderr.Reset()
	code = runOptimize([]string{"convert", dir, "--write", "--test-cmd", "go test ./...", "--write-conventions", "--json"}, &stdout, &stderr)
	require.Equal(t, exitOK, code, "stderr: %s", stderr.String())

	var writeRep ngramopt.ConvertReport
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &writeRep))
	assert.True(t, writeRep.Applied)
	assert.True(t, writeRep.Conventions.WroteConventions)
}
