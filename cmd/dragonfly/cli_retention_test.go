package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRetentionGetShowsOneProject(t *testing.T) {
	dir := t.TempDir()
	fakeDashboard(t, map[string]string{
		retentionPath: `{"project":{"project_path":"` + dir + `","retention":"30","source":"explicit","set_by":"ted","set_via":"mcp",
			"set_at":"2026-11-20T10:00:00Z","last_activity":"2026-11-25T10:00:00Z","days_until_dormant":24,"dormant":false}}`,
	})
	code, out, _ := runCLITest(t, "retention", "get", dir)
	require.Equal(t, exitOK, code)
	assert.Contains(t, out, dir+"  retention=30d source=explicit set_by=ted/mcp@2026-11-20 last_activity=2026-11-25  dormant in 24d")
}

func TestRetentionGetListsEveryProject(t *testing.T) {
	fakeDashboard(t, map[string]string{
		retentionPath: `{"settings":{"enabled":false,"retention_default":"14","retention_pinned":"90","retention_base_clone":"never"},
			"projects":[{"project_path":"/git/api","retention":"never","source":"base_clone","last_activity":"2026-11-01T10:00:00Z","last_activity_estimated":true,"dormant":false}],
			"dormant":[{"project_path":"/spaces/old/api","retention":"14","source":"default","dormant":true,"dormant_since":"2026-11-29T05:00:00Z"}]}`,
	})
	code, out, _ := runCLITest(t, "retention", "get")
	require.Equal(t, exitOK, code)
	assert.Contains(t, out, "dormancy: off (report only)  defaults: unpinned=14d pinned=90d base clone=never")
	assert.Contains(t, out, "/git/api  retention=never source=base_clone last_activity=2026-11-01(estimated)")
	assert.Contains(t, out, "/spaces/old/api  retention=14d source=default last_activity=unknown  dormant since 2026-11-29")
	assert.Contains(t, out, "1 indexed, 1 dormant")
}

func TestRetentionSetPostsValueAndActor(t *testing.T) {
	dir := t.TempDir()
	bodies := fakeDashboard(t, map[string]string{
		retentionPath: `{"status":"ok","project":{"project_path":"` + dir + `","retention":"never","source":"explicit","set_by":"jason","set_via":"cli","dormant":false}}`,
	})
	code, out, _ := runCLITest(t, "retention", "set", "--actor", "jason", dir, "never")
	require.Equal(t, exitOK, code)
	require.Len(t, *bodies, 1)
	body := (*bodies)[0]
	assert.Equal(t, dir, body["project_path"])
	assert.Equal(t, "never", body["retention"])
	assert.Equal(t, "jason", body["actor"])
	assert.Equal(t, "cli", body["via"])
	assert.Contains(t, out, "retention=never source=explicit set_by=jason/cli")

	code, _, _ = runCLITest(t, "retention", "set", dir)
	assert.Equal(t, exitError, code, "a value is required")
}

// The CLI sweep is always a dry run, whatever the instance switch says.
func TestRetentionSweepIsAlwaysADryRun(t *testing.T) {
	bodies := fakeDashboard(t, map[string]string{
		retentionSweepPath: `{"enabled":true,"dry_run":true,"checked":12,"would_go_dormant":1,"skipped":1,"candidates":[
			{"project_path":"/spaces/old/api","retention":"14","source":"default","idle_days":20,"outcome":"would_go_dormant"},
			{"project_path":"/spaces/busy/api","retention":"14","source":"default","idle_days":16,"outcome":"busy","reason":"watcher active"}]}`,
	})
	code, out, _ := runCLITest(t, "retention", "sweep")
	require.Equal(t, exitOK, code)
	require.Len(t, *bodies, 1)
	assert.Equal(t, true, (*bodies)[0]["dry_run"])
	assert.Contains(t, out, "/spaces/old/api  idle=20d retention=14d source=default  would_go_dormant")
	assert.Contains(t, out, "/spaces/busy/api  idle=16d retention=14d source=default  busy (watcher active)")
	assert.Contains(t, out, "dry run: checked 12 project(s), 1 would go dormant, 1 kept")

	code, _, _ = runCLITest(t, "retention")
	assert.Equal(t, exitError, code)
	code, _, _ = runCLITest(t, "retention", "bogus")
	assert.Equal(t, exitError, code)
}
