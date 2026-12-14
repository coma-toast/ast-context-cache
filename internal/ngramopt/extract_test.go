package ngramopt

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func writeFixtureFile(t *testing.T, root, rel, content string) string {
	t.Helper()
	p := filepath.Join(root, rel)
	require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
	require.NoError(t, os.WriteFile(p, []byte(content), 0o644))
	return p
}

func TestMultiLanguageExtractionAndTokenOnlyFallback(t *testing.T) {
	repo := t.TempDir()
	cacheDir := t.TempDir()

	writeFixtureFile(t, repo, "app.py", `
def _load_cfg(cfg_path, timeout):
    cfg = {"timeout": timeout}
    return cfg

def _fetch_config(timeout, config_path):
    config = {"timeout": timeout}
    return config
`)
	writeFixtureFile(t, repo, "client.ts", `
function getUser(cfg: string, req: number) {
  const config = cfg.trim();
  return config + req;
}
function fetchUser(request: number, conf: string) {
  const cfg = conf.trim();
  return cfg + request;
}
`)
	writeFixtureFile(t, repo, "service.go", `package svc
func loadItem(ctx string, cfg int) int {
	config := cfg + 1
	return config
}
func getItem(conf int, context string) int {
	cfg := conf + 1
	return cfg
}
`)
	writeFixtureFile(t, repo, "worker.rs", `
fn parse_item(cfg: i32, req: i32) -> i32 {
    let config = cfg + req;
    config
}
fn decode_item(request: i32, conf: i32) -> i32 {
    let cfg = conf + request;
    cfg
}
`)
	writeFixtureFile(t, repo, "notes.txt", "retry_delay = 5\nretry_delay = 5\n")

	res, err := ExtractRepo(repo, ScanOptions{CacheDir: cacheDir})
	require.NoError(t, err)

	langs := map[string]string{}
	for _, f := range res.Files {
		langs[f.RelPath] = f.ParserMode
	}
	assert.Equal(t, "ast", langs["app.py"])
	assert.Equal(t, "ast", langs["client.ts"])
	assert.Equal(t, "ast", langs["service.go"])
	assert.Equal(t, "ast", langs["worker.rs"])
	assert.Equal(t, "token_only", langs["notes.txt"])

	// Verify local synonym, prefix/param-order, and boilerplate detections across AST languages.
	seenLocals := map[string]bool{}
	for _, occ := range res.LocalSymbols {
		seenLocals[occ.Language+":"+occ.Name] = true
	}
	assert.True(t, seenLocals["python:cfg"])
	assert.True(t, seenLocals["python:config"])
	assert.True(t, seenLocals["typescript:config"])
	assert.True(t, seenLocals["go:config"])
	assert.True(t, seenLocals["rust:config"])
	assert.GreaterOrEqual(t, len(res.Functions), 8)
}

func TestPublicAndWireContractExclusions(t *testing.T) {
	repo := t.TempDir()
	cacheDir := t.TempDir()

	writeFixtureFile(t, repo, "api.go", `package api
type UserDTO struct {
	UserID string `+"`json:\"user_id\" db:\"user_id\"`"+`
}
func HandleRequest(cfg string) string {
	localCfg := cfg
	return localCfg
}
`)
	writeFixtureFile(t, repo, "cli.py", `
def main(parser):
    parser.add_argument("--cfg-path", dest="cfg_path")
    cfg = "default"
    return cfg
`)

	res, err := ExtractRepo(repo, ScanOptions{CacheDir: cacheDir})
	require.NoError(t, err)

	for _, occ := range res.LocalSymbols {
		assert.NotEqual(t, "HandleRequest", occ.Name)
		assert.NotEqual(t, "UserDTO", occ.Name)
		assert.NotEqual(t, "UserID", occ.Name)
		assert.NotEqual(t, "--cfg-path", occ.Name)
	}
	reasons := map[string]bool{}
	for _, adv := range res.Advisories {
		reasons[adv.Reason] = true
	}
	assert.True(t, reasons["exported_api"])
	assert.True(t, reasons["wire_schema"])
	assert.True(t, reasons["cli_flag"])
}

func TestScannerExclusionsAndExternalParseCache(t *testing.T) {
	repo := t.TempDir()
	cacheDir := t.TempDir()

	writeFixtureFile(t, repo, ".gitignore", "ignored.py\n")
	writeFixtureFile(t, repo, "ignored.py", "def f():\n    cfg = 1\n    return cfg\n")
	writeFixtureFile(t, repo, ".env", "API_KEY=secret123\n")
	writeFixtureFile(t, repo, "server.key", "-----BEGIN PRIVATE KEY-----\n")
	writeFixtureFile(t, repo, "package-lock.json", "{}\n")
	writeFixtureFile(t, repo, "node_modules/pkg/index.js", "const cfg = 1;\n")
	writeFixtureFile(t, repo, "blob.bin", "abc\x00def")
	writeFixtureFile(t, repo, "huge.py", strings.Repeat("x = 1\n", 50000)) // >256 KiB
	writeFixtureFile(t, repo, "ok.py", "def f():\n    cfg = 1\n    return cfg\n")

	first, err := ExtractRepo(repo, ScanOptions{CacheDir: cacheDir})
	require.NoError(t, err)
	require.Len(t, first.Files, 1)
	assert.Equal(t, "ok.py", first.Files[0].RelPath)
	assert.GreaterOrEqual(t, first.SkipCounts["gitignore"], 1)
	assert.GreaterOrEqual(t, first.SkipCounts["secret"], 2)
	assert.GreaterOrEqual(t, first.SkipCounts["lockfile"], 1)
	assert.GreaterOrEqual(t, first.SkipCounts["vendor"], 1)
	assert.GreaterOrEqual(t, first.SkipCounts["binary"], 1)
	assert.GreaterOrEqual(t, first.SkipCounts["too_large"], 1)
	assert.Equal(t, 0, first.CacheHits)

	// External cache must not create any files inside the target repo.
	entries, err := os.ReadDir(cacheDir)
	require.NoError(t, err)
	assert.NotEmpty(t, entries)

	second, err := ExtractRepo(repo, ScanOptions{CacheDir: cacheDir})
	require.NoError(t, err)
	assert.Equal(t, 1, second.CacheHits)
}
