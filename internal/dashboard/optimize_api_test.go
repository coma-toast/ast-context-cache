package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/memory"
)

func initDashGitRepo(t *testing.T, files map[string]string) string {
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

func TestOptimizeAnalyzeConventionsConvertAndIndexingHook(t *testing.T) {
	h := setupFlagsAPI(t)

	mainSrc := `package demo

func getProfile(userID string) string {
	return userID
}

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
`
	testSrc := `package demo

import "testing"

func TestDemo(t *testing.T) {
	if got := runAll(); got != "ab_ordc_inv" {
		t.Fatalf("got %q", got)
	}
}
`
	repo := initDashGitRepo(t, map[string]string{
		"go.mod":       "module example.com/dashdemo\n\ngo 1.22\n",
		"demo.go":      mainSrc,
		"demo_test.go": testSrc,
	})

	// 1. /api/optimize/status and /api/optimize/analyze work standalone when Engine is disabled.
	reqStatus := httptest.NewRequest(http.MethodGet, "/api/optimize/status", nil)
	reqStatus.Host = "127.0.0.1:7830"
	recStatus := httptest.NewRecorder()
	h.ServeHTTP(recStatus, reqStatus)
	require.Equal(t, http.StatusOK, recStatus.Code)
	var stResp optimizeStatusResponse
	require.NoError(t, json.Unmarshal(recStatus.Body.Bytes(), &stResp))
	assert.True(t, stResp.Enabled)
	assert.True(t, stResp.AutoConventionsEnabled)
	assert.False(t, stResp.EngineEnabled)

	// Disabling feature_ngram_optimizer rejects /api/optimize/* with HTTP 403 feature_disabled.
	require.NoError(t, flags.Set(flags.KeyNgramOptimizer, false))
	for _, ep := range []string{"/api/optimize/analyze", "/api/optimize/convert", "/api/optimize/conventions"} {
		reqOff := httptest.NewRequest(http.MethodPost, ep, strings.NewReader(`{"project_path":`+mustJSON(t, repo)+`}`))
		reqOff.Host = "127.0.0.1:7830"
		recOff := httptest.NewRecorder()
		h.ServeHTTP(recOff, reqOff)
		assert.Equal(t, http.StatusForbidden, recOff.Code, ep)
		assert.Contains(t, recOff.Body.String(), "feature_disabled")
	}
	require.NoError(t, flags.Set(flags.KeyNgramOptimizer, true))

	// /api/optimize/analyze returns clusters, diff preview, conventions without modifying source files.
	reqAnalyze := httptest.NewRequest(http.MethodPost, "/api/optimize/analyze", strings.NewReader(`{"project_path":`+mustJSON(t, repo)+`}`))
	reqAnalyze.Host = "127.0.0.1:7830"
	recAnalyze := httptest.NewRecorder()
	h.ServeHTTP(recAnalyze, reqAnalyze)
	require.Equal(t, http.StatusOK, recAnalyze.Code)

	var analyzeResp optimizeAnalyzeResponse
	require.NoError(t, json.Unmarshal(recAnalyze.Body.Bytes(), &analyzeResp))
	assert.NotEmpty(t, analyzeResp.OptReport.Clusters)
	assert.Equal(t, "offline_fallback", analyzeResp.OptReport.TokenizerMode)
	assert.Contains(t, analyzeResp.Diff.UnifiedDiff, "--- a/demo.go")
	assert.True(t, analyzeResp.AutoConventionsEnabled)

	diskAfterAnalyze, err := os.ReadFile(filepath.Join(repo, "demo.go"))
	require.NoError(t, err)
	assert.Equal(t, mainSrc, string(diskAfterAnalyze), "analyze must not mutate files")

	// 2. Auto-conventions indexing commit hook respects KeyAutoNgramConventions and stays read-only.
	restoreDebounce := setConventionsDebounceForTest(20 * time.Millisecond)
	defer restoreDebounce()
	RegisterConventionsHook()

	require.NoError(t, flags.Set(flags.KeyAutoNgramConventions, false))
	indexer.NotifyIndexCommittedForTest(repo)
	time.Sleep(50 * time.Millisecond)
	recDisabled, rerr := memory.Recall(memory.RecallInput{
		ProjectPath: repo,
		Scope:       memory.ScopeProject,
		Query:       "ngram_conventions",
		Limit:       5,
	}, nil)
	require.NoError(t, rerr)
	assert.Empty(t, recDisabled.Entries, "auto-conventions hook must stay silent when feature_auto_ngram_conventions is off")

	require.NoError(t, flags.Set(flags.KeyAutoNgramConventions, true))
	indexer.NotifyIndexCommittedForTest(repo)

	require.Eventually(t, func() bool {
		rec, rerr := memory.Recall(memory.RecallInput{
			ProjectPath: repo,
			Scope:       memory.ScopeProject,
			Query:       "ngram_conventions",
			Limit:       5,
		}, nil)
		return rerr == nil && len(rec.Entries) > 0
	}, 3*time.Second, 25*time.Millisecond)

	diskAfterHook, err := os.ReadFile(filepath.Join(repo, "demo.go"))
	require.NoError(t, err)
	assert.Equal(t, mainSrc, string(diskAfterHook), "indexing hook must remain strictly read-only on source files")

	// 3. /api/optimize/conventions stores memory + writes .ngram-opt.toml & AGENTS.md idempotently.
	reqConv := httptest.NewRequest(http.MethodPost, "/api/optimize/conventions", strings.NewReader(`{
		"project_path":`+mustJSON(t, repo)+`,
		"write_toml":true,
		"write_agents":true
	}`))
	reqConv.Host = "127.0.0.1:7830"
	recConv := httptest.NewRecorder()
	h.ServeHTTP(recConv, reqConv)
	require.Equal(t, http.StatusOK, recConv.Code)

	var convResp optimizeConventionsResponse
	require.NoError(t, json.Unmarshal(recConv.Body.Bytes(), &convResp))
	assert.NotEmpty(t, convResp.MemoryRef)
	assert.True(t, convResp.Conventions.WroteConventions)
	assert.True(t, convResp.Conventions.WroteAgents)

	// 4. Dirty tree guard returns HTTP 409 when write=true and allow_dirty=false.
	reqDirty := httptest.NewRequest(http.MethodPost, "/api/optimize/convert", strings.NewReader(`{
		"project_path":`+mustJSON(t, repo)+`,
		"write":true,
		"allow_dirty":false,
		"test_cmd":"go test ./..."
	}`))
	reqDirty.Host = "127.0.0.1:7830"
	recDirty := httptest.NewRecorder()
	h.ServeHTTP(recDirty, reqDirty)
	assert.Equal(t, http.StatusConflict, recDirty.Code)

	// 5. With allow_dirty=true and test_cmd="go test ./...", convert succeeds and passes tests.
	reqConvert := httptest.NewRequest(http.MethodPost, "/api/optimize/convert", strings.NewReader(`{
		"project_path":`+mustJSON(t, repo)+`,
		"write":true,
		"allow_dirty":true,
		"write_conventions":true,
		"test_cmd":"go test ./..."
	}`))
	reqConvert.Host = "127.0.0.1:7830"
	recConvert := httptest.NewRecorder()
	h.ServeHTTP(recConvert, reqConvert)
	require.Equal(t, http.StatusOK, recConvert.Code)

	var convertResp optimizeConvertResponse
	require.NoError(t, json.Unmarshal(recConvert.Body.Bytes(), &convertResp))
	assert.True(t, convertResp.Applied)
	assert.NotEmpty(t, convertResp.MemoryRef)
	require.NotNil(t, convertResp.ApplyReport)
}
