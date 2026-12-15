package dashboard

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/memory"
	"github.com/coma-toast/ast-context-cache/internal/ngramopt"
)

var (
	conventionsHookOnce sync.Once
	conventionsMu       sync.Mutex
	conventionsDebounce = 5 * time.Second
	conventionsTimers   = map[string]*time.Timer{}
)

func setConventionsDebounceForTest(d time.Duration) func() {
	conventionsMu.Lock()
	prev := conventionsDebounce
	conventionsDebounce = d
	conventionsMu.Unlock()
	return func() {
		conventionsMu.Lock()
		conventionsDebounce = prev
		for k, t := range conventionsTimers {
			t.Stop()
			delete(conventionsTimers, k)
		}
		conventionsMu.Unlock()
	}
}

// RegisterConventionsHook registers a debounced commit hook on the indexer that
// refreshes read-only N-gram coding conventions in Dragonfly structured memory
// without modifying any repository files.
func RegisterConventionsHook() {
	conventionsHookOnce.Do(func() {
		indexer.RegisterCommitHook(scheduleConventionsRefresh)
	})
}

func scheduleConventionsRefresh(projectPath string) {
	if strings.TrimSpace(projectPath) == "" {
		return
	}
	if !flags.Enabled(flags.KeyNgramOptimizer) || !flags.Enabled(flags.KeyAutoNgramConventions) {
		return
	}
	conventionsMu.Lock()
	delay := conventionsDebounce
	if t, ok := conventionsTimers[projectPath]; ok {
		t.Stop()
	}
	conventionsTimers[projectPath] = time.AfterFunc(delay, func() {
		conventionsMu.Lock()
		delete(conventionsTimers, projectPath)
		conventionsMu.Unlock()
		refreshProjectConventionsReadOnly(projectPath)
	})
	conventionsMu.Unlock()
}

func refreshProjectConventionsReadOnly(projectPath string) {
	clean := filepath.Clean(strings.TrimSpace(projectPath))
	if info, err := os.Stat(clean); err != nil || !info.IsDir() {
		return
	}
	report, _, err := analyzeProjectNgram(context.Background(), clean, "", false)
	if err != nil {
		return
	}
	_, _ = StoreProjectConventionsMemory(clean, report)
}

func analyzeProjectNgram(ctx context.Context, projectPath, scope string, includeExported bool) (ngramopt.OptReport, ngramopt.DiffPreview, error) {
	res, err := ngramopt.ExtractRepo(projectPath, ngramopt.ScanOptions{
		Scope:           scope,
		IncludeExported: includeExported,
	})
	if err != nil {
		return ngramopt.OptReport{}, ngramopt.DiffPreview{}, err
	}
	if includeExported {
		res.Config.AllowPublicRenames = true
	}
	client := engineClientFromSettings()
	tok, _ := ngramopt.NewTokenizer(ngramopt.TokenizerConfig{EngineClient: client})
	analytics := &ngramopt.AnalyticsContext{}
	if client != nil && client.Enabled() {
		cctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		if st, serr := client.GetStats(cctx, safeRepoSlug(projectPath)); serr == nil && st.Connected {
			analytics.EngineStats = &st
		}
		cancel()
	}
	clusters := ngramopt.DetectClusters(*res, res.Config, tok, analytics)
	report := ngramopt.ScoreAndRank(clusters, *res, tok, analytics)
	diffPrev, derr := ngramopt.PreviewDiff(projectPath, report.Clusters)
	if derr != nil {
		return report, ngramopt.DiffPreview{}, derr
	}
	return report, diffPrev, nil
}

// StoreProjectConventionsMemory writes or supersedes compact N-gram coding conventions
// for projectPath into Dragonfly structured memory without mutating repository files.
func StoreProjectConventionsMemory(projectPath string, report ngramopt.OptReport) (string, error) {
	clean := filepath.Clean(strings.TrimSpace(projectPath))
	if clean == "" || clean == "." {
		return "", errors.New("project_path is required")
	}
	conv := ngramopt.GenerateConventions(report)
	obj := strings.TrimSpace(conv.CompactSummary)
	if obj == "" {
		obj = "Canonical N-gram conventions refreshed"
	}

	var bodyB strings.Builder
	bodyB.WriteString(strings.TrimSpace(conv.AgentsSnippet))
	bodyB.WriteString("\n\n```toml\n")
	bodyB.WriteString(strings.TrimSpace(conv.TomlSnippet))
	bodyB.WriteString("\n```\n")
	body := bodyB.String()
	const maxStoredBody = 14000
	if len(body) > maxStoredBody {
		body = body[:maxStoredBody] + "\n...\n"
	}

	res, err := memory.Store(memory.StoreInput{
		Kind:               memory.KindFact,
		Scope:              memory.ScopeProject,
		ProjectPath:        clean,
		Subject:            "ngram_conventions",
		Predicate:          "canonical_vocabulary",
		Object:             obj,
		Title:              "Dragonfly N-Gram Coding Conventions",
		Body:               body,
		Tags:               []string{"dragonfly", "ngram-opt", "conventions"},
		Actor:              "dragonfly-indexer",
		Category:           "conventions",
		InvalidatePrevious: true,
	})
	if err != nil {
		return "", err
	}
	return res.Ref, nil
}

type optimizeAnalyzeRequest struct {
	ProjectPath     string `json:"project_path"`
	Scope           string `json:"scope"`
	IncludeExported bool   `json:"include_exported"`
}

type optimizeAnalyzeResponse struct {
	OptReport              ngramopt.OptReport         `json:"opt_report"`
	Diff                   ngramopt.DiffPreview       `json:"diff"`
	Conventions            ngramopt.ConventionsOutput `json:"conventions"`
	AutoConventionsEnabled bool                       `json:"auto_conventions_enabled"`
}

type optimizeConvertRequest struct {
	ProjectPath      string   `json:"project_path"`
	Scope            string   `json:"scope"`
	ClusterIDs       []string `json:"cluster_ids"`
	TestCmd          string   `json:"test_cmd"`
	AllowDirty       bool     `json:"allow_dirty"`
	Write            bool     `json:"write"`
	IncludeExported  bool     `json:"include_exported"`
	WriteConventions bool     `json:"write_conventions"`
	WriteAgents      bool     `json:"write_agents"`
	Prewarm          bool     `json:"prewarm"`
	RepoID           string   `json:"repo_id"`
	Model            string   `json:"model"`
}

type optimizeConvertResponse struct {
	ngramopt.ConvertReport
	MemoryRef string `json:"memory_ref,omitempty"`
}

type optimizeConventionsRequest struct {
	ProjectPath     string `json:"project_path"`
	Scope           string `json:"scope"`
	IncludeExported bool   `json:"include_exported"`
	WriteToml       bool   `json:"write_toml"`
	WriteAgents     bool   `json:"write_agents"`
	StoreMemory     *bool  `json:"store_memory,omitempty"`
}

type optimizeConventionsResponse struct {
	Conventions     ngramopt.ConventionsOutput `json:"conventions"`
	MemoryRef       string                     `json:"memory_ref,omitempty"`
	TotalSavedSteps int                        `json:"total_saved_steps"`
	ClusterCount    int                        `json:"cluster_count"`
	Error           string                     `json:"error,omitempty"`
}

func validateOptProjectDir(raw string) (string, error) {
	clean := filepath.Clean(strings.TrimSpace(raw))
	if clean == "" || clean == "." {
		return "", errors.New("project_path is required")
	}
	info, err := os.Stat(clean)
	if err != nil || !info.IsDir() {
		return "", fmt.Errorf("project_path must be an existing directory: %s", clean)
	}
	return clean, nil
}

type optimizeStatusResponse struct {
	Enabled                bool `json:"enabled"`
	AutoConventionsEnabled bool `json:"auto_conventions_enabled"`
	EngineEnabled          bool `json:"engine_enabled"`
	EngineConnected        bool `json:"engine_connected"`
}

func requireOptimizerEnabled(w http.ResponseWriter) bool {
	if flags.Enabled(flags.KeyNgramOptimizer) {
		return true
	}
	w.WriteHeader(http.StatusForbidden)
	_ = json.NewEncoder(w).Encode(map[string]string{
		"code":  "feature_disabled",
		"error": "feature_disabled: N-gram optimizer is disabled by " + flags.KeyNgramOptimizer,
	})
	return false
}

func handleOptimizeStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	engEnabled := flags.Enabled(flags.KeyDragonflyEngine)
	engConnected := false
	if engEnabled {
		client := engineClientFromSettings()
		if client != nil && client.Enabled() {
			ctx, cancel := context.WithTimeout(r.Context(), 500*time.Millisecond)
			if st, err := client.GetStats(ctx, ""); err == nil && st.Connected {
				engConnected = true
			}
			cancel()
		}
	}
	_ = json.NewEncoder(w).Encode(optimizeStatusResponse{
		Enabled:                flags.Enabled(flags.KeyNgramOptimizer),
		AutoConventionsEnabled: flags.Enabled(flags.KeyAutoNgramConventions),
		EngineEnabled:          engEnabled,
		EngineConnected:        engConnected,
	})
}

func handleOptimizeAnalyze(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if !requireOptimizerEnabled(w) {
		return
	}
	var req optimizeAnalyzeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid JSON request"})
		return
	}
	projectPath, err := validateOptProjectDir(req.ProjectPath)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	report, diffPrev, err := analyzeProjectNgram(r.Context(), projectPath, strings.TrimSpace(req.Scope), req.IncludeExported)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	conv := ngramopt.GenerateConventions(report)
	_ = json.NewEncoder(w).Encode(optimizeAnalyzeResponse{
		OptReport:              report,
		Diff:                   diffPrev,
		Conventions:            conv,
		AutoConventionsEnabled: flags.Enabled(flags.KeyAutoNgramConventions),
	})
}

func handleOptimizeConvert(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if !requireOptimizerEnabled(w) {
		return
	}
	var req optimizeConvertRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid JSON request"})
		return
	}
	projectPath, err := validateOptProjectDir(req.ProjectPath)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}

	client := engineClientFromSettings()
	convRep, cerr := ngramopt.ConvertRepo(r.Context(), projectPath, ngramopt.ConvertOptions{
		Scope:            strings.TrimSpace(req.Scope),
		ClusterIDs:       req.ClusterIDs,
		TestCmd:          strings.TrimSpace(req.TestCmd),
		AllowDirty:       req.AllowDirty,
		Write:            req.Write,
		IncludeExported:  req.IncludeExported,
		WriteConventions: req.WriteConventions,
		WriteAgents:      req.WriteAgents,
		Prewarm:          req.Prewarm,
		EngineClient:     client,
		RepoID:           strings.TrimSpace(req.RepoID),
		Model:            strings.TrimSpace(req.Model),
	})
	resp := optimizeConvertResponse{ConvertReport: convRep}
	if cerr != nil {
		if resp.Error == "" {
			resp.Error = cerr.Error()
		}
		if strings.Contains(cerr.Error(), "git working tree is dirty") {
			w.WriteHeader(http.StatusConflict)
		} else {
			w.WriteHeader(http.StatusInternalServerError)
		}
		_ = json.NewEncoder(w).Encode(resp)
		return
	}
	if req.Write {
		if ref, merr := StoreProjectConventionsMemory(projectPath, convRep.OptReport); merr == nil {
			resp.MemoryRef = ref
		}
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func handleOptimizeConventions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if !requireOptimizerEnabled(w) {
		return
	}
	var req optimizeConventionsRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid JSON request"})
		return
	}
	projectPath, err := validateOptProjectDir(req.ProjectPath)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	report, _, err := analyzeProjectNgram(r.Context(), projectPath, strings.TrimSpace(req.Scope), req.IncludeExported)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	conv, werr := ngramopt.WriteConventions(projectPath, report, req.WriteToml, req.WriteAgents)
	if werr != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": werr.Error()})
		return
	}
	storeMem := true
	if req.StoreMemory != nil {
		storeMem = *req.StoreMemory
	}
	var memRef string
	if storeMem {
		if ref, merr := StoreProjectConventionsMemory(projectPath, report); merr == nil {
			memRef = ref
		}
	}
	_ = json.NewEncoder(w).Encode(optimizeConventionsResponse{
		Conventions:     conv,
		MemoryRef:       memRef,
		TotalSavedSteps: report.TotalSavedSteps,
		ClusterCount:    len(report.Clusters),
	})
}
