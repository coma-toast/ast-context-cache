package dashboard

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/engineclient"
	"github.com/coma-toast/dragonfly/internal/flags"
	"github.com/coma-toast/dragonfly/internal/ignorefiles"
	"github.com/coma-toast/dragonfly/internal/indexer"
	"github.com/coma-toast/dragonfly/internal/realtime"
	"github.com/coma-toast/dragonfly/internal/trail"
)

type engineStatsAPIResponse struct {
	Enabled        bool              `json:"enabled"`
	Connected      bool              `json:"connected"`
	Mode           string            `json:"mode,omitempty"`
	EngineURL      string            `json:"engine_url,omitempty"`
	HasAPIKey      bool              `json:"has_api_key,omitempty"`
	SelectedRepoID string            `json:"selected_repo_id,omitempty"`
	ProjectRepoID  string            `json:"project_repo_id,omitempty"`
	Totals         map[string]any    `json:"totals,omitempty"`
	Repos          []map[string]any  `json:"repos,omitempty"`
	LoadedVocabs   map[string]string `json:"loaded_vocabs,omitempty"`
	Error          string            `json:"error,omitempty"`
}

type engineResetRequest struct {
	RepoID       string `json:"repo_id"`
	ClearEntries bool   `json:"clear_entries"`
}

type engineResetResponse struct {
	Enabled     bool   `json:"enabled"`
	Connected   bool   `json:"connected"`
	Status      string `json:"status"`
	TablesReset int    `json:"tables_reset"`
	Error       string `json:"error,omitempty"`
}

type enginePrewarmRequest struct {
	ProjectPath string `json:"project_path"`
	RepoID      string `json:"repo_id"`
	Model       string `json:"model"`
}

type enginePrewarmAPIResponse struct {
	Enabled         bool   `json:"enabled"`
	Connected       bool   `json:"connected"`
	Status          string `json:"status"`
	RepoID          string `json:"repo_id,omitempty"`
	TextsSent       int    `json:"texts_sent"`
	EntriesAdded    int    `json:"entries_added"`
	IngestedEntries int    `json:"ingested_entries"`
	TotalEntries    int    `json:"total_entries"`
	DurationMs      int64  `json:"duration_ms"`
	Error           string `json:"error,omitempty"`
}

type engineDraftContextResponse struct {
	Enabled       bool     `json:"enabled"`
	ProjectPath   string   `json:"project_path,omitempty"`
	NgramRepoID   string   `json:"ngram_repo_id"`
	ASTDraftTexts []string `json:"ast_draft_texts"`
}

type engineAutofillRequest struct {
	Force bool `json:"force"`
}

type engineAutofillResponse struct {
	Detected     bool   `json:"detected"`
	Running      bool   `json:"running"`
	EngineURL    string `json:"engine_url,omitempty"`
	HasAPIKey    bool   `json:"has_api_key"`
	FilledURL    bool   `json:"filled_url"`
	FilledAPIKey bool   `json:"filled_api_key"`
	Source       string `json:"source,omitempty"`
	Error        string `json:"error,omitempty"`
}

type omlxSettingsFile struct {
	Server struct {
		Port int `json:"port"`
	} `json:"server"`
	TLS struct {
		Enabled bool `json:"enabled"`
		Port    int  `json:"port"`
	} `json:"tls"`
	Auth struct {
		APIKey string `json:"api_key"`
	} `json:"auth"`
}

type localEngineDetection struct {
	Detected  bool
	Running   bool
	EngineURL string
	APIKey    string
	Source    string
	Error     string
}

var slugUnsafeRe = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func safeRepoSlug(projectPath string) string {
	clean := filepath.Clean(strings.TrimSpace(projectPath))
	if clean == "" || clean == "." {
		return ""
	}
	base := slugUnsafeRe.ReplaceAllString(filepath.Base(clean), "_")
	sum := sha256.Sum256([]byte(clean))
	return base + "_" + hex.EncodeToString(sum[:4])
}

func engineConfigFromSettings() engineclient.Config {
	enabled := flags.Enabled(flags.KeyDragonflyEngine)
	baseURL := strings.TrimSpace(db.GetSetting("dragonfly_engine_url", ""))
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("DRAGONFLY_ENGINE_URL"))
	}
	apiKey := strings.TrimSpace(db.GetSetting("dragonfly_engine_api_key", ""))
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("DRAGONFLY_ENGINE_API_KEY"))
	}
	return engineclient.Config{
		Enabled: enabled,
		BaseURL: baseURL,
		APIKey:  apiKey,
	}
}

func engineClientFromSettings() *engineclient.Client {
	return engineclient.New(engineConfigFromSettings())
}

func handleEngineStats(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	cfg := engineConfigFromSettings()
	projectRepoID := safeRepoSlug(r.URL.Query().Get("project_path"))
	explicitRepoID := strings.TrimSpace(r.URL.Query().Get("repo_id"))
	if !cfg.Enabled {
		_ = json.NewEncoder(w).Encode(engineStatsAPIResponse{
			Enabled:       false,
			Connected:     false,
			EngineURL:     cfg.BaseURL,
			HasAPIKey:     cfg.APIKey != "",
			ProjectRepoID: projectRepoID,
		})
		return
	}
	client := engineclient.New(cfg)
	stats, err := client.GetStats(r.Context(), explicitRepoID)
	resp := engineStatsAPIResponse{
		Enabled:        true,
		Connected:      stats.Connected,
		Mode:           stats.Mode,
		EngineURL:      cfg.BaseURL,
		HasAPIKey:      cfg.APIKey != "",
		SelectedRepoID: explicitRepoID,
		ProjectRepoID:  projectRepoID,
		Totals:         stats.Totals,
		Repos:          stats.Repos,
		LoadedVocabs:   stats.LoadedVocabs,
		Error:          stats.Error,
	}
	if err != nil && resp.Error == "" {
		resp.Error = err.Error()
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func handleEngineReset(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	var reqBody engineResetRequest
	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
	}
	cfg := engineConfigFromSettings()
	if !cfg.Enabled || cfg.BaseURL == "" {
		_ = json.NewEncoder(w).Encode(engineResetResponse{
			Enabled:   cfg.Enabled,
			Connected: false,
			Status:    "standalone",
		})
		return
	}
	client := engineclient.New(cfg)
	out, err := client.ResetStats(r.Context(), strings.TrimSpace(reqBody.RepoID), reqBody.ClearEntries)
	resp := engineResetResponse{
		Enabled:     true,
		Connected:   out.Status == "ok",
		Status:      out.Status,
		TablesReset: out.TablesReset,
	}
	if resp.Status == "" {
		resp.Status = "unavailable"
	}
	if err != nil {
		resp.Error = err.Error()
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func handleEnginePrewarm(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	var reqBody enginePrewarmRequest
	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
	}
	projectPath := strings.TrimSpace(reqBody.ProjectPath)
	if projectPath == "" {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(enginePrewarmAPIResponse{
			Status: "error",
			Error:  "project_path is required",
		})
		return
	}
	projectPath = filepath.Clean(projectPath)
	cfg := engineConfigFromSettings()
	if !cfg.Enabled || cfg.BaseURL == "" {
		_ = json.NewEncoder(w).Encode(enginePrewarmAPIResponse{
			Enabled:   cfg.Enabled,
			Connected: false,
			Status:    "standalone",
		})
		return
	}
	started := time.Now()
	texts := collectSafeDraftTexts(projectPath, 60)
	repoID := strings.TrimSpace(reqBody.RepoID)
	if repoID == "" {
		repoID = safeRepoSlug(projectPath)
	}
	if len(texts) == 0 {
		_ = json.NewEncoder(w).Encode(enginePrewarmAPIResponse{
			Enabled:    true,
			Connected:  true,
			Status:     "empty",
			RepoID:     repoID,
			DurationMs: time.Since(started).Milliseconds(),
		})
		return
	}
	cfg.Timeout = 20 * time.Second
	client := engineclient.New(cfg)
	ctx, cancel := context.WithTimeout(r.Context(), 20*time.Second)
	defer cancel()
	out, err := client.Prewarm(ctx, engineclient.PrewarmRequest{
		RepoID: repoID,
		Model:  strings.TrimSpace(reqBody.Model),
		Texts:  texts,
		Weight: 1,
	})
	resp := enginePrewarmAPIResponse{
		Enabled:         true,
		Connected:       out.Status == "ok" || out.TotalEntries > 0,
		Status:          out.Status,
		RepoID:          repoID,
		TextsSent:       len(texts),
		EntriesAdded:    out.EntriesAdded,
		IngestedEntries: out.IngestedEntries,
		TotalEntries:    out.TotalEntries,
		DurationMs:      time.Since(started).Milliseconds(),
	}
	if resp.Status == "" {
		resp.Status = "unavailable"
	}
	if err != nil {
		resp.Error = err.Error()
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func handleEngineDraftContext(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if !flags.Enabled(flags.KeyDragonflyEngine) {
		_ = json.NewEncoder(w).Encode(engineDraftContextResponse{
			Enabled:       false,
			ASTDraftTexts: []string{},
		})
		return
	}
	sessionID := strings.TrimSpace(r.URL.Query().Get("session_id"))
	projectPath := strings.TrimSpace(r.URL.Query().Get("project_path"))
	var texts []string
	seen := map[string]bool{}
	addText := func(s string) {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			return
		}
		seen[s] = true
		texts = append(texts, s)
	}

	if sessionID != "" {
		for _, entry := range trail.ForSession(sessionID, 12) {
			if projectPath == "" && entry.ProjectPath != "" {
				projectPath = entry.ProjectPath
			}
			for _, hit := range entry.TopHits {
				addText(hit)
			}
		}
	}
	if projectPath != "" {
		if conn, err := db.IndexReader(); err == nil {
			rows, qerr := conn.QueryContext(r.Context(),
				`SELECT file, name, COALESCE(skeleton, '') FROM symbols WHERE project_path = ? LIMIT 16`, projectPath)
			if qerr == nil {
				defer rows.Close()
				for rows.Next() {
					var file, name, sig string
					if rows.Scan(&file, &name, &sig) == nil {
						if sig != "" {
							addText(file + ": " + sig)
						} else {
							addText(file + ": " + name)
						}
					}
				}
			}
		}
	}
	if texts == nil {
		texts = []string{}
	}
	_ = json.NewEncoder(w).Encode(engineDraftContextResponse{
		Enabled:       true,
		ProjectPath:   projectPath,
		NgramRepoID:   safeRepoSlug(projectPath),
		ASTDraftTexts: texts,
	})
}

const localEngineProbeTimeout = 1500 * time.Millisecond

var defaultLocalEngineFallbackURL = "http://127.0.0.1:8000"

func currentLocalEngineFallbackURL() string {
	prewarmMu.Lock()
	u := defaultLocalEngineFallbackURL
	prewarmMu.Unlock()
	return u
}

func setLocalEngineFallbackURLForTest(u string) func() {
	prewarmMu.Lock()
	old := defaultLocalEngineFallbackURL
	defaultLocalEngineFallbackURL = u
	prewarmMu.Unlock()
	return func() {
		prewarmMu.Lock()
		defaultLocalEngineFallbackURL = old
		prewarmMu.Unlock()
	}
}

func resolveOMLXSettingsPath(override string) string {
	if p := strings.TrimSpace(override); p != "" {
		return p
	}
	if env := strings.TrimSpace(os.Getenv("OMLX_SETTINGS_PATH")); env != "" {
		return env
	}
	home, err := os.UserHomeDir()
	if err != nil || strings.TrimSpace(home) == "" {
		return ""
	}
	return filepath.Join(home, ".omlx", "settings.json")
}

func probeLocalEngineURL(ctx context.Context, baseURL, apiKey string) (bool, error) {
	probeCtx, cancel := context.WithTimeout(ctx, localEngineProbeTimeout)
	defer cancel()

	endpoint := strings.TrimRight(baseURL, "/") + "/v1/models"
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, endpoint, nil)
	if err != nil {
		return false, err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	client := &http.Client{Timeout: localEngineProbeTimeout}
	resp, err := client.Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()

	switch resp.StatusCode {
	case http.StatusOK, http.StatusUnauthorized, http.StatusForbidden:
		return true, nil
	default:
		return false, fmt.Errorf("unexpected status %d", resp.StatusCode)
	}
}

// detectLocalEngine checks for a local oMLX / Dragonfly Engine instance via OMLX_SETTINGS_PATH,
// ~/.omlx/settings.json, or the fallback localhost:8000 endpoint.
func detectLocalEngine(ctx context.Context) localEngineDetection {
	return detectLocalEngineWith(ctx, "", currentLocalEngineFallbackURL())
}

func detectLocalEngineWith(ctx context.Context, settingsPath, fallbackURL string) localEngineDetection {
	resolvedPath := resolveOMLXSettingsPath(settingsPath)
	if resolvedPath != "" {
		raw, err := os.ReadFile(resolvedPath)
		if err == nil {
			var cfg omlxSettingsFile
			if jerr := json.Unmarshal(raw, &cfg); jerr != nil {
				return localEngineDetection{
					Detected: true,
					Source:   "omlx_settings",
					Error:    "invalid omlx settings json: " + jerr.Error(),
				}
			}
			port := cfg.Server.Port
			if port <= 0 {
				port = 8000
			}
			candidateURL := fmt.Sprintf("http://127.0.0.1:%d", port)
			apiKey := strings.TrimSpace(cfg.Auth.APIKey)
			running, perr := probeLocalEngineURL(ctx, candidateURL, apiKey)
			det := localEngineDetection{
				Detected:  true,
				Running:   running,
				EngineURL: candidateURL,
				APIKey:    apiKey,
				Source:    "omlx_settings",
			}
			if !running && perr != nil {
				msg := perr.Error()
				if apiKey != "" {
					msg = strings.ReplaceAll(msg, apiKey, "[redacted]")
				}
				det.Error = msg
			}
			return det
		}
		if !os.IsNotExist(err) {
			return localEngineDetection{
				Detected: true,
				Source:   "omlx_settings",
				Error:    err.Error(),
			}
		}
	}

	fallback := strings.TrimRight(strings.TrimSpace(fallbackURL), "/")
	if fallback == "" {
		fallback = currentLocalEngineFallbackURL()
	}
	if fallback == "" {
		return localEngineDetection{}
	}
	running, _ := probeLocalEngineURL(ctx, fallback, "")
	if !running {
		return localEngineDetection{}
	}
	return localEngineDetection{
		Detected:  true,
		Running:   true,
		EngineURL: fallback,
		Source:    "fallback",
	}
}

func handleEngineAutofill(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")

	var reqBody engineAutofillRequest
	if r.Method == http.MethodPost && r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
	}

	det := detectLocalEngine(r.Context())
	resp := engineAutofillResponse{
		Detected:  det.Detected,
		Running:   det.Running,
		EngineURL: det.EngineURL,
		HasAPIKey: det.APIKey != "",
		Source:    det.Source,
		Error:     det.Error,
	}

	if r.Method == http.MethodPost && det.Running {
		existingURL := strings.TrimSpace(db.GetSetting("dragonfly_engine_url", ""))
		if det.EngineURL != "" && (existingURL == "" || reqBody.Force) {
			if err := db.SetSetting("dragonfly_engine_url", det.EngineURL); err != nil {
				resp.Error = err.Error()
			} else {
				resp.FilledURL = true
			}
		}
		existingKey := strings.TrimSpace(db.GetSetting("dragonfly_engine_api_key", ""))
		if det.APIKey != "" && (existingKey == "" || reqBody.Force) {
			if err := db.SetSetting("dragonfly_engine_api_key", det.APIKey); err != nil {
				if resp.Error == "" {
					resp.Error = err.Error()
				}
			} else {
				resp.FilledAPIKey = true
			}
		}
		if resp.FilledURL || resp.FilledAPIKey {
			realtime.Notify(realtime.SettingsChanged)
		}
	}

	_ = json.NewEncoder(w).Encode(resp)
}

var (
	prewarmHookOnce       sync.Once
	prewarmMu             sync.Mutex
	prewarmTimers         = map[string]*time.Timer{}
	enginePrewarmDebounce = 2 * time.Second
)

func setEnginePrewarmDebounceForTest(d time.Duration) func() {
	prewarmMu.Lock()
	old := enginePrewarmDebounce
	enginePrewarmDebounce = d
	prewarmMu.Unlock()
	return func() {
		prewarmMu.Lock()
		enginePrewarmDebounce = old
		prewarmMu.Unlock()
	}
}

// RegisterEnginePrewarmHook registers a debounced commit hook on the indexer to
// push non-secret, non-ignored project snippets to Dragonfly Engine when enabled.
func RegisterEnginePrewarmHook() {
	prewarmHookOnce.Do(func() {
		indexer.RegisterCommitHook(scheduleEnginePrewarm)
	})
}

func scheduleEnginePrewarm(projectPath string) {
	if projectPath == "" || !flags.Enabled(flags.KeyDragonflyEngine) {
		return
	}
	prewarmMu.Lock()
	delay := enginePrewarmDebounce
	if t, ok := prewarmTimers[projectPath]; ok {
		t.Stop()
	}
	prewarmTimers[projectPath] = time.AfterFunc(delay, func() {
		prewarmMu.Lock()
		delete(prewarmTimers, projectPath)
		prewarmMu.Unlock()
		pushEnginePrewarm(projectPath)
	})
	prewarmMu.Unlock()
}

func pushEnginePrewarm(projectPath string) {
	client := engineClientFromSettings()
	if !client.Enabled() {
		return
	}
	texts := collectSafeDraftTexts(projectPath, 20)
	if len(texts) == 0 {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, _ = client.Prewarm(ctx, engineclient.PrewarmRequest{
		RepoID: safeRepoSlug(projectPath),
		Texts:  texts,
		Weight: 1,
	})
}

func isSecretOrIgnoredPath(rel string) bool {
	base := strings.ToLower(filepath.Base(rel))
	if strings.HasPrefix(base, ".env") || strings.HasSuffix(base, ".pem") || strings.HasSuffix(base, ".key") || strings.HasSuffix(base, ".p12") {
		return true
	}
	if strings.Contains(base, "secret") || strings.Contains(base, "credential") {
		return true
	}
	return false
}

func collectSafeDraftTexts(projectPath string, maxFiles int) []string {
	ign := ignorefiles.New(projectPath, []string{"node_modules", ".git", "vendor"})
	var texts []string
	_ = filepath.WalkDir(projectPath, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "node_modules" || name == "vendor" {
				return filepath.SkipDir
			}
			if ign != nil && path != projectPath && ign.Excluded(path, true) {
				return filepath.SkipDir
			}
			return nil
		}
		if len(texts) >= maxFiles {
			return fs.SkipAll
		}
		rel, rerr := filepath.Rel(projectPath, path)
		if rerr != nil || isSecretOrIgnoredPath(rel) {
			return nil
		}
		if ign != nil && ign.Excluded(path, false) {
			return nil
		}
		info, ierr := d.Info()
		if ierr != nil || info.Size() == 0 || info.Size() > 256*1024 {
			return nil
		}
		raw, rerr := os.ReadFile(path)
		if rerr != nil || !utf8.Valid(raw) {
			return nil
		}
		texts = append(texts, string(raw))
		return nil
	})
	return texts
}
