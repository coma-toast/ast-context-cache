package dashboard

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/engineclient"
	"github.com/coma-toast/ast-context-cache/internal/flags"
	"github.com/coma-toast/ast-context-cache/internal/ignorefiles"
	"github.com/coma-toast/ast-context-cache/internal/indexer"
	"github.com/coma-toast/ast-context-cache/internal/trail"
)

type engineStatsAPIResponse struct {
	Enabled      bool              `json:"enabled"`
	Connected    bool              `json:"connected"`
	Mode         string            `json:"mode,omitempty"`
	Totals       map[string]any    `json:"totals,omitempty"`
	Repos        []map[string]any  `json:"repos,omitempty"`
	LoadedVocabs map[string]string `json:"loaded_vocabs,omitempty"`
	Error        string            `json:"error,omitempty"`
}

type engineDraftContextResponse struct {
	Enabled       bool     `json:"enabled"`
	ProjectPath   string   `json:"project_path,omitempty"`
	NgramRepoID   string   `json:"ngram_repo_id"`
	ASTDraftTexts []string `json:"ast_draft_texts"`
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

func engineClientFromSettings() *engineclient.Client {
	enabled := flags.Enabled(flags.KeyDragonflyEngine)
	baseURL := strings.TrimSpace(db.GetSetting("dragonfly_engine_url", ""))
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("DRAGONFLY_ENGINE_URL"))
	}
	apiKey := strings.TrimSpace(db.GetSetting("dragonfly_engine_api_key", ""))
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("DRAGONFLY_ENGINE_API_KEY"))
	}
	return engineclient.New(engineclient.Config{
		Enabled: enabled,
		BaseURL: baseURL,
		APIKey:  apiKey,
	})
}

func handleEngineStats(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if !flags.Enabled(flags.KeyDragonflyEngine) {
		_ = json.NewEncoder(w).Encode(engineStatsAPIResponse{Enabled: false, Connected: false})
		return
	}
	client := engineClientFromSettings()
	repoID := safeRepoSlug(r.URL.Query().Get("project_path"))
	stats, err := client.GetStats(r.Context(), repoID)
	resp := engineStatsAPIResponse{
		Enabled:      true,
		Connected:    stats.Connected,
		Mode:         stats.Mode,
		Totals:       stats.Totals,
		Repos:        stats.Repos,
		LoadedVocabs: stats.LoadedVocabs,
		Error:        stats.Error,
	}
	if err != nil && resp.Error == "" {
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
