package mcp

import (
	stdctx "context"
	"encoding/json"
	"os"
	"strings"

	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/engineclient"
	"github.com/coma-toast/dragonfly/internal/flags"
	"github.com/coma-toast/dragonfly/internal/ngramopt"
	"github.com/coma-toast/dragonfly/internal/trail"
)

func optimizeRepoTool() Tool {
	return Tool{
		Name:        "optimize_repo",
		Description: "Analyze a repository for N-gram cache fragmentation (local synonym drift, naming/casing drift, function verb prefixes, boilerplate idioms) and return ranked, simulated refactoring clusters with explicit tokenizer_mode.",
		InputSchema: map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"project_path":     map[string]string{"type": "string", "description": "Absolute path to the repository root"},
				"scope":            map[string]string{"type": "string", "description": "Optional relative path prefix to scope analysis"},
				"include_exported": map[string]interface{}{"type": "boolean", "description": "Opt in to include exported/public function signature unification (default false)"},
			},
			"required": []string{"project_path"},
		},
		Tier:     TierCore,
		ReadOnly: true,
	}
}

func getDraftContextTool() Tool {
	return Tool{
		Name:        "get_draft_context",
		Description: "Fetch indexed AST draft snippets and repo N-gram ID for Dragonfly Engine speculative prewarming (gated by feature_dragonfly_engine).",
		InputSchema: map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
				"session_id":   map[string]string{"type": "string", "description": "Optional session ID for trail-prioritized draft context"},
			},
			"required": []string{"project_path"},
		},
		Tier:     TierCore,
		ReadOnly: true,
	}
}

func engineConfigFromMCP() engineclient.Config {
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

func engineClientFromMCP() *engineclient.Client {
	return engineclient.New(engineConfigFromMCP())
}

func handleOptimizeRepo(projectPath, scope string, includeExported bool) string {
	res, err := ngramopt.ExtractRepo(projectPath, ngramopt.ScanOptions{
		Scope:           scope,
		IncludeExported: includeExported,
	})
	if err != nil {
		b, _ := json.Marshal(map[string]string{"error": err.Error()})
		return string(b)
	}
	if includeExported {
		res.Config.AllowPublicRenames = true
	}
	client := engineClientFromMCP()
	tok, _ := ngramopt.NewTokenizer(ngramopt.TokenizerConfig{EngineClient: client})
	analytics := &ngramopt.AnalyticsContext{}
	if client.Enabled() {
		// Best-effort stats enrichment; standalone fallback requires zero connectivity.
		if st, err := client.GetStats(stdctx.Background(), ""); err == nil && st.Connected {
			analytics.EngineStats = &st
		}
	}
	clusters := ngramopt.DetectClusters(*res, res.Config, tok, analytics)
	report := ngramopt.ScoreAndRank(clusters, *res, tok, analytics)
	b, _ := json.Marshal(report)
	return string(b)
}

func handleGetDraftContext(projectPath, sessionID string) string {
	var texts []string
	seen := map[string]bool{}
	add := func(s string) {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			return
		}
		seen[s] = true
		texts = append(texts, s)
	}
	if sessionID != "" {
		for _, entry := range trail.ForSession(sessionID, 10) {
			for _, h := range entry.TopHits {
				add(h)
			}
		}
	}
	if projectPath != "" {
		if conn, err := db.IndexReader(); err == nil {
			rows, qerr := conn.Query(`SELECT file, name, COALESCE(skeleton, '') FROM symbols WHERE project_path = ? LIMIT 16`, projectPath)
			if qerr == nil {
				defer rows.Close()
				for rows.Next() {
					var file, name, skel string
					if rows.Scan(&file, &name, &skel) == nil {
						if skel != "" {
							add(file + ": " + skel)
						} else {
							add(file + ": " + name)
						}
					}
				}
			}
		}
	}
	if texts == nil {
		texts = []string{}
	}
	b, _ := json.Marshal(map[string]any{
		"project_path":    projectPath,
		"ast_draft_texts": texts,
	})
	return string(b)
}
