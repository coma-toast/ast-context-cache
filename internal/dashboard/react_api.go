package dashboard

import (
	"encoding/json"
	"net/http"
	"os"
	"runtime"
	"time"

	"github.com/coma-toast/dragonfly/internal/cache"
	"github.com/coma-toast/dragonfly/internal/dashboard/components"
	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/embedqueue"
	"github.com/coma-toast/dragonfly/internal/instance"
	"github.com/coma-toast/dragonfly/internal/mcp"
	"github.com/coma-toast/dragonfly/internal/startup"
	"github.com/coma-toast/dragonfly/internal/sys"
	"github.com/coma-toast/dragonfly/internal/version"
)

const (
	selectDashboardStatsBaseQuery = "SELECT COUNT(*), COUNT(DISTINCT session_id), COALESCE(SUM(result_chars),0), COALESCE(AVG(duration_ms),0), " + tokensSavedSum + ", " + dedupTokensSum + ", " + savingsVsFilesSum + " FROM queries WHERE "
)

func registerReactAPI(mux *http.ServeMux) {
	mux.HandleFunc("/api/dashboard/health", handleDashboardHealthJSON)
	mux.HandleFunc("/api/dashboard/stats", handleDashboardStatsJSON)
	mux.HandleFunc("/api/dashboard/weekly-digest", handleDashboardWeeklyDigestJSON)
	mux.HandleFunc("/api/dashboard/feature-coverage", handleDashboardFeatureCoverageJSON)
	mux.HandleFunc("/api/dashboard/context-sessions", handleDashboardContextSessionsJSON)
	mux.HandleFunc("/api/dashboard/index-health", handleDashboardIndexHealthJSON)
	mux.HandleFunc("/api/dashboard/memory", handleDashboardMemoryJSON)
	mux.HandleFunc("/api/dashboard/settings", handleDashboardSettingsJSON)
	mux.HandleFunc("/api/dashboard/recent-split", handleDashboardRecentSplitJSON)
	mux.HandleFunc("/api/dashboard/recent-logs", handleDashboardRecentLogsJSON)
	mux.HandleFunc("/api/dashboard/mcp-tier", handleDashboardMCPTierJSON)
	mux.HandleFunc("/api/dashboard/flags", handleDashboardFlagsJSON)
	mux.HandleFunc("/api/dashboard/network", handleDashboardNetworkJSON)
	mux.HandleFunc("/api/dashboard/host-usage", handleDashboardHostUsageJSON)
	registerAnalyticsAPI(mux)
	registerHandoffAPI(mux)
	registerInstallerAPI(mux)
	registerKBAPI(mux)
}

func handleDashboardRecentLogsJSON(w http.ResponseWriter, r *http.Request) {
	logs, path, truncated, opts := buildRecentLogsForDashboard()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"lines":          logs,
		"path":           path,
		"file_truncated": truncated,
		"tail_lines":     opts.TailLines,
	})
}

func handleDashboardHealthJSON(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(buildHealthData())
}

func buildHealthData() components.Health {
	state, lastUse := mcp.EmbedderState()
	embedErr := mcp.EmbedderError()
	eq := embedqueue.Snapshot()
	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)
	heapMB := float64(memStats.HeapAlloc) / (1024 * 1024)
	h := components.Health{
		EmbedderState:         state,
		EmbedderError:         embedErr,
		EmbedderLast:          lastUse,
		QueueWorkers:          eq.Workers,
		QueueWorkersEffective: eq.WorkersEffective,
		QueueWorkersLive:      eq.WorkersLive,
		QueueThroughput:       eq.Throughput,
		QueueQueued:           eq.Queued,
		QueuePending:          eq.Pending,
		QueuePendingPeak:      eq.PendingPeak,
		QueueInFlight:         eq.InFlight,
		QueueHighCap:          eq.HighCap,
		QueueLowCap:           eq.LowCap,
		CacheHitRatio:         cache.Candidates.HitRatio(),
		HeapMB:                heapMB,
		CPUPercent:            sys.ProcessCPUPercent(),
		Uptime:                time.Since(serverStartTime),
		Version:               version.Version,
		AbnormalPreviousRun:   embedqueue.AbnormalPreviousRun(),
		InstanceName:          instance.Current().Value,
		DataDirPhase: func() string {
			if startup.DataDirUnavailable() {
				return "data_dir_unavailable"
			}
			return ""
		}(),
	}
	applyActiveEmbedderHealth(&h)
	overlayStartupEmbedder(&h.EmbedderState, &h.EmbedderError, &h.EmbedBackend)
	return h
}

func handleDashboardStatsJSON(w http.ResponseWriter, r *http.Request) {
	pid := r.URL.Query().Get("project_id")
	s := components.Stats{}
	h := ValueHeuristic{HeuristicApproximate: true, HeuristicLabel: "approximate", WindowDays: StatsWindowDays}
	if usageDBReady() {
		todayStart := time.Now().Format("2006-01-02") + "T00:00:00"
		tomorrowStart := time.Now().AddDate(0, 0, 1).Format("2006-01-02") + "T00:00:00"
		where, args := statsQueriesWhere(pid)
		db.DB.QueryRow(selectDashboardStatsBaseQuery+where, args...).
			Scan(&s.TotalQueries, &s.Sessions, &s.TotalChars, &s.AvgDurationMs, &s.TokensSaved, &s.DedupTokensSaved, &s.SavingsVsFiles)
		fillTodayStats(pid, todayStart, tomorrowStart, &s)
		fillVirtualContextStats(&s, pid)
		fillLedgerStats(&s, pid)
		returned, baseline := queryTokensReturnedAndBaseline(pid, StatsWindowDays)
		h = computeValueHeuristic(s.TokensSaved, returned, baseline, StatsWindowDays)
		s.SymbolBaseline = h.ApproxBaselineTokens
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(struct {
		components.Stats
		statsWithHeuristic
	}{
		Stats: s,
		statsWithHeuristic: statsWithHeuristic{
			ApproxBaselineTokens: h.ApproxBaselineTokens,
			ApproxTokensReturned: h.ApproxTokensReturned,
			ApproxRoundsAvoided:  h.ApproxRoundsAvoided,
			HeuristicApproximate: h.HeuristicApproximate,
			HeuristicLabel:       h.HeuristicLabel,
		},
	})
}

func handleDashboardIndexHealthJSON(w http.ResponseWriter, r *http.Request) {
	pid := r.URL.Query().Get("project_id")
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(buildIndexHealth(pid))
}

func handleDashboardMemoryJSON(w http.ResponseWriter, r *http.Request) {
	pid := r.URL.Query().Get("project_id")
	page := parseDocSourcesPageQuery(r)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(buildMemory(pid, page))
}

func handleDashboardSettingsJSON(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	data := buildSettingsData(settingsBuildOpts{loadEmbedModels: true})
	redactEmbedSecrets(&data)
	json.NewEncoder(w).Encode(data)
}

// redactEmbedSecrets swaps the embed bearer and API keys for set markers: the browser never
// receives them, and the Settings form leaves a blank secret unchanged.
func redactEmbedSecrets(data *components.SettingsData) {
	data.EmbedHTTPBearerSet, data.EmbedOpenAIAPIKeySet = data.EmbedHTTPBearer != "", data.EmbedOpenAIAPIKey != ""
	data.EmbedHTTPBearer, data.EmbedOpenAIAPIKey = "", ""
	data.DragonflyEngineAPIKeySet = data.DragonflyEngineAPIKey != ""
	data.DragonflyEngineAPIKey = ""
}

func handleDashboardRecentSplitJSON(w http.ResponseWriter, r *http.Request) {
	pid := r.URL.Query().Get("project_id")
	mcpQ, idxQ := buildRecentQueries(pid, 50)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"mcp":      mcpQ,
		"indexing": idxQ,
	})
}

// handleDashboardMCPTierJSON used to re-derive the tier from os.Getenv itself
// (defaulting an unset var to "extended") instead of asking the MCP server
// for its actual live config — mcp.DefaultConfig's real default is
// TierComplete, not "extended", so this endpoint reported the wrong tier
// whenever AST_MCP_TIER was unset. Reads mcp.GetConfig() instead, which also
// lets it surface code_mode and per-tool overrides it previously omitted.
// tools_json_path is the file the server actually loads, so AST_MCP_TOOLS_CONFIG
// is honored rather than assuming ~/.astcache/tools.json (BF-3).
func handleDashboardMCPTierJSON(w http.ResponseWriter, r *http.Request) {
	cfg := mcp.GetConfig()
	toolsPath := mcp.ToolsConfigPath()
	var toolsExists bool
	if _, err := os.Stat(toolsPath); err == nil {
		toolsExists = true
	}
	overrides := make(map[string]interface{}, len(cfg.ToolConfigs))
	for name, tc := range cfg.ToolConfigs {
		if tc == nil {
			continue
		}
		overrides[name] = map[string]interface{}{
			"enabled": tc.Enabled,
			"tier":    string(tc.Tier),
		}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"tier":              string(cfg.ActiveTier),
		"code_mode":         cfg.CodeMode,
		"tool_overrides":    overrides,
		"tools_json_path":   toolsPath,
		"tools_json_exists": toolsExists,
	})
}
