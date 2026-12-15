package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"

	"github.com/coma-toast/ast-context-cache/internal/flags"
)

type ToolConfig struct {
	Enabled     bool   `json:"enabled"`
	Tier        Tier   `json:"tier"`
	Description string `json:"description"`
}

// ToolsConfigPath is the per-tool overrides file: $DRAGONFLY_MCP_TOOLS_CONFIG,
// else $AST_MCP_TOOLS_CONFIG, else ~/.dragonfly/tools.json (falling back to an
// existing ~/.astcache/tools.json). The dashboard reports the same path the server loads.
func ToolsConfigPath() string {
	for _, envKey := range []string{"DRAGONFLY_MCP_TOOLS_CONFIG", "AST_MCP_TOOLS_CONFIG"} {
		if p := os.Getenv(envKey); p != "" {
			return p
		}
	}
	home, _ := os.UserHomeDir()
	primary := filepath.Join(home, ".dragonfly", "tools.json")
	if _, err := os.Stat(primary); err == nil {
		return primary
	}
	legacy := filepath.Join(home, ".astcache", "tools.json")
	if _, err := os.Stat(legacy); err == nil {
		return legacy
	}
	return primary
}

func LoadToolConfigs() map[string]*ToolConfig {
	path := ToolsConfigPath()
	data, err := os.ReadFile(path)
	if err != nil {
		return make(map[string]*ToolConfig)
	}
	var configs map[string]*ToolConfig
	if err := json.Unmarshal(data, &configs); err != nil {
		return make(map[string]*ToolConfig)
	}
	for _, c := range configs {
		if c != nil && c.Tier != "" {
			c.Tier = ParseTier(string(c.Tier))
		}
	}
	return configs
}

func SaveToolConfigs(configs map[string]*ToolConfig) error {
	path := ToolsConfigPath()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(configs, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

type toolDenyReason int

const (
	denyNone toolDenyReason = iota
	denyUnknown
	denyDisabled
	denyTier
	denyCodeMode
	denyFlag
)

func effectiveRequiredTier(t Tool, cfg ServerConfig) Tier {
	if conf, ok := cfg.ToolConfigs[t.Name]; ok && conf.Tier != "" {
		return conf.Tier
	}
	return t.Tier
}

// toolAccess requires the tool's feature flags, tools.json, and the tier to all allow it (FF-8).
// The flag is checked first so a call to a feature that is off reports feature_disabled.
func toolAccess(t Tool, cfg ServerConfig) (bool, toolDenyReason) {
	if !flags.ToolEnabled(t.Name) {
		return false, denyFlag
	}
	if conf, ok := cfg.ToolConfigs[t.Name]; ok && !conf.Enabled {
		return false, denyDisabled
	}
	if !TierIncludes(cfg.ActiveTier, effectiveRequiredTier(t, cfg)) {
		return false, denyTier
	}
	if t.Name == "execute_code" && !cfg.CodeMode {
		return false, denyCodeMode
	}
	return true, denyNone
}

// ToolDenyMessage explains why a tool call was rejected.
func ToolDenyMessage(toolName string, cfg ServerConfig, reason toolDenyReason) string {
	switch reason {
	case denyFlag:
		if key := flags.ToolDisabledBy(toolName); key != "" {
			return "feature_disabled: " + toolName + " is turned off by feature flag " + key
		}
		return "feature_disabled: " + toolName
	case denyDisabled:
		return "tool disabled in tools config: " + toolName
	case denyTier:
		return "tool not available at server tier " + string(cfg.ActiveTier) + ": " + toolName
	case denyCodeMode:
		return "execute_code disabled (set AST_MCP_CODE_MODE or enable in policy): " + toolName
	case denyUnknown:
		return "unknown tool: " + toolName
	default:
		return "tool not allowed: " + toolName
	}
}

func toolAccessByName(toolName string, cfg ServerConfig) (bool, toolDenyReason) {
	for _, t := range GetTools() {
		if t.Name == toolName {
			return toolAccess(t, cfg)
		}
	}
	return false, denyUnknown
}

// Arguments shared by the four code tools (get_context_capsule, search_semantic,
// get_file_context, retrieve).
var (
	codeOutputSchema = map[string]any{
		"type": "string", "enum": []string{outputText, outputJSON, outputLocations},
		"description": "Response format: 'text' (default: a summary line, then a heading and fenced block per symbol), 'json' (the structured body), 'locations' (one file:lines kind name score line per hit)",
	}
	codeDebugSchema   = map[string]string{"type": "boolean", "description": "Keep timings, pipeline counts and cache stats in the body instead of _meta (default false)"}
	codeOffloadSchema = map[string]string{"type": "boolean", "description": "Store a result over the offload threshold as a ctx_* note and return a head plus the ref (default true); false returns it whole"}
)

func GetTools() []Tool {
	return []Tool{
		{
			Name:        "get_context_capsule",
			Description: "Search indexed code symbols using hybrid BM25+vector search. Returns matching functions, classes, types with file paths, line ranges. May include code_script_hints (output=json; _meta.hints otherwise) when a bundled or repo JS script fits the query/results. Supports mode: 'auto' (default: full source for the top 3 hits, skeletons for the rest), 'full' (source for every hit), 'skeleton' (signatures only), 'summary' (cached summaries for navigation only; read source before editing), 'edit' (the top hit's exact source plus skeletons of the functions it calls). Weak queries return no_match instead of loose hits; withheld counts hits held back. Supports Python, JS/TS, Go, Bash, Fish.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query":              map[string]string{"type": "string", "description": "Search query (function name, class name, type name, or keywords)"},
					"project_path":       map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"mode":               map[string]string{"type": "string", "description": "Response mode: 'auto' (default: full source for the top 3 hits, skeletons for the rest), 'skeleton', 'summary' (navigation only), 'full', 'edit' (top hit's source plus its callees' skeletons)"},
					"session_id":         map[string]string{"type": "string", "description": "Session ID for dedup. If provided, symbols already returned in this session are skipped."},
					"token_budget":       map[string]string{"type": "integer", "description": "Max tokens to return (default 4000). Results are packed greedily by score until budget is exhausted."},
					"limit":              map[string]string{"type": "integer", "description": "Max candidate symbols to consider (default 30, max 100)."},
					"path_prefix":        map[string]string{"type": "string", "description": "Optional: only symbols under this path (project-relative, e.g. internal/mcp) or absolute path prefix."},
					"language":           map[string]string{"type": "string", "description": "Optional: filter by language (go, python, typescript, javascript, rust, ...). Uses file extensions."},
					"kinds":              map[string]string{"type": "string", "description": "Optional: comma-separated symbol kinds to include (e.g. function,method)."},
					"kind":               map[string]string{"type": "string", "description": "Optional: single symbol kind filter (same as one entry in kinds)."},
					"min_relative_score": map[string]string{"type": "number", "description": "Optional: withhold hits scoring below this fraction of the top hit's score (default from settings)."},
					"collapse":           map[string]string{"type": "boolean", "description": "Fold test, mock, vendored, generated and duplicate hits into a collapsed list (default true; skipped when the query is about tests)."},
					"output":             codeOutputSchema,
					"debug":              codeDebugSchema,
					"offload":            codeOffloadSchema,
				},
				"required": []string{"query", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "index_files",
			Description: "Index source files using tree-sitter AST parsing. Container projects auto-link already-indexed subdirectories and skip duplicate indexing; search includes linked subprojects. A single file is indexed synchronously ({indexed}). A directory runs as a background job: if it finishes within ~2s you get {indexed, status: completed}; otherwise the call returns immediately with {job_id, status: queued|running, files_done, poll} — poll index_status for progress. Repeat calls for a directory already being indexed join that job (already_running: true).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"path":         map[string]string{"type": "string", "description": "Absolute path to file or directory to index"},
					"project_path": map[string]string{"type": "string", "description": "Project root path for grouping indexed symbols"},
				},
				"required": []string{"path", "project_path"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "index_status",
			Description: "Get statistics about indexed symbols in a project. Returns own and linked subproject counts when container links exist. retention shows the project's retention (days or never), its source (default, pinned, base_clone, space, explicit, with who set it), last activity and days_until_dormant; waking: true while a project that was dormant is re-indexing. Without project_path, dormancy lists the instance settings and every dormant project. resources reports the server's open file descriptors against its limit (level ok|warning|critical) and the file-watcher backend; watcher shows this project's watcher, or blocked_reason when the path is a container of projects (e.g. ~/spaces) that is never watched. index_jobs lists recent directory index_files jobs (newest first: job_id, status queued|running|completed|failed, files_done, symbols_indexed, elapsed_ms, error); indexing: true while one is active. disk_pressure appears when the data volume is low on free space (embedding throttled or paused).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Project root path (optional, returns all if omitted)"},
				},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		setRetentionToolDef(),
		{
			Name:        "get_impact_graph",
			Description: "Find the blast radius of a symbol. Returns files that import or depend on the given symbol, enabling impact analysis before making changes. Call this before changing or deleting an exported symbol. Requires project to be indexed first.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"symbol":       map[string]string{"type": "string", "description": "Symbol name (function, class, type, or module name) to analyze"},
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
				},
				"required": []string{"symbol", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "diff_impact",
			Description: "Blast radius of a whole branch or pull request. Diffs base_ref...head_ref (or, with pr set, fetches that GitHub PR's changed files via gh without checking the branch out), collects the indexed symbols those files define, and returns which other files still depend on each one. Searches sibling worktrees of the same repo, so callers on other branches are included. Use pr to ask whether another open PR already touches a file or symbol you are about to change. Call this before opening or merging a branch that changes exported symbols.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Absolute path to an indexed local checkout of the repo"},
					"base_ref":     map[string]string{"type": "string", "description": "Git ref to diff from (default origin/main); ignored when pr is set"},
					"head_ref":     map[string]string{"type": "string", "description": "Git ref to diff to (default HEAD); ignored when pr is set"},
					"pr":           map[string]string{"type": "integer", "description": "GitHub pull request number to analyze instead of local refs; the branch does not need to be checked out"},
					"repo":         map[string]string{"type": "string", "description": "owner/name for the pr lookup (default: the project's origin remote)"},
				},
				"required": []string{"project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "check_symbol_exists",
			Description: "Fast existence check for a symbol name before trusting a reference to it. Returns whether the name is declared anywhere in the indexed repo (including sibling worktrees on other branches) and every file and line that declares it.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"symbol":       map[string]string{"type": "string", "description": "Symbol name to look up (case-insensitive): a bare name (load_model) or a member qualified by its class (LlamaCppClient.load_model)"},
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
				},
				"required": []string{"symbol", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "check_deletion_safety",
			Description: "Guardrail before removing code. Compares a file against base_ref, finds the symbols the change deletes, and reports which of them are still referenced by other files (unsafe) versus which have no remaining callers (safe). Sibling worktrees of the same repo are searched too. Call this before committing a change that deletes functions, types, or other symbols.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"file":         map[string]string{"type": "string", "description": "File being trimmed, absolute or relative to the project root"},
					"base_ref":     map[string]string{"type": "string", "description": "Git ref holding the pre-change version (default origin/main)"},
				},
				"required": []string{"project_path", "file"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "cache_summary",
			Description: "Store a summary for a file or symbol. LLMs call this to 'write back' what they learned about code. Summaries are cached and used by get_context in summary mode to dramatically reduce tokens. The file (and symbol, if given) must already be indexed; unknown symbols are rejected with an error.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"file":         map[string]string{"type": "string", "description": "Absolute path to the file"},
					"symbol":       map[string]string{"type": "string", "description": "Indexed symbol name, or Class.method for a member (optional, omit for file-level summary)"},
					"summary":      map[string]string{"type": "string", "description": "The summary text to cache"},
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
				},
				"required": []string{"file", "summary", "project_path"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "store_context",
			Description: "Store arbitrary conversation or code notes as virtual context with a stable ref (ctx_*). Use before host compaction: keep refs in chat, fetch later. Returns virtual_tokens_stored and session/global quota stats. For KV repair archives use kind=kv_repair or tags containing kv_repair plus metadata (model_id, kv_quant, trigger_hint).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"content":        map[string]string{"type": "string", "description": "Text to offload (markdown OK)"},
					"session_id":     map[string]string{"type": "string", "description": "Conversation session ID (required)"},
					"label":          map[string]string{"type": "string", "description": "Short title for the note"},
					"project_path":   map[string]string{"type": "string", "description": "Optional project association"},
					"tags":           map[string]string{"type": "string", "description": "Optional comma-separated tags or JSON array (include kv_repair for repair archives)"},
					"kind":           map[string]string{"type": "string", "description": "Optional note kind (kv_repair for golden text archives used on KV cache miss/quality repair; pinned for a per-project pinned note that survives compaction and is returned by open_handoff and SessionStart — change rarely, changes move the host's cached prefix)"},
					"metadata":       map[string]string{"type": "object", "description": "Optional metadata object (model_id, kv_quant, token_count, trigger_hint, chunk_offset)"},
					"extract_memory": map[string]string{"type": "boolean", "description": "Also save explicitly marked lines as session-scoped mem_* entries: only lines starting with FACT:, RULE:, PREFERENCE:, EVENT:, CONFIG_CHANGE:, or DISCOVERY:. Headings, prose, and fenced code are ignored; text is kept as written. Response: memory_extracted (ref, kind, line) and memory_skipped (marked lines that could not be parsed)."},
				},
				"required": []string{"content", "session_id"},
			},
			Tier: TierExtended,
		},
		editContextTool(),
		defineContextFnTool(),
		applyContextFnTool(),
		listContextFnsTool(),
		{
			Name:        "fetch_context",
			Description: "Retrieve stored virtual context by ref(s). Primary recovery path after compaction or KV cache miss. Pass repair_reason (cache_miss, quality, manual) when fetching a kv_repair archive for observability.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"refs":          map[string]string{"type": "string", "description": "Single ref or array of ctx_* refs"},
					"session_id":    map[string]string{"type": "string", "description": "If set, reject refs from other sessions"},
					"repair_reason": map[string]string{"type": "string", "description": "Optional repair trigger: cache_miss, quality, or manual (logged for kv_repair metrics)"},
				},
				"required": []string{"refs"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "report_kv_repair_event",
			Description: "Report a KV repair signal (cache miss, quality degradation, or manual) before or after fetch_context. Closes observability gap when host detects miss but agent has not fetched yet.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"reason":       map[string]string{"type": "string", "description": "cache_miss, quality, manual, or proactive"},
					"outcome":      map[string]string{"type": "string", "description": "Optional: success, failed, or skipped after re-prefill attempt"},
					"session_id":   map[string]string{"type": "string", "description": "Session ID"},
					"project_path": map[string]string{"type": "string", "description": "Optional project path"},
					"ref":          map[string]string{"type": "string", "description": "Optional ctx_* ref"},
					"model_id":     map[string]string{"type": "string", "description": "Inference model id"},
					"kv_quant":     map[string]string{"type": "string", "description": "KV cache quant in use (e.g. q4_0, f16)"},
					"token_est":    map[string]string{"type": "integer", "description": "Estimated tokens affected"},
					"detail":       map[string]string{"type": "string", "description": "Short heuristic or error detail"},
				},
				"required": []string{"reason"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "list_context",
			Description: "List stored virtual context refs for a session (metadata only, no full content).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"session_id":   map[string]string{"type": "string", "description": "Session ID (required)"},
					"project_path": map[string]string{"type": "string", "description": "Optional project filter"},
					"limit":        map[string]string{"type": "integer", "description": "Max results (default 20)"},
					"expand":       map[string]string{"type": "boolean", "description": "Return full note objects instead of compact one-line summaries (MEM-10)"},
				},
				"required": []string{"session_id"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "get_pinned_note",
			Description: "Get the project-scoped pinned note directly.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Project path (required)"},
				},
				"required": []string{"project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "search_context",
			Description: "Find stored virtual context by keyword or meaning when refs are lost. Returns matching notes with access stats.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query":        map[string]string{"type": "string", "description": "Search query"},
					"session_id":   map[string]string{"type": "string", "description": "Strongly recommended session filter"},
					"project_path": map[string]string{"type": "string", "description": "Optional project filter"},
					"limit":        map[string]string{"type": "integer", "description": "Max results (default 5)"},
				},
				"required": []string{"query"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "flush_context",
			Description: "Delete stored virtual context to free quota. Scope: session_id, refs, or all=true. Invalidates ctx_* stubs in chat.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"session_id":   map[string]string{"type": "string", "description": "Flush all notes for this session"},
					"refs":         map[string]string{"type": "string", "description": "Delete specific ref(s)"},
					"project_path": map[string]string{"type": "string", "description": "Narrow session flush to one project"},
					"all":          map[string]string{"type": "boolean", "description": "Flush entire server inventory (explicit opt-in)"},
				},
			},
			Tier: TierExtended,
		},
		{
			Name:        "store_memory",
			Description: "Store structured memory (mem_* ref): fact, procedure, preference, event, config_change, or discovery. Facts and preferences supersede prior matching subject+predicate in scope; config_change supersedes prior matching target in scope. Supports optional Markdown body (max 16 KB), tags, actor/category/severity, secret redaction, and TTL. session_id is required only for session scope.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"kind":                enumProp("Memory kind: fact, procedure, preference, event, config_change, or discovery", "fact", "procedure", "preference", "event", "config_change", "discovery"),
					"session_id":          map[string]string{"type": "string", "description": "Required for session scope; optional for project or global scope (preference/event/config_change/discovery default to project when project_path is set, else global)"},
					"scope":               map[string]string{"type": "string", "description": "session, project, or global (defaults by kind: session for fact/procedure, project if project_path set else global for preference/event/config_change/discovery)"},
					"project_path":        map[string]string{"type": "string", "description": "Required for project scope"},
					"subject":             map[string]string{"type": "string", "description": "Fact/preference subject (e.g. user.testing)"},
					"predicate":           map[string]string{"type": "string", "description": "Fact/preference relation (default: is for fact, prefers for preference)"},
					"object":              map[string]string{"type": "string", "description": "Fact/preference object/value"},
					"rule":                map[string]string{"type": "string", "description": "Procedural rule text (LangMem procedural)"},
					"title":               map[string]string{"type": "string", "description": "Short headline (used by event, discovery, or any entry)"},
					"body":                map[string]string{"type": "string", "description": "Detailed Markdown body (max 16 KB; use store_context + source_ref for larger notes)"},
					"tags":                arrayProp("string", "Optional tags (array of strings or comma-separated list)"),
					"actor":               map[string]string{"type": "string", "description": "Who or what triggered or owns this entry (agent, user, or system)"},
					"category":            map[string]string{"type": "string", "description": "Optional grouping category (e.g. auth, build, infra)"},
					"severity":            enumProp("Optional severity for event/audit entries (event defaults to info)", "info", "warning", "error", "critical"),
					"target":              map[string]string{"type": "string", "description": "Config target key/file/service (required for config_change; supersedes prior active entry for same target in scope)"},
					"before_value":        map[string]string{"type": "string", "description": "Previous value before a config_change"},
					"after_value":         map[string]string{"type": "string", "description": "New value after a config_change (required with target unless body is provided)"},
					"reason":              map[string]string{"type": "string", "description": "Why the config_change or event occurred"},
					"occurred_at":         map[string]string{"type": "string", "description": "When the event/config_change occurred (RFC3339 or SQLite datetime; defaults to now for event/config_change)"},
					"invalidate_previous": map[string]string{"type": "boolean", "description": "For facts/preferences: supersede prior same subject+predicate (default true)"},
					"source_ref":          map[string]string{"type": "string", "description": "Optional ctx_* ref this was extracted from"},
					"ttl":                 map[string]string{"type": "string", "description": "Time-to-live duration: numeric days (e.g. '30') or suffixed unit ('30d', '12h', default 0 = never expires)"},
					"expires_at":          map[string]string{"type": "string", "description": "Absolute expiry time (SQLite datetime, e.g. '2026-11-01 00:00:00'); overrides ttl (MEM-8)"},
					"valid_at":            map[string]string{"type": "string", "description": "When the fact becomes true in the world (SQLite datetime); absent = system time (MEM-5)"},
					"invalid_at":          map[string]string{"type": "string", "description": "When the fact stops being true in the world (SQLite datetime); absent = still true (MEM-5)"},
				},
				"required": []string{"kind"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "recall_memory",
			Description: "Retrieve structured memory (fact, procedure, preference, event, config_change, discovery) within token_budget. Returns Tier-1 compact lines by default (cap 2000 tokens); pass expand=true or refs for Tier-2 full Markdown body and diffs (cap 8000 tokens). Supports as_of, since/until, tags, actor, and verified_only.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query":         map[string]string{"type": "string", "description": "Search query (optional; empty lists recent active memory)"},
					"refs":          arrayProp("string", "Fetch specific mem_* ref(s) directly with full Tier-2 details (array or comma-separated list)"),
					"session_id":    map[string]string{"type": "string", "description": "Session filter (recommended for session-scoped memory; optional for project/global)"},
					"project_path":  map[string]string{"type": "string", "description": "Project filter"},
					"kind":          map[string]string{"type": "string", "description": "Filter by kind: fact, procedure, preference, event, config_change, or discovery"},
					"kinds":         arrayProp("string", "Filter kinds: fact, procedure, preference, event, config_change, discovery"),
					"scope":         map[string]string{"type": "string", "description": "session, project, or global"},
					"tags":          arrayProp("string", "Filter entries matching any of these tags (array or comma-separated list)"),
					"actor":         map[string]string{"type": "string", "description": "Filter by actor"},
					"since":         map[string]string{"type": "string", "description": "Filter entries created/occurring at or after this time (RFC3339 or SQLite datetime)"},
					"until":         map[string]string{"type": "string", "description": "Filter entries created/occurring at or before this time (RFC3339 or SQLite datetime)"},
					"verified_only": map[string]string{"type": "boolean", "description": "Only return verified entries"},
					"as_of":         map[string]string{"type": "string", "description": "SQLite datetime: facts valid at this time (Zep temporal)"},
					"as_of_system":  map[string]string{"type": "boolean", "description": "Query system time (what was known) instead of world time (MEM-5)"},
					"expand":        map[string]string{"type": "boolean", "description": "Tier-2 expand: return full entries including Markdown body and before/after diffs instead of Tier-1 compact lines (raises token_budget cap from 2000 to 8000)"},
					"limit":         map[string]string{"type": "integer", "description": "Max entries (default 10)"},
					"token_budget":  map[string]string{"type": "integer", "description": "Max tokens in formatted output (default 800; Tier-1 cap 2000, Tier-2 cap 8000 with expand=true or refs)"},
					"repo_siblings": map[string]string{"type": "boolean", "description": "Also match project memories stored in other checkouts of the same repo (default true)"},
					"history":       map[string]string{"type": "boolean", "description": "Return full version chain with reasons/timestamps (MEM-3)"},
					"ref":           map[string]string{"type": "string", "description": "With history=true: single mem_* ref whose version chain to return"},
					"include_world": map[string]string{"type": "boolean", "description": "With history=true: include world-time rows too (default false)"},
				},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		handoffTool(),
		openHandoffTool(),
		scratchpadTool(),
		optimizeRepoTool(),
		getDraftContextTool(),
		{
			Name:        "forget_memory",
			Description: "Invalidate structured memory (soft-delete via valid_until). Modes: refs, subject+predicate, or all=true. With refs, each mem_* ref's scope is read from the stored entry (no scope/session_id needed) and only the named refs are touched; the response lists invalidated, not_found, already_invalid, and scope_mismatch refs, and sets error if no ref was invalidated or already invalid. all=true is limited by scope, session_id or project_path; with none of them it requires confirm=true.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"refs":         map[string]string{"type": "string", "description": "mem_* ref(s) to invalidate: one ref, a JSON array, or a comma-separated list"},
					"session_id":   map[string]string{"type": "string", "description": "Session for subject-based forget; with all=true, limits it to this session's entries"},
					"project_path": map[string]string{"type": "string", "description": "Project for subject-based forget; with all=true, limits it to this project's entries"},
					"subject":      map[string]string{"type": "string", "description": "Invalidate active fact with this subject"},
					"predicate":    map[string]string{"type": "string", "description": "Predicate (default is)"},
					"scope":        map[string]string{"type": "string", "description": "session, project, or global. For subject-based forget (default session). With refs it is optional and acts as a guard: refs outside it are reported in scope_mismatch"},
					"all":          map[string]string{"type": "boolean", "description": "Invalidate all active structured memory in the given scope, session_id or project_path (global entries only with scope=global)"},
					"confirm":      map[string]string{"type": "boolean", "description": "Required with all=true when no scope, session_id or project_path is given: invalidates every session's and project's memory"},
					"action":       map[string]string{"type": "string", "description": "Action: restore (MEM-4) or invalidate (default)"},
				},
			},
			Tier: TierExtended,
		},
		{
			Name:        "search_semantic",
			Description: "Semantic vector search over indexed code symbols. Finds symbols by meaning, not just text matching. Responses may include code_script_hints (output=json; _meta.hints otherwise) when a script fits. Supports mode (default skeleton), session_id, and token_budget like get_context_capsule.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query":              map[string]string{"type": "string", "description": "Natural language search query (e.g. 'function that handles user authentication')"},
					"project_path":       map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"limit":              map[string]string{"type": "integer", "description": "Max results to return (default 10)"},
					"doc_type":           map[string]string{"type": "string", "description": "Filter by document type: 'code', 'doc', etc. (optional)"},
					"session_id":         map[string]string{"type": "string", "description": "Session ID for dedup. If provided, symbols already returned in this session are skipped."},
					"token_budget":       map[string]string{"type": "integer", "description": "Max tokens to return. Results packed greedily by score until budget exhausted."},
					"path_prefix":        map[string]string{"type": "string", "description": "Optional: only symbols under this path (project-relative or absolute prefix)."},
					"language":           map[string]string{"type": "string", "description": "Optional: filter by language (go, python, typescript, ...)."},
					"kinds":              map[string]string{"type": "string", "description": "Optional: comma-separated symbol kinds to include."},
					"kind":               map[string]string{"type": "string", "description": "Optional: single symbol kind filter."},
					"min_relative_score": map[string]string{"type": "number", "description": "Optional: withhold hits scoring below this fraction of the top hit's score (default from settings)."},
					"collapse":           map[string]string{"type": "boolean", "description": "Fold test, mock, vendored, generated and duplicate hits into a collapsed list (default true; skipped when the query is about tests)."},
					"output":             codeOutputSchema,
					"debug":              codeDebugSchema,
					"offload":            codeOffloadSchema,
				},
				"required": []string{"query", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "get_project_map",
			Description: "Get a hierarchical overview of an indexed project's structure. Returns directories, files, and symbols at configurable depth. Use to understand a project in ~200 tokens instead of reading every file.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"depth":        map[string]string{"type": "integer", "description": "Detail level: 1=dirs only, 2=dirs+files (default), 3=files+symbols"},
				},
				"required": []string{"project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "get_file_context",
			Description: "Get all symbols in a specific file with mode-aware output. Returns function signatures, source code, or cached summaries for every symbol in the file. Supports mode: 'full' (source code), 'skeleton' (signatures only), 'summary' (cached summaries for navigation only; read source before editing), 'edit' (one symbol's exact source plus skeletons of the functions it calls; needs symbol).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"file":         map[string]string{"type": "string", "description": "Absolute path to the file"},
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"mode":         map[string]string{"type": "string", "description": "Response mode: 'skeleton' (default), 'full', 'summary' (cached summaries), 'auto' (same as skeleton), 'edit' (requires symbol)"},
					"symbol":       map[string]string{"type": "string", "description": "Symbol name or fqn to edit; required with mode=edit"},
					"session_id":   map[string]string{"type": "string", "description": "Session ID for dedup — skip symbols already returned in this session"},
					"token_budget": map[string]string{"type": "integer", "description": "Max tokens for symbol list (optional)"},
					"output":       codeOutputSchema,
					"debug":        codeDebugSchema,
					"offload":      codeOffloadSchema,
				},
				"required": []string{"file", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "analyze_dead_code",
			Description: "Find unused functions, classes, and imports in indexed code. Identifies symbols that are never called or imported, helping to identify code that can be removed.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"kind":         map[string]string{"type": "string", "description": "Type of symbols to check: 'function', 'class', 'method', 'import' (default: all)"},
				},
				"required": []string{"project_path"},
			},
			Tier:     TierExtended,
			ReadOnly: true,
		},
		{
			Name:        "analyze_complexity",
			Description: "Calculate cyclomatic complexity for functions and methods. Returns complexity scores to identify potentially hard-to-maintain code that may need refactoring.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"project_path": map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"threshold":    map[string]string{"type": "integer", "description": "Minimum complexity to report (default: 10)"},
					"limit":        map[string]string{"type": "integer", "description": "Max results to return (default: 20)"},
				},
				"required": []string{"project_path"},
			},
			Tier:     TierExtended,
			ReadOnly: true,
		},
		{
			Name:        "execute_code",
			Description: "Execute JavaScript in a sandbox against search JSON passed as data. Optional script_id loads a built-in or repo script from scripts/code-mode/. Only script output enters context; response includes tokens_saved (data size minus output). Requires complete tier and AST_MCP_CODE_MODE.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"code":         map[string]string{"type": "string", "description": "JavaScript to run. Omit when using script_id. DATA holds parsed JSON from data."},
					"script_id":    map[string]string{"type": "string", "description": "Built-in or repo script id (e.g. compact-symbol-list). Loads code when code is omitted."},
					"project_path": map[string]string{"type": "string", "description": "Project root for repo script lookup (required with script_id for repo overrides)."},
					"data":         map[string]string{"type": "string", "description": "JSON string of search results (or full prior tool JSON with results array)."},
					"timeout":      map[string]string{"type": "integer", "description": "Execution timeout in seconds (default: 5, max: 30)"},
				},
				"required": []string{"data"},
			},
			Tier: TierComplete,
		},
		{
			Name:        "search_docs",
			Description: "Search locally cached documentation by title or content (FTS + vectors). Try this before WebFetch or web search for library/framework docs. Sections below a relevance floor are dropped: no_match: true (with a hint, below_floor = sections discarded) means nothing cached is relevant — use fetch_doc instead of trusting weak hits. score is rank fusion (max ~0.033), not a relevance percentage; see term_coverage / vector_similarity per result.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query": map[string]string{"type": "string", "description": "Search query for documentation"},
					"limit": map[string]string{"type": "integer", "description": "Max results to return (default 10)"},
				},
				"required": []string{"query"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "fetch_doc",
			Description: "Fetch a documentation URL, register it in the local doc cache, and return stored entries. Prefer this over WebFetch for external library/framework docs so future search_docs queries hit the cache. Use type 'webpage' or render_js=true for JS-rendered SPAs when Playwright is installed; otherwise falls back to plain HTTP (type html).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"name":          map[string]string{"type": "string", "description": "Name of the documentation (e.g. 'React', 'Express')"},
					"type":          map[string]string{"type": "string", "description": "Documentation type: 'markdown', 'html', 'webpage' (JS-rendered), 'json'"},
					"url":           map[string]string{"type": "string", "description": "URL to fetch documentation from"},
					"version":       map[string]string{"type": "string", "description": "Version of the documentation (optional)"},
					"force_refresh": map[string]string{"type": "boolean", "description": "Re-fetch from URL even if cached content is fresh (default false)"},
					"render_js":     map[string]string{"type": "boolean", "description": "Render page with Playwright Firefox before chunking (stores as type webpage). Default false."},
				},
				"required": []string{"name", "type", "url"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "add_doc_source",
			Description: "Track a documentation URL for background caching (async fetch). Use fetch_doc when you need content in the same response; use this to register URLs without waiting. Use type 'webpage' for JS-rendered SPAs.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"name":    map[string]string{"type": "string", "description": "Name of the documentation (e.g. 'React', 'Express')"},
					"type":    map[string]string{"type": "string", "description": "Documentation type: 'markdown', 'html', 'webpage' (JS-rendered), 'json'"},
					"url":     map[string]string{"type": "string", "description": "URL to fetch documentation from"},
					"version": map[string]string{"type": "string", "description": "Version of the documentation (optional)"},
				},
				"required": []string{"name", "type", "url"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "remove_doc_source",
			Description: "Remove a documentation source and all its cached content.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"id": map[string]string{"type": "integer", "description": "ID of the doc source to remove"},
				},
				"required": []string{"id"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "list_doc_sources",
			Description: "List tracked documentation sources with their last update time. Paginated (default 10 per page) — pass page/per_page for more.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"page":     map[string]string{"type": "integer", "description": "Page number, 1-based (default 1)"},
					"per_page": map[string]string{"type": "integer", "description": "Results per page (default 10)"},
				},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
		{
			Name:        "update_doc_source",
			Description: "Manually re-fetch a tracked documentation source from its URL.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"id": map[string]string{"type": "integer", "description": "ID of the doc source to update"},
				},
				"required": []string{"id"},
			},
			Tier: TierExtended,
		},
		{
			Name:        "retrieve",
			Description: "RAG-style retrieval: hybrid search across code + docs, reranks results, assembles context within token budget. May include code_script_hints for code hits (output=json; _meta.hints otherwise). Returns context ready for LLM consumption, assembled as markdown, xml or json (format).",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query":              map[string]string{"type": "string", "description": "Natural language query to retrieve context for"},
					"project_path":       map[string]string{"type": "string", "description": "Absolute path to the project root"},
					"limit":              map[string]string{"type": "integer", "description": "Max results to return (default 10)"},
					"token_budget":       map[string]string{"type": "integer", "description": "Max tokens for assembled context (default 4000)"},
					"include_docs":       map[string]string{"type": "boolean", "description": "Include documentation sources (default true)"},
					"include_source":     map[string]string{"type": "boolean", "description": "Include full source code in code chunks (default false — skeleton/signatures only)"},
					"mode":               map[string]string{"type": "string", "description": "Code chunk mode when include_source is false: 'skeleton' (default), 'auto' (full for the top 3), 'full'. 'edit' is not supported here."},
					"session_id":         map[string]string{"type": "string", "description": "Session ID for dedup — skip symbols already returned"},
					"include_memory":     map[string]string{"type": "boolean", "description": "Prepend compact recall_memory facts, preferences, discoveries, config changes, and procedures (~20% of token_budget); retrieves relevant global and project memory even without session_id"},
					"include_chunks":     map[string]string{"type": "boolean", "description": "Keep each chunk's content in the chunks list (default false; the assembled context already carries it)"},
					"format":             map[string]string{"type": "string", "description": "Format the context is assembled in: 'markdown', 'xml', 'json' (default 'markdown'); output picks the response format"},
					"path_prefix":        map[string]string{"type": "string", "description": "Optional: only code symbols under this path (project-relative or absolute prefix)."},
					"language":           map[string]string{"type": "string", "description": "Optional: filter by language (go, typescript, ...)."},
					"kinds":              map[string]string{"type": "string", "description": "Optional: comma-separated symbol kinds to include."},
					"kind":               map[string]string{"type": "string", "description": "Optional: single symbol kind filter."},
					"min_relative_score": map[string]string{"type": "number", "description": "Optional: withhold hits scoring below this fraction of the top hit's score (default from settings)."},
					"collapse":           map[string]string{"type": "boolean", "description": "Fold test, mock, vendored, generated and duplicate hits into a collapsed list (default true; skipped when the query is about tests)."},
					"output":             codeOutputSchema,
					"debug":              codeDebugSchema,
					"offload":            codeOffloadSchema,
				},
				"required": []string{"query", "project_path"},
			},
			Tier:     TierCore,
			ReadOnly: true,
		},
	}
}

// FilterTools returns only tools accessible at the given tier/config and current feature flags.
func FilterTools(cfg ServerConfig) []Tool {
	return filterTools(GetTools(), cfg)
}

func filterTools(all []Tool, cfg ServerConfig) []Tool {
	filtered := make([]Tool, 0, len(all))
	for _, t := range all {
		ok, _ := toolAccess(t, cfg)
		if !ok {
			continue
		}
		out := t
		if conf, ok := cfg.ToolConfigs[t.Name]; ok && conf.Description != "" {
			out.Description = conf.Description
		}
		filtered = append(filtered, out)
	}
	return filtered
}

// IsToolAllowed checks if a specific tool name is permitted under the given config.
func IsToolAllowed(toolName string, cfg ServerConfig) bool {
	ok, _ := toolAccessByName(toolName, cfg)
	return ok
}

// GetPrompts returns LLM-optimized system prompts for efficient tool usage
func GetPrompts() []Prompt {
	return []Prompt{
		{
			Name:        "efficient-context-usage",
			Description: "Guidelines for token-efficient code context retrieval",
			Prompt: `# Efficient Code Context Usage Guide

## Token Optimization Strategies

### 1. Use 'auto' Mode (Recommended Default)
- Mode 'auto' returns full source for top 3 results, skeleton for rest
- This provides ~80% token savings while maintaining detail for key matches
- Only use 'full' when you need complete implementation details

### 2. Use 'skeleton' Mode for Exploration
- Use mode='skeleton' when exploring unfamiliar codebases
- Returns function signatures only (~90% token reduction)
- Perfect for understanding structure before diving into details

### 3. Use 'summary' Mode for Broad Context
- Use mode='summary' after exploring to get high-level overviews
- Requires calling cache_summary first to create summaries
- Provides ~94% token reduction

### 4. Leverage Session Deduplication
- Pass the same session_id on get_context_capsule, search_semantic, retrieve, and get_file_context
- Skipped symbols add to dedup_tokens_saved in the response and dashboard

### Token savings tracking
- tokens_saved = max(0, full_source_baseline - tokens_returned) + dedup_skips
- Tracked: get_context_capsule, get_file_context, search_semantic, retrieve, execute_code (see tokens_saved, tokens_used, symbol_baseline_tokens with output=json)
- Not tracked: fetch_doc, search_docs, index_*, get_project_map — dashboard Tokens saved can be 0 on doc-only days
- mode=full saves ~nothing; use auto or skeleton for real savings

### 5. Use Token Budget Wisely
- Set token_budget to control response size
- Default is 4000 tokens - adjust based on need
- Tool stops adding results when budget is exhausted

### 6. Use Semantic Search for Intent
- search_semantic finds symbols by meaning, not just text
- Natural language queries: "function that handles auth"
- Great for exploratory searches

### 7. Cache Your Own Summaries
- Call cache_summary after understanding a file
- Future queries using mode='summary' will use your cached summaries
- This creates personalized, token-efficient context

### 8. Use get_project_map First
- For new projects, start with get_project_map (depth=1 or 2)
- Understand structure before diving into files
- Only ~200 tokens for full project overview

### 9. Use get_impact_graph for Change Analysis
- Before modifying code, call get_impact_graph
- Shows all files that depend on a symbol
- Helps understand blast radius of changes

### Recommended Workflow
1. get_project_map to understand structure
2. get_context_capsule with mode='auto' for initial search
3. Use skeleton mode for broad exploration
4. Cache summaries of key files
5. Use impact graph before making changes

### Virtual context compaction
- store_context(content, session_id) before host compaction — keep ctx_* refs in chat (extended tier)
- fetch_context(refs) or search_context(query) after compaction (core tier)
- list_context(session_id) to discover stored refs without full content
- flush_context(session_id) when done or over quota (extended tier)
- Dashboard Virtual context card: inventory, utilization, limits (separate from code tokens_saved)
- Same session_id as get_context_capsule / retrieve for session scoping

### Subagent handoff
- If your prompt contains [handoff hof_…], call open_handoff before any search and use the child session_id it returns
- To delegate, handoff(action=create) and paste the returned stub into the subagent prompt instead of re-explaining what you explored
- The child ends with handoff(action=complete) and outputs the short return stub; fetch_context the full result only if needed
- See the subagent-handoff prompt for fork vs fresh, fan-out, and the scratchpad`,
		},
		{
			Name:        "virtual-context-compaction",
			Description: "When and how to offload conversation context with ctx_* refs",
			Prompt: `# Virtual Context Compaction Guide

## Problem

Host editors compact chat when the context window fills. Long analysis, plans, and diffs vanish from the model window even though the task still needs them.

## Solution

**store_context** saves text locally (SQLite on your machine) and returns a stable **ctx_* ref**. Keep a short stub in chat instead of the full body. After compaction, **fetch_context** restores it.

This is **not** cache_summary (symbol summaries) or retrieve (code RAG). It is for **conversation offload**.

## Tool reference

| Tool | Tier | Use when |
|------|------|----------|
| store_context | extended | Bulky text before compaction |
| fetch_context | core | You have ctx_* refs |
| list_context | core | Need refs/labels, not content |
| search_context | core | Refs lost; search by topic |
| flush_context | extended | Done or quota exceeded |
| handoff | core | Delegating: create a snapshot for a subagent; collect or list results (list recovers lost hof_ refs) |
| open_handoff | core | Your prompt has [handoff hof_…]: open it before any search |
| scratchpad | core | Share findings and advisory claims with sibling subagents |

Handoff snapshots and results live in the handoff tree, not in your session quota: flush_context on the parent does not delete them.

## Workflow

1. Use one **session_id** per conversation (same as code search tools).
2. **store_context**(content, session_id, label?) → ref + virtual_tokens_stored
3. In chat: **[ctx_…] label** instead of full text
4. After compaction: **fetch_context**(refs=[...], session_id=...)
5. When finished: **flush_context**(session_id=...)

## When NOT to use

- Indexed code → use get_context_capsule / retrieve
- Library docs → use search_docs / fetch_doc
- Short messages that fit in context → no store needed

## Limits (defaults)

- Session: 50 notes / 32k tokens
- Global: 500 notes / 200k tokens
- Policy: reject or lru_session (global always rejects)

## Metrics

Separate from code **Tokens saved**. Dashboard **Virtual context** card tracks inventory vs access.`,
		},
		{
			Name:        "subagent-handoff",
			Description: "Delegating to subagents with handoff, open_handoff, and scratchpad",
			Prompt:      subagentHandoffPrompt,
		},
		{
			Name:        "context-mode-decisions",
			Description: "When to use each context retrieval mode",
			Prompt: `# Context Mode Selection Guide

## Mode Quick Reference

| Mode | Tokens | Use When |
|------|--------|----------|
| 'full' | 100% | Need complete implementation details |
| 'auto' | ~20% | Default - need balance of detail and efficiency |
| 'skeleton' | ~10% | Exploring structure, understanding signatures |
| 'summary' | ~6% | Already cached, need high-level overview |

## Decision Tree

### Initial Exploration of Unfamiliar Code
→ Use mode='skeleton' or mode='auto'
→ Get broad understanding without token bloat

### Deep Dive into Specific Function
→ Use mode='full' for the specific function
→ Keep token budget small (1000-2000)

### Understanding File Structure
→ Use get_file_context with mode='skeleton'
→ See all functions/classes at once

### Repeating Context in Same Session
→ session_id enables automatic deduplication
→ Same files won't be re-sent

### Broad Search Across Many Files
→ mode='auto' with high limit (20-30)
→ Get top results in full, rest as skeleton

### After Writing Code (Self-Documentation)
→ Call cache_summary to document what you learned
→ Future sessions can benefit from your summaries`,
		},
	}
}

// subagentHandoffPrompt covers workflows W1, W3, W4, and W6 of the handoff PRD.
const subagentHandoffPrompt = `# Subagent Handoff Guide

## Problem

A subagent starts with an empty window. It re-runs the parent's searches, re-reads the same code, and returns a long report that bloats the parent's window.

## Solution

The parent snapshots what it explored into a handoff (hof_ ref). The child opens it with only the ref, expands what it needs, and finishes with a short return stub. Everything stays local.

## Tool reference

| Tool | Actions | Who |
|------|---------|-----|
| handoff | create, complete, collect, list, status, flush | create/collect/list: parent; complete: child |
| open_handoff | open, expand, resume | child |
| scratchpad | post, read, retract, claim, release | any session in the tree |

All three are core tier. Each is behind a feature flag (feature_handoff, feature_handoff_scratchpad, feature_handoff_claims); a disabled action returns error feature_disabled.

## Manual flow (any MCP host)

Parent:
1. Explore with one session_id as usual.
2. handoff(action=create, session_id, project_path, brief, label?, pointers?, ctx_refs?, mem_refs?, mode?) → handoff, stub, breakdown
   - pointers: [{key, note}] where key is a symbol key or project-relative file path
   - prune: exclude_trail=[ids] or ["all"], exclude_trail_query="substring", include_manifest=false
3. Paste the stub into the subagent prompt: [handoff hof_…] <label> — call open_handoff first
4. The child's final message is a return stub: [result ctx_… for hof_…] <status> — <summary>
5. Fetch the full result with fetch_context(refs=["ctx_…"]) only if the summary is not enough.

Child:
1. open_handoff(handoff="hof_…", project_path) before any search → session_id (yours), brief, pointers, notes, memory, trail and scratchpad digests
2. Pass that session_id on every later call to every tool.
3. open_handoff(action=expand, handoff, session_id, section=pointer|note|memory|trail|manifest, items=[ids] or ["all"], mode=skeleton|auto|full) for what you need. A stale pointer returns current code with stale: true.
4. Search normally. parent_trail_match means the parent already ran that search; parent_explored marks symbols the parent saw.
5. handoff(action=complete, session_id, content=<full result>, status=done|partial|failed, summary?) → stub; output the stub as your final message.
   FACT: and RULE: lines in content become memory the parent can recall_memory.

Do not put credentials or secrets in a brief, a note, or a scratchpad post: anyone holding the ref can read the tree.

## Fork vs fresh

- mode=fresh (default): the subagent starts with an empty window. Its dedup starts empty and parent_explored only annotates results.
- mode=fork: only when the host spawned a fork that inherited the parent's window (and prompt cache). The child's dedup is seeded with the parent's explored symbols, so searches skip what is already in its window.
Using fork for a fresh subagent hides symbols it has never seen.

## Fan-out (N parallel children)

1. The parent creates one handoff and gives the same stub to up to 16 agents; each open mints its own child session_id.
2. scratchpad(action=post, session_id, type=finding|dead_end, text, refs?) shares what you learned; scratchpad(action=read, session_id, since=<next_cursor>) returns others' new entries, dead ends, and claims.
3. Searches by one child are shared as trail entries; an identical search by a sibling returns sibling_trail_match.
4. scratchpad(action=claim, session_id, key="path/to/file.go", reason?) before editing a shared file: granted, or queued with holder and position. A later grant arrives as [claims_granted] on your next call. release when done; complete releases all your claims.
5. Claims are advisory: nothing blocks an edit. They only coordinate agents that check them.
6. The parent calls handoff(action=collect, session_id, handoff?) once for every child's status, summary, and result ref (recursive=true for nested handoffs, wait_seconds<=60 to long-poll).

## Recovery

- Parent compacted and lost the hof_ ref: handoff(action=list, session_id) lists every handoff it created with status counts; then collect.
- Child restarted with its history: open_handoff(action=resume, handoff, session_id=<child id>).
- A child idle for 30 minutes is marked abandoned; its stored notes stay readable through collect and fetch_context.
- handoff(action=flush, handoff) deletes that handoff's whole tree; the root session can pass only session_id to flush every tree it rooted. Otherwise a tree expires 7 days after its last access.

## Errors

Errors carry a stable error code, a message, details, and suggestions: handoff_not_found, handoff_expired, handoff_depth_exceeded (max depth 3), handoff_children_exceeded (16 per handoff), handoff_tree_limit_exceeded (64k tokens / 300 entries per tree), claim_deadlock_risk, feature_disabled.`
