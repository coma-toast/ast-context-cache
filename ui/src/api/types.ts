export interface Health {
  EmbedderState: string
  EmbedderError: string
  EmbedderLast: string
  EmbedBackend: string
  QueueWorkers: number
  QueueWorkersEffective: number
  QueueWorkersLive: number
  QueueThroughput: number
  QueueQueued: number
  QueuePending: number
  QueuePendingPeak: number
  QueueInFlight: number
  QueueHighCap: number
  QueueLowCap: number
  CacheHitRatio: number
  HeapMB: number
  CPUPercent: number
  Uptime: number
  Version: string
  AbnormalPreviousRun?: boolean
  /** Effective instance name (flag > env > setting > empty). */
  InstanceName?: string
}

export interface Stats {
  TotalQueries: number
  TodayQueries: number
  TokensSaved: number
  TodayTokens: number
  DedupTokensSaved: number
  SavingsVsFiles: number
  AvgDurationMs: number
  TodayAvgDurationMs: number
  TotalChars?: number
  AvgDurationMs?: number
  VirtualFlushed30d?: number
  Sessions: number
  TodaySessions: number
  VirtualInventoryTokens: number
  VirtualNotesCount: number
  VirtualUtilPct30d: number
  VirtualOrphanCount: number
  VirtualStored30d: number
  VirtualAccessed30d: number
  VirtualTodayStored: number
  VirtualTodayAccessed: number
  VirtualMaxNotesGlobal: number
  VirtualMaxTokensGlobal: number
  KvRepairArchivesActive: number
  KvRepairRepairsTotal30d: number
  KvRepairUtilPct30d: number
  /** Approximate full-source baseline (tokens-first heuristic). */
  ApproxBaselineTokens?: number
  ApproxTokensReturned?: number
  ApproxRoundsAvoided?: number
  HeuristicApproximate?: boolean
  HeuristicLabel?: string
  /** Ledgers (TL-2/TL-3): TokensSaved = CompressionSaved + DedupSaved. Absent on older servers. */
  CompressionSaved?: number
  DedupSaved?: number
  /** Symbol ± 20 lines baseline minus tokens returned. */
  ConservativeSaved?: number
  VirtualStoredTokens?: number
  VirtualFetchedTokens?: number
  VirtualRecalledTokens?: number
  /** Query rows whose token counts were bytes/4 estimates. */
  EstimatedRows?: number
  /** Definitions keyed by compression, dedup, conservative, virtual, estimated. */
  BaselineDefinitions?: Record<string, string> | null
}

/** Ledger split for a window (weekly digest). */
export interface LedgerTotals {
  CompressionSaved?: number
  DedupSaved?: number
  ConservativeSaved?: number
  VirtualStoredTokens?: number
  VirtualFetchedTokens?: number
  VirtualRecalledTokens?: number
}

/** One day of host (Claude Code transcript) token usage. */
export interface HostUsageDay {
  Day: string
  Input: number
  Output: number
  CacheRead: number
  CacheWrite: number
}

/** /api/dashboard/host-usage: Days is empty while transcript_usage_ingest is off. */
export interface HostUsageResponse {
  Enabled: boolean
  WindowDays: number
  Days: HostUsageDay[]
}

export interface WeeklyDigestTool {
  ToolName: string
  Calls: number
  TokensSaved: number
  AvgDurationMs: number
}

export interface WeeklyDigestEmbedReliability {
  /** Files currently waiting for an embed retry. */
  PendingFailures: number
  /** Cumulative failed embed attempts this process, including ones since fixed. */
  FailedSinceStart?: number
  LastAutoRecoverUnix: number
  AbnormalPreviousRun: boolean
  Available: boolean
  Note?: string
}

/** One feature's session coverage (internal/coverage.FeatureUsage). */
export interface FeatureUsage {
  Feature: string
  Label: string
  Sessions: number
  /** Share of active sessions that used the feature, 0–100, one decimal. */
  Pct: number
  Calls: number
}

export interface ProjectUsage {
  ProjectPath: string
  Sessions: number
  Calls: number
  SearchSessions: number
}

/** GET /api/dashboard/feature-coverage (internal/coverage.Report). */
export interface FeatureCoverage {
  WindowDays: number
  Since: string
  Until: string
  ProjectPath?: string
  ActiveSessions: number
  /** Hourly buckets for calls made without a session_id. */
  AnonymousSessions: number
  Calls: number
  ErrorCalls: number
  SearchlessSessions: number
  SearchlessPct: number
  Features: FeatureUsage[]
  /** Calls to tools no feature maps. */
  OtherTools?: Record<string, number>
  TopProjects: ProjectUsage[]
}

export interface FeatureTrend {
  Feature: string
  Label: string
  Sessions: number
  Pct: number
  PrevPct: number
  DeltaPct: number
}

/** Weekly digest coverage section: this window against the one before it. */
export interface CoverageDigest {
  WindowDays: number
  ActiveSessions: number
  PrevActiveSessions: number
  SearchlessSessions: number
  PrevSearchlessSessions: number
  SearchlessPct: number
  PrevSearchlessPct: number
  Features: FeatureTrend[]
}

export interface WeeklyDigest extends LedgerTotals {
  WindowDays: number
  TokensSaved: number
  Queries: number
  VirtualStored: number
  VirtualAccessed: number
  TopTools: WeeklyDigestTool[]
  EmbedReliability: WeeklyDigestEmbedReliability
  /** Per-feature session coverage week over week; null when the query failed. */
  Coverage?: CoverageDigest | null
  Heuristic: {
    ApproxBaselineTokens: number
    ApproxTokensReturned: number
    ApproxTokensSaved: number
    ApproxRoundsAvoided: number
    HeuristicApproximate: boolean
    HeuristicLabel: string
    WindowDays: number
  }
}

export interface ContextSessionStory {
  SessionID: string
  ProjectPath?: string
  NotesCount: number
  VirtualTokensStored: number
  VirtualTokensAccessed: number
  ActiveNotes: number
  ActiveTokens: number
  FetchedAfterStore: boolean
  LastStoreAt?: string
  LastAccessAt?: string
}

export interface ContextSessionsResponse {
  WindowDays: number
  Sessions: ContextSessionStory[]
}

export interface WatcherInfo {
  ProjectPath: string
  Name: string
  Label: string
  Workspace: string
  Active: boolean
  LinkedCount: number
  /** Pinned projects sort first in the File watchers lists. */
  Pinned?: boolean
  /** Newest file event the watcher saw (RFC 3339); empty when it has seen none. */
  LastActivity?: string
}

/** Result of starting watchers on every repo checkout in a WTG space. */
export interface StartWatcherSpaceResult {
  status?: string
  space?: string
  started?: string[]
  already_running?: string[]
  skipped?: string[]
  errors?: string[]
}

/** Result of reconciling indexed space projects against what's still on disk. */
export interface ReconcileSpacesResult {
  status?: string
  purged: string[]
}

export interface EmbedActivityItem {
  File: string
  ProjectPath: string
  /** "primary" | "aux" for in-progress rows; omitted/empty for recent */
  Pool?: string
}

export interface IndexHealth {
  TotalSymbols: number
  TotalFiles: number
  TotalEdges: number
  TotalVectors: number
  VectorMemMB: number
  MemoryMB?: number
  DiskMB?: number
  WalMB?: number
  WalSize?: string
  CPUPercent: number
  HeapMB?: number
  FDAvailable?: boolean
  OpenFDs?: number
  FDSoftLimit?: number
  FDLevel?: 'ok' | 'warning' | 'critical' | 'unknown'
  WatchBackend?: string
  LoadAvgAvailable?: boolean
  LoadAvg1?: number
  LoadAvg5?: number
  LoadAvg15?: number
  DiskSize?: string
  DiskReadMBps?: number
  DiskWriteMBps?: number
  SSDModel?: string
  SSDSmartStatus?: string
  SSDSmartSource?: string
  SSDProtocol?: string
  SSDCapacity?: string
  SSDFreeSpace?: string
  SSDExternal?: boolean
  SSDSolidState?: boolean
  SSDTrim?: boolean
  SSDAvailable?: boolean
  SSDWearUsedPct?: number
  SSDSparePct?: number
  SSDDataWrittenTB?: number
  SSDTemperatureC?: number
  EmbedQueued: number
  EmbedPending: number
  EmbedPendingPeak?: number
  EmbedFailed?: number
  EmbedHighQueued?: number
  EmbedLowQueued?: number
  EmbedHighCap?: number
  EmbedLowCap?: number
  /** Retry (pending) channel depth and its effective soft limit. */
  EmbedPendingQueued?: number
  EmbedPendingQueueCap?: number
  EmbedActive?: number
  EmbedActivePrimary?: number
  EmbedAuxActive?: number
  EmbedWorkers: number
  EmbedWorkersEffective?: number
  EmbedWorkersLive?: number
  EmbedWorkerMax: number
  EmbedAuxWorkers?: number
  EmbedAuxWorkersEffective?: number
  EmbedAuxWorkersLive?: number
  EmbedAuxWorkerMax?: number
  EmbedAuxBackend?: string
  EmbedAuxModel?: string
  EmbedAuxEnabled?: boolean
  /** Catch-up embeds on this machine (onnx). */
  EmbedAuxLocal?: boolean
  /** Hardware the aux embedder uses (Neural Engine, GPU, CPU, ...) or "remote (<backend>)". */
  EmbedAuxDevice?: string
  /** A local aux ONNX session is open right now. */
  EmbedAuxLoaded?: boolean
  /** A local aux ONNX session is being opened (first CoreML compile takes minutes). */
  EmbedAuxLoading?: boolean
  /** Device of the open session (after any CPU fallback). */
  EmbedAuxLoadedDevice?: string
  /** Aux workers reuse the primary embedder (same backend). */
  EmbedAuxSharesPrimary?: boolean
  EmbedComplete: number
  EmbedThroughput: number
  PinnedCount: number
  FilteredProject: string
  EmbedBackend?: string
  EmbedModel?: string
  EmbedRuntime?: string
  EmbedEndpoint?: string
  EmbedDim?: number
  EmbedderState?: string
  EmbedderError?: string
  EmbedLoaded?: boolean
  EmbedRecent?: EmbedActivityItem[]
  EmbedInProgress?: EmbedActivityItem[]
  EmbedConfiguredBackend?: string
  EmbedConfiguredModel?: string
  EmbedInSync?: boolean
  WALMaintenanceActive: boolean
  WALMaintenancePhase?: string
  WALMaintenanceMode?: string
  WALMaintenanceReason?: string
  /** RFC3339 from Go time.Time; zero time may be "0001-01-01T00:00:00Z". */
  WALMaintenanceStarted?: string
  WALWalStartBytes?: number
  WALWalCurrentBytes?: number
  WALBusyStreak?: number
  WALInFlight?: number
  WALLastBusy?: number
  WALPressure?: string | number
  DriveDisconnected?: boolean
  DriveDisconnectedPath?: string
  Disks?: DiskInfo[]
  /** host_disk_health_url is set. */
  HostDiskURLSet?: boolean
  /** Why the latest host disk poll failed; Disks then hold the last good sample. */
  HostDiskError?: string
  /** Unix seconds of the last good host disk sample, or 0. */
  HostDiskSampledUnix?: number
  /** This instance runs in a container or VM and cannot read SMART itself. */
  HostDiskGuest?: boolean
  /** Unix seconds of last stuck-worker auto-recover, or 0. */
  LastAutoRecoverUnix?: number
  Watchers: WatcherInfo[]
}

export interface Project {
  Path: string
  path?: string
  Label?: string
  label?: string
  Name: string
  name?: string
  QueryCount: number
  query_count?: number
  SymbolCount: number
  symbol_count?: number
  FileCount: number
  file_count?: number
  Pinned: boolean
  PinnedNote?: string
  LinkedChildren: string[]
  LinkedParent: string
}

/** One embed queue soft limit, mirroring embedqueue.QueueCapState. */
export interface QueueCapState {
  key: string
  env: string
  label: string
  default: number
  hard_max: number
  /** Effective limit (env > setting > default). */
  value: number
  /** Jobs in the channel when settings were loaded. */
  used: number
  env_locked: boolean
}

/** ONNX Runtime load state and the managed install (embedder.ORTStatus). */
export interface ONNXRuntimeStatus {
  /** True when the runtime loaded, or (before first load) its library exists. */
  available: boolean
  reason?: string
  loaded: boolean
  version?: string
  path: string
  /** env | sidecar | managed | default */
  source: string
  managed: boolean
  /** Newest managed install on disk. */
  installed?: string
  /** Version `ast-mcp install` and the Install button put in place. */
  pinned: string
  update_available: boolean
  /** A managed install on disk is not the library this process loaded. */
  restart_required: boolean
  install_supported: boolean
}

export interface ONNXRuntimeInstallResult {
  status?: string
  version?: string
  path?: string
  restart_required?: boolean
  onnxruntime?: ONNXRuntimeStatus
  error?: string
}

export interface OnnxProviderOption {
  value: string
  label: string
  device: string
}

export interface SettingsData {
  IdleUnloadMinutes: number
  /** host_disk_health_url: the hypervisor host's smartctl_exporter /metrics URL, or empty. */
  HostDiskHealthURL?: string
  /** EMBED_WORKERS: the primary pool's worker target. */
  EmbedWorkers?: number
  EmbedWorkerMax?: number
  EmbedAuxWorkerMax?: number
  EmbedAuxWorkers?: number
  EmbedAuxBackend?: string
  /** EMBED_AUX_ONNX_PROVIDER; empty means same as EMBED_ONNX_PROVIDER. */
  EmbedAuxOnnxProvider?: string
  /** ONNX execution providers this host offers (Neural Engine only on Apple Silicon). */
  OnnxProviderOptions?: OnnxProviderOption[]
  NeuralEngineAvailable?: boolean
  /** False when the aux backend is onnx and ONNX Runtime can't load: aux controls are hidden. */
  AuxAvailable?: boolean
  AuxUnavailableReason?: string
  ONNXRuntime?: ONNXRuntimeStatus
  EmbedProbeIntervalSec?: number
  DataDir?: string
  DataDirSize?: string
  WatcherIgnoreGlobs: string
  ProjectExcludePaths: string
  /** Project path → per-project exclude patterns (gitignore syntax, relative to the project root). */
  ProjectIndexExcludes?: Record<string, string[]> | null
  IndexLogFiles: boolean
  /** transcript_usage_ingest: hourly Claude Code transcript usage ingest (off by default). */
  TranscriptUsageIngest?: boolean
  LogRetentionEnabled: boolean
  LogRetentionRoots: string
  LogRetentionMaxAgeDays: number
  LogRetentionMaxTotalMB: number
  LogRetentionDryRun: boolean
  QueryRetentionEnabled: boolean
  QueryRetentionMaxAgeDays: number
  ContextMaxNotesSession: number
  ContextMaxTokensSession: number
  ContextMaxNotesGlobal: number
  ContextMaxTokensGlobal: number
  ContextLimitPolicy: string
  EmbedBackend: string
  /** MODEL_DIR: the local model folder; a change needs a restart. */
  EmbedModelDir: string
  /** EMBED_ONNX_PROVIDER as stored: where the local model runs; empty means auto. */
  EmbedOnnxProvider?: string
  /** EMBED_REMOTE_TIMEOUT as stored: a Go duration such as "90s"; empty means 300s. */
  EmbedRemoteTimeout?: string
  /** Embedding keys whose environment variable is set: the env value wins over the saved one. */
  EmbedEnvOverrides?: string[] | null
  EmbedHTTPURL: string
  /** Always empty from the dashboard API; see EmbedHTTPBearerSet. */
  EmbedHTTPBearer: string
  EmbedHTTPBearerSet?: boolean
  EmbedOllamaHost: string
  EmbedOllamaModel: string
  EmbedOpenAIBaseURL: string
  /** Always empty from the dashboard API; see EmbedOpenAIAPIKeySet. */
  EmbedOpenAIAPIKey: string
  EmbedOpenAIAPIKeySet?: boolean
  EmbedOpenAIModel: string
  EmbedOpenAIDimensions: string
  EmbedDockerURL: string
  EmbedDockerModel: string
  EmbedDockerDimensions?: string
  EmbedActiveBackend: string
  EmbedActiveModel: string
  EmbedInSync: boolean
  EmbedderState: string
  EmbedderError: string
  Projects: Project[]
  ProjectsLoading: boolean
  /** Effective handoff limits (env > setting > default). */
  HandoffLimits?: HandoffLimits
  /** Handoff limit settings keys locked by their AST_HANDOFF_* env var. */
  HandoffEnvLocked?: string[] | null
  /** Embed queue soft limits (pending, high, low) with current depth and env lock. */
  EmbedQueueCaps?: QueueCapState[] | null
  /** Raw instance_name DB setting (what the settings field edits). */
  InstanceName?: string
  /** Effective instance name (flag > env > setting > empty; with the override a non-empty setting first). */
  InstanceNameEffective?: string
  /** Cookie/localStorage scope for the effective name. */
  InstanceScope?: string
  /** flag|env|settings|override|default — where the effective name came from. */
  InstanceNameSource?: string
  /** True when the -name flag or AST_INSTANCE_NAME sets the name and the override is off. */
  InstanceNameLocked?: boolean
  /** instance_name_override: the dashboard name wins over the flag and env var. */
  InstanceNameOverride?: boolean
  /** The -name flag or AST_INSTANCE_NAME value, if any. */
  InstanceNameExternal?: string
  /** flag|env for InstanceNameExternal. */
  InstanceNameExternalSource?: string
  /** Stored instance_favicon_mode: default|color|upload (empty means default). */
  InstanceFaviconMode?: string
  /** Stored instance_favicon_color (#rrggbb). */
  InstanceFaviconColor?: string
  /** Stored instance_favicon_badge (0–2 letters or digits). */
  InstanceFaviconBadge?: string
  /** Content type of the stored upload, empty when there is none. */
  InstanceFaviconUploadType?: string
  /** Size of the stored upload in bytes. */
  InstanceFaviconUploadBytes?: number
  /** Mode in effect after the env vars and fallbacks. */
  InstanceFaviconEffectiveMode?: string
  /** env|override|settings|default — where the favicon in effect came from. */
  InstanceFaviconSource?: string
  /** Favicon path with its ?v= content hash; changes whenever the favicon does. */
  InstanceFaviconURL?: string
  /** instance_favicon_override: the dashboard favicon wins over the env vars. */
  InstanceFaviconOverride?: boolean
  /** True when AST_INSTANCE_FAVICON_COLOR/BADGE set the favicon and the override is off. */
  InstanceFaviconLocked?: boolean
  /** Valid AST_INSTANCE_FAVICON_COLOR value, if any. */
  InstanceFaviconExternalColor?: string
  /** Valid AST_INSTANCE_FAVICON_BADGE value, if any. */
  InstanceFaviconExternalBadge?: string
  /** dragonfly_engine_url: oMLX base URL for Dragonfly Engine integration. */
  DragonflyEngineURL?: string
  /** Always empty from the dashboard API; true when dragonfly_engine_api_key is saved. */
  DragonflyEngineAPIKeySet?: boolean
}

export interface MemoryData {
  TotalSymbols: number
  TotalVectors: number
  VectorMemMB: number
  VirtualInventoryTokens: number
  VirtualNotesCount: number
  VirtualUtilPct30d: number
  VirtualOrphanCount: number
  VirtualStored30d: number
  VirtualAccessed30d: number
  ActiveFacts?: number
  ActiveProcedures?: number
  ActivePreferences?: number
  ActiveEvents?: number
  ActiveConfigChanges?: number
  ActiveDiscoveries?: number
  QuarantinedCount?: number
  StructuredMemoryTokens?: number
  MemoryOrphanCount?: number
  DocSources: DocSource[]
  DocSourcesTotal: number
  DocSourcesPage: number
  DocSourcesPerPage: number
}

export type KBKind = 'fact' | 'procedure' | 'preference' | 'event' | 'config_change' | 'discovery'

export type KBScope = 'session' | 'project' | 'global'

export type KBSeverity = 'info' | 'warning' | 'error' | 'critical'

export type KBStatusFilter = 'active' | 'archived' | 'quarantined' | 'all'

export type MemorySubTab = 'explorer' | 'timeline' | 'preferences' | 'virtual-context' | 'doc-sources'

export interface KBEntry {
  ref: string
  kind: KBKind
  scope: KBScope
  session_id?: string
  project_path?: string
  subject?: string
  predicate?: string
  object?: string
  rule?: string
  valid_from?: string
  valid_until?: string
  superseded_by?: string
  source_ref?: string
  token_est?: number
  access_count?: number
  last_accessed_at?: string
  created_at?: string
  invalidated_reason?: string
  world_valid_at?: string
  world_invalid_at?: string
  expires_at?: string
  quarantined?: number
  title?: string
  body?: string
  tags?: string[]
  actor?: string
  category?: string
  severity?: string
  target?: string
  before_value?: string
  after_value?: string
  reason?: string
  occurred_at?: string
  verified?: boolean
  verified_at?: string
  redacted_fields?: string[]
}

export type KBHistoryEntry = KBEntry

export interface KBConflict {
  ref: string
  line: string
  similarity: number
}

export interface KBCounts {
  fact: number
  procedure: number
  preference: number
  event: number
  config_change: number
  discovery: number
  total: number
  quarantined: number
}

export interface KBListResponse {
  entries: KBEntry[]
  total: number
  page: number
  per_page: number
  total_pages: number
  counts: KBCounts
}

export interface KBDetailResponse {
  entry: KBEntry
  history: KBHistoryEntry[]
  conflicts: KBConflict[]
}

export interface KBCreateInput {
  kind: KBKind
  scope?: KBScope
  session_id?: string
  project_path?: string
  project_id?: string
  subject?: string
  predicate?: string
  object?: string
  rule?: string
  source_ref?: string
  invalidate_previous?: boolean
  world_valid_at?: string
  world_invalid_at?: string
  ttl?: number
  ttl_hours?: number
  ttl_minutes?: number
  expires_at?: string
  title?: string
  body?: string
  tags?: string[]
  actor?: string
  category?: string
  severity?: KBSeverity | string
  target?: string
  before_value?: string
  after_value?: string
  reason?: string
  occurred_at?: string
  verified?: boolean
}

export interface KBUpdateInput {
  ref: string
  title?: string
  body?: string
  subject?: string
  predicate?: string
  object?: string
  rule?: string
  tags?: string[]
  actor?: string
  category?: string
  severity?: KBSeverity | string
  target?: string
  before_value?: string
  after_value?: string
  reason?: string
  occurred_at?: string
  verified?: boolean
  new_version?: boolean
}

export interface KBMutationResponse {
  entry: KBEntry
  warnings: string[]
  redacted_fields: string[]
  invalidated_refs?: string[]
  conflicts?: KBConflict[]
}

export type KBAction = 'forget' | 'restore' | 'verify' | 'approve_quarantine' | 'reject_quarantine'

export interface KBActionRequest {
  ref: string
  action: KBAction
  verified?: boolean
}

export interface KBForgetResult {
  invalidated_refs: number
  virtual_tokens_freed: number
  invalidated?: string[]
  not_found?: string[]
  already_invalid?: string[]
  scope_mismatch?: string[]
}

export interface KBRestoreResult {
  restored_refs: string[]
  conflicts?: string[]
}

export interface KBActionResponse {
  status: string
  action: KBAction | string
  ref: string
  entry?: KBEntry | null
  result?: KBForgetResult | KBRestoreResult
}

export interface KBListParams {
  q?: string
  kinds?: KBKind[]
  scope?: KBScope | ''
  project_id?: string
  session_id?: string
  status?: KBStatusFilter
  tags?: string[]
  actor?: string
  since?: string
  until?: string
  verified_only?: boolean
  sort?: 'occurred_desc' | 'created_desc' | 'access_desc'
  page?: number
  per_page?: number
}

export interface ContextNoteListItem {
  ref: string
  session_id: string
  project_path?: string
  label?: string
  snippet: string
  tags?: string
  kind?: string
  metadata_json?: string
  virtual_tokens: number
  access_count: number
  revision: number
  created_at?: string
  last_accessed_at?: string
  handoff_tree_active: boolean
}

export interface ContextNoteListResponse {
  items: ContextNoteListItem[]
  total: number
  page: number
  per_page: number
  total_pages: number
}

export interface ContextNoteDetail {
  ref: string
  session_id: string
  project_path?: string
  label?: string
  content?: string
  tags?: string
  kind?: string
  metadata_json?: string
  virtual_tokens?: number
  access_count?: number
  created_at?: string
  last_accessed_at?: string
  revision: number
}

export interface ContextNoteRevision {
  revision: number
  content: string
  token_est: number
  op: string
  created_at: string
}

export interface ContextNoteDetailResponse {
  note: ContextNoteDetail
  revisions: ContextNoteRevision[]
  active_handoff_tree: boolean
}

export interface ContextNoteListParams {
  /** Cleanup views: notes never fetched back, or not read for 30 days. */
  filter?: 'orphans' | 'stale'
  sort?: 'newest' | 'oldest' | 'largest'
  q?: string
  session_id?: string
  project_id?: string
  kind?: string
  tags?: string[]
  page?: number
  per_page?: number
}

export interface DocContentEntry {
  id: number
  source_id: number
  title: string
  content: string
  path?: string
  content_hash?: string
  updated_at: string
}

export interface DocEntriesResponse {
  source_id: number
  entries: DocContentEntry[]
  total: number
  page: number
  per_page: number
  total_pages: number
}

export interface DocSource {
  ID: number
  Name: string
  Type: string
  URL: string
  Age: string
  Stale: boolean
  Refreshing: boolean
}

export interface RecentQuery {
  Timestamp: string
  TimestampTitle: string
  ToolName: string
  Query: string
  Mode: string
  Budget: number
  Saved: number
  DedupTokensSaved: number
  Project: string
  DurationMs: number
  CpuMs: number
  Error: string
  Event: string
  File: string
  FileTitle: string
}

export type AnalyticsRangeId = '1h' | '24h' | '7d' | '30d'
export type AnalyticsBucketUnit = '5min' | 'hour' | 'day'

/** Sums for one period or one bucket. Percentiles are null when there were no calls. */
export interface AnalyticsTotals {
  calls: number
  tokens_saved: number
  errors: number
  timeouts: number
  p50_ms: number | null
  p95_ms: number | null
}

export interface AnalyticsBucket extends AnalyticsTotals {
  /** Bucket start, RFC3339 in the server's local time. */
  start: string
}

export interface AnalyticsTool {
  tool_name: string
  calls: number
  prev_calls: number
  avg_ms: number
  p50_ms: number
  p95_ms: number
  max_ms: number
  total_ms: number
  prev_total_ms: number
  errors: number
  timeouts: number
  tokens_saved: number
  /** Slowest 5% of calls at or over slow_threshold_ms. */
  slow: boolean
  /** Calls per latency bin; one more entry than histogram_edges_ms. */
  histogram: number[]
  /** Calls per bucket, aligned with series. */
  trend: number[]
}

export interface AnalyticsData {
  range: AnalyticsRangeId
  bucket_unit: AnalyticsBucketUnit
  generated_at: string
  slow_threshold_ms: number
  histogram_edges_ms: number[]
  totals: AnalyticsTotals
  previous: AnalyticsTotals
  series: AnalyticsBucket[]
  tools: AnalyticsTool[]
}

export interface AnalyticsSlowCall {
  timestamp: string
  duration_ms: number
  project: string
  session_id: string
  error: string
  query: string
}

export interface BarItem {
  kind?: string
  language?: string
  target?: string
  count: number
}

export interface MCPTier {
  tier: string
  code_mode: boolean
  tool_overrides: Record<string, { enabled: boolean; tier: string }>
  tools_json_path: string
  tools_json_exists: boolean
}

export interface RecentLogLine {
  Timestamp?: string
  Level: string
  Message: string
  Raw?: string
  MsgTruncated?: boolean
}

export interface DataDirMoveStatus {
  active: boolean
  done: boolean
  phase: string
  target_dir: string
  /** The original data directory path before the move started. Set when done=true. */
  source_dir?: string | null
  started_at: string
  finished_at: string
  error: string
  /** db filenames whose source was missing and got started fresh instead of copied. */
  recreated?: string[] | null
  /** db filenames that already existed at the target and were kept because there was nothing to copy from here. */
  kept?: string[] | null
  /** db filenames that were an older copy at the target and were overwritten with current data. */
  refreshed?: string[] | null
  /** Target databases that were renamed to a backup before the current data was copied in. */
  replaced?: DataDirMoveBackup[] | null
  /** The move stopped before copying anything; `conflicts` says why. Send it again with a choice. */
  needs_decision?: boolean
  conflicts?: DataDirMoveConflict[] | null
}

export interface DataDirMoveBackup {
  file: string
  path: string
}

export interface DataDirMoveConflict {
  file: string
  reason: string
  details?: string[] | null
  target_path: string
  target_bytes: number
  target_modified: string
  /** True for index.db, which re-indexing can recreate. */
  rebuildable: boolean
}

/** What to do with a target database that cannot be shown to be an older copy. */
export type DataDirMoveOnConflict = 'ask' | 'replace' | 'cancel'

export interface UpdateCheckResult {
  current_version: string
  /** "release" for published builds, "source" for local `make build` builds. */
  build: string
  source_build: boolean
  latest_version: string
  release_url: string
  published_at: string
  asset_name: string
  update_available: boolean
  error?: string
}

export interface UpdateStatus {
  active: boolean
  done: boolean
  /** downloading → verifying → installing → installed, or error. */
  phase: string
  error: string
  started_at: string
  finished_at: string
  from_version: string
  to_version: string
}

export interface DiskInfo {
  Device?: string
  /** A disk of the host this instance runs on as a guest, read from its smartctl_exporter. */
  Host?: boolean
  Model?: string
  Serial?: string
  Protocol?: string
  SmartType?: string
  SmartStatus?: string
  SmartSource?: string
  Capacity?: string
  FreeSpace?: string
  IsExternal?: boolean
  SolidState?: boolean
  TrimSupport?: boolean
  DataDirDisk?: string
  WarningLevel?: string
  WarningMsg?: string
  WearUsedPct?: number
  SparePct?: number
  DataWrittenTB?: number
  TemperatureC?: number
  PowerOnHours?: number
  PowerCycles?: number
  UnsafeShutdowns?: number
  MediaErrors?: number
  CriticalWarning?: number
  ReallocatedSectors?: number
  PendingSectors?: number
  OfflineUncorrectable?: number
  UDMACRCErrors?: number
  SSDLifeLeft?: number
  SASGrownDefects?: number
  SASUncorrectedErrors?: number
  ZFSPool?: string
  ZFSHealth?: string
  ZFSCapacityPct?: number
  ZFSFragPct?: number
}

export interface PruneStatus {
  active: boolean
  done: boolean
  phase: string
  started_at: string
  finished_at: string
  error: string
  size_before_bytes: number
  size_after_bytes: number
  projects_purged: number
  orphan_vectors: number
  queries_pruned: number
  memory_pruned: number
}

/** Why an index was removed; see internal/purge/removals.go. */
export type RemovalReason = 'went_dormant' | 'deleted' | 'reset' | 'folder_missing' | 'prune' | 'space_root' | 'other'

/** One compaction (VACUUM) pass over the databases. */
export interface CompactionResult {
  at: string
  /** Total size of the main database files before and after. */
  before_bytes: number
  after_bytes: number
  /** Empty when every VACUUM worked; otherwise which database failed and why. */
  error?: string
  /** The VACUUM worked but its result is still in the WAL; the file shrinks when the checkpoint finishes. */
  checkpoint_pending?: boolean
  /** When a failed pass is tried again; absent when no retry is set. */
  retry_at?: string
}

/** One index removal: queued, running or finished. */
export interface Removal {
  id: string
  project_path: string
  reason: RemovalReason | string
  /** "index" keeps notes, memory and handoffs; "everything" is the full delete. */
  scope: 'index' | 'everything' | string
  state: 'queued' | 'running' | 'done' | 'error' | string
  phase?: string
  /** 1 is the next removal to start. */
  queue_position?: number
  /** "project batch_index of batch_size" for removals queued together by one sweep. */
  batch_index?: number
  batch_size?: number
  rows_total: number
  rows_removed: number
  bytes_freed?: number
  /** "reusable": free pages inside the database. "disk": returned to the disk by a compaction. */
  bytes_kind?: 'reusable' | 'disk' | string
  /** The compaction that followed this removal, when one ran for it. */
  compaction?: CompactionResult
  queued_at: string
  started_at?: string
  finished_at?: string
  elapsed_ms?: number
  duration_ms?: number
  error?: string
}

/** GET /api/removals: removals queued or running in run order, and recent ones newest first. */
export interface RemovalsStatus {
  active: Removal[] | null
  recent: Removal[] | null
  /** Free space inside index.db that a compaction would return to the disk. */
  reclaimable_bytes?: number
  /** Size of index.db. */
  index_bytes?: number
  /** The most recent compaction since the server started, whatever asked for it. */
  last_compaction?: CompactionResult
}

export interface BrowseDirEntry {
  name: string
  path: string
}

export interface BrowseDirResult {
  path: string
  parent?: string
  entries: BrowseDirEntry[]
  shortcuts?: BrowseDirEntry[]
  error?: string
}

/** Where a feature flag's own value came from; env locks the flag. */
export type FlagSource = 'env' | 'setting' | 'default'

/** One feature flag's resolved state (`internal/flags.FlagState`). */
export interface FlagState {
  key: string
  description: string
  source: FlagSource
  /** Env var that overrides (and locks) the flag. */
  env: string
  /** Effective value: a feature_handoff_* child reads false while feature_handoff is off. */
  enabled: boolean
  default: boolean
  locked: boolean
  /** Toggling it changes tools/list or the actions a tool accepts. */
  affects_tools: boolean
}

export interface FlagsResponse {
  flags: FlagState[]
}

export interface SetFlagResponse extends FlagsResponse {
  status: string
}

/** Settings keys of the network access section (`internal/netlisten`). */
export type NetworkKey = 'listen_extra_addrs' | 'trusted_hosts' | 'remote_access_token'

/** One extra listener's live state (`internal/netlisten.Status`). */
export interface NetworkListener {
  /** Which server: `mcp` or `dashboard`. */
  server: string
  addr: string
  port: number
  status: 'listening' | 'error'
  error?: string
}

/** Network access settings and live extra listeners (`internal/netlisten.State`). Never carries the token. */
export interface NetworkState {
  listen_extra_addrs: string[] | null
  trusted_hosts: string[] | null
  token_set: boolean
  /** Keys set by their env var, mapped to that var's name; read-only in the dashboard. */
  locked: Partial<Record<NetworkKey, string>> | null
  listeners: NetworkListener[] | null
  /** The -listen / AST_LISTEN base address. */
  base_listen: string
  /** True when the base binds every interface, so extra addresses are skipped. */
  base_wildcard: boolean
}

/** Partial update for POST /api/dashboard/network; lists are comma or newline separated, '' clears. */
export type NetworkUpdate = Partial<Record<NetworkKey, string>>

/** Handoff retention windows and caps (`internal/handoff.Limits`). */
export interface HandoffLimits {
  ttl_days: number
  summary_max_tokens: number
  child_inactive_minutes: number
  tree_max_tokens: number
  tree_max_entries: number
  max_depth: number
  max_children: number
  open_budget_tokens: number
}

export type HandoffStatus = 'open' | 'done' | 'partial' | 'failed' | 'abandoned'

export type HandoffMode = 'fresh' | 'fork'

/** One child session of a handoff (`internal/handoff.ChildView`). */
export interface HandoffChildView {
  session_id: string
  label?: string
  status: HandoffStatus
  depth: number
  opened_at: string
  last_activity_at: string
  result_ref?: string
  summary?: string
  search_calls: number
  repeat_calls: number
  /** repeat_calls / search_calls (OB-1); 0 with no searches. */
  repeat_rate: number
  tokens_available: number
  tokens_delivered: number
  /** tokens_available − tokens_delivered, floored at 0 (OB-2). */
  tokens_saved: number
  active_claims: number
  queued_claims: number
}

/** One handoff in a tree (`internal/handoff.HandoffView`). */
export interface HandoffView {
  handoff: string
  label?: string
  mode: HandoffMode
  depth: number
  parent_session_id: string
  /** Set on a nested handoff: the child session that created it. */
  parent_child_session_id?: string
  created_at: string
  children: HandoffChildView[]
}

/** One handoff tree (`internal/handoff.TreeView`). Times are UTC "YYYY-MM-DD HH:MM:SS". */
export interface HandoffTreeView {
  tree_id: string
  root_session_id: string
  project_path?: string
  created_at: string
  last_access_at: string
  expires_at: string
  expired: boolean
  tokens_used: number
  tokens_max: number
  entries_used: number
  entries_max: number
  active_claims: number
  queued_claims: number
  search_calls: number
  repeat_calls: number
  repeat_rate: number
  tokens_delivered: number
  tokens_saved: number
  handoffs: HandoffView[]
}

export interface HandoffTreesResponse {
  trees: HandoffTreeView[]
  limits: HandoffLimits
  repeat_search_ratio_24h: number
}

/** One handoff's brief (`internal/handoff.HandoffBrief`). */
export interface HandoffBrief {
  handoff: string
  label?: string
  brief: string
}

export interface HandoffScratchpadEntry {
  id: number
  author: string
  type: string
  text: string
  refs?: string[]
  tokens: number
  created_at: string
  retracted?: boolean
}

export interface HandoffClaimView {
  key: string
  holder: string
  holder_label?: string
  reason?: string
  granted_at: string
  queue?: { session_id: string; reason?: string; enqueued_at: string; position: number }[]
}

/** What the tree drawer adds to a tree (`internal/handoff.TreeDetail`). */
export interface HandoffTreeDetail {
  tree_id: string
  briefs: HandoffBrief[]
  /** Newest first, capped by the server; `entries_total` is the full count. */
  entries: HandoffScratchpadEntry[]
  entries_total: number
  claims: HandoffClaimView[]
}

export interface FlushHandoffTreeResponse {
  status: string
  flushed: {
    tree_id: string
    handoffs: number
    children: number
    notes_deleted: number
    memory_deleted: number
  }
}

/** Agent host the installer configures (`internal/installer.Target`). */
export type InstallerTargetId =
  | 'claude_code'
  | 'cursor'
  | 'opencode'
  | 'codex'
  | 'claude_desktop'
  | 'vscode'
  | 'jetbrains'

/** Installable piece of a target, in display and apply order. */
export type InstallerComponentId = 'mcp' | 'skills' | 'rules' | 'hooks'

export type InstallerAction = 'install' | 'uninstall'

/** A component's installed state, computed from the files on disk (IN-8). */
export type InstallerStatus =
  | 'installed'
  | 'outdated'
  | 'modified_by_user'
  | 'missing'
  | 'not_installed'
  | 'externally_managed'
  | 'unsupported'
  | 'covered'

/** What applying a change does to its file. */
export type InstallerChangeKind = 'create' | 'modify' | 'remove-block' | 'delete' | 'none'

/** One target × component cell of `GET /api/dashboard/installer`. */
export interface InstallerComponent {
  component: InstallerComponentId
  supported: boolean
  path?: string
  /** Why the component is unsupported. */
  reason?: string
  status: InstallerStatus
  /** Detail on the status, e.g. a parse error or which target already covers it. */
  status_reason?: string
}

export interface InstallerTarget {
  id: InstallerTargetId
  name: string
  components: InstallerComponent[]
}

export interface InstallerOverview {
  targets: InstallerTarget[]
  /** Findings of the one-time pre-4.0 install-record check (IN-13). */
  legacy_warnings: string[]
  hooks_enabled: boolean
}

export interface InstallerPlanRequest {
  targets: InstallerTargetId[]
  components: InstallerComponentId[]
  action: InstallerAction
  replace_external: boolean
}

/** One file a plan would touch (`internal/installer.FileChange`). */
export interface InstallerFileChange {
  target: InstallerTargetId
  component: InstallerComponentId
  path: string
  kind: InstallerChangeKind
  /** Unified diff; empty for a skipped change. */
  diff: string
  skipped: boolean
  reason?: string
}

export interface InstallerComponentStatus {
  target: InstallerTargetId
  component: InstallerComponentId
  status: InstallerStatus
  path: string
  reason?: string
}

/** A target aborted because one of its files could not be edited safely (IN-3). */
export interface InstallerPlanError {
  target: InstallerTargetId
  component: InstallerComponentId
  code: string
  message: string
}

export interface InstallerPlan {
  plan_id: string
  action: InstallerAction
  changes: InstallerFileChange[]
  status: InstallerComponentStatus[]
  warnings: string[]
  errors?: InstallerPlanError[]
  expires_at: string
}

export interface InstallerBackup {
  /** `<timestamp dir>/<encoded name>`, passed back to restore. */
  id: string
  path: string
  created_at: string
  size: number
  symlink?: boolean
}

export interface InstallerApplyResult {
  plan_id: string
  written: string[]
  backups: InstallerBackup[]
  status: InstallerComponentStatus[]
  warnings: string[]
  /** Components written while their host app was running; it may rewrite the file and undo them. */
  recheck?: InstallerComponentStatus[]
}

export interface InstallerBackupsResponse {
  backups: InstallerBackup[]
}

/** Error thrown by API POSTs; installer apply sets `repreview` when the plan is stale (IN-5). */
export interface ApiError extends Error {
  code: string
  repreview: boolean
  /** Settings saves: the message for each rejected key. */
  fields: Record<string, string>
}

/** POST /api/settings/batch success: the stored values (secrets blank) and the embedder reload result. */
export interface SettingsBatchResult {
  status: string
  values: Record<string, string>
  reloaded?: boolean
  reload_error?: string
  embed_backend?: string
  embed_model?: string
}

/** POST /api/host-disk/test: a one-off check of a host disk health URL. */
export interface HostDiskTestResult {
  ok: boolean
  disks: number
  devices?: string[]
  latency_ms: number
  error?: string
  hint?: string
}

export interface EngineOrderStat {
  entries?: number
  proposals?: number
  hits?: number
  full_accepts?: number
  misses?: number
  proposed_tokens?: number
  accepted_tokens?: number
  acceptance_rate?: number
  accept_rate?: number
  avg_accepted_length?: number
}

export interface EngineComparison {
  repo_ngram_cycles?: number
  repo_ngram_drafted?: number
  repo_ngram_accepted?: number
  repo_ngram_accept_rate?: number
  repo_ngram_avg_per_cycle?: number
  context_copy_cycles?: number
  context_copy_drafted?: number
  context_copy_accepted?: number
  context_copy_accept_rate?: number
  context_copy_avg_per_cycle?: number
  mtp_head_cycles?: number
  mtp_head_drafted?: number
  mtp_head_accepted?: number
  mtp_head_accept_rate?: number
  mtp_head_avg_per_cycle?: number
  delta_tok_per_cycle_vs_mtp?: number
  net_tokens_vs_mtp?: number
  verdict?: 'helping' | 'neutral' | 'overhead' | 'warming_up' | string
}

export interface EnginePerformance {
  avg_tps?: number
  avg_ttft_s?: number
  avg_ingest_ms?: number
  total_generation_duration_s?: number
  total_prompt_chunks?: number
  deduped_prompt_chunks?: number
  prompt_chunk_dedup_rate?: number
  total_ast_drafts?: number
  deduped_ast_drafts?: number
  ast_draft_dedup_rate?: number
}

export interface EngineAdaptive {
  short_turn_skips?: number
  cooldown_skips?: number
  max_budget_reached?: number
  max_streak_reached?: number
}

export interface EngineTTLHealth {
  base_ttl_s?: number
  max_ttl_s?: number
  live_entries?: number
  boosted_entries?: number
  boosted_share?: number
  avg_ttl_s?: number
  max_active_ttl_s?: number
  avg_remaining_ttl_s?: number
  ttl_extensions?: number
  expired_pruned?: number
  miss_pruned?: number
  evictions?: number
}

export interface EngineTopEntry {
  repo_id?: string
  key_len: number
  cont_len: number
  key_tokens: number[]
  continuation_tokens: number[]
  key_text?: string
  continuation_text?: string
  occurrences: number
  hits: number
  accepted_tokens: number
  proposed_tokens: number
  accept_rate: number
  consecutive_misses: number
  ttl_s: number
  remaining_ttl_s: number
  priority_score: number
}

export interface EngineRecentRequest {
  timestamp?: number
  repo_id?: string
  cycles?: number
  completion_tokens?: number
  prompt_tokens?: number
  cached_tokens?: number
  generation_duration?: number
  ttft_s?: number
  tps?: number
  ingest_ms?: number
  prompt_chunks_new?: number
  prompt_chunks_deduped?: number
  ast_drafts_new?: number
  ast_drafts_deduped?: number
  adaptive_draft?: boolean
  adaptive_short_skips?: number
  adaptive_cooldown_skips?: number
  peak_draft_budget?: number
  max_streak?: number
  tok_per_cycle?: number
  repo_ngram_cycles?: number
  repo_ngram_drafted?: number
  repo_ngram_accepted?: number
  repo_ngram_full_accepts?: number
  repo_ngram_accept_rate?: number
  repo_ngram_token_share?: number
  repo_ngram_avg_per_cycle?: number
  context_copy_cycles?: number
  context_copy_drafted?: number
  context_copy_accepted?: number
  context_copy_avg_per_cycle?: number
  mtp_head_cycles?: number
  mtp_head_drafted?: number
  mtp_head_accepted?: number
  mtp_head_avg_per_cycle?: number
  delta_tok_per_cycle_vs_mtp?: number
  net_tokens_vs_mtp?: number
}

export interface EngineRepoReport {
  repo_id?: string
  vocab_key?: string
  total_entries?: number
  unique_keys?: number
  requests_served?: number
  total_completion_tokens?: number
  total_ingests?: number
  total_lookups?: number
  lookup_matches?: number
  lookup_hit_rate?: number
  hit_rate?: number
  verify_cycles?: number
  total_hits?: number
  full_accepts?: number
  partial_accepts?: number
  total_misses?: number
  wide_proposals?: number
  narrow_proposals?: number
  verify_hit_rate?: number
  total_proposed_tokens?: number
  total_accepted_tokens?: number
  token_accept_rate?: number
  saved_decode_steps?: number
  avg_draft_length?: number
  avg_accepted_length?: number
  repo_ngram_token_share?: number
  performance?: EnginePerformance
  adaptive?: EngineAdaptive
  comparison?: EngineComparison
  by_order?: Record<string, EngineOrderStat>
  ttl_health?: EngineTTLHealth
  top_entries?: EngineTopEntry[]
  recent_requests?: EngineRecentRequest[]
}

export interface EngineStatsTotals extends EngineRepoReport {
  repo_count?: number
  entries?: number
  hits?: number
  accepted_tokens?: number
  proposed_tokens?: number
  hit_rate?: number
  ttl_extensions?: number
  miss_pruned?: number
  evictions?: number
  expired_pruned?: number
  boosted_entries?: number
  live_entries?: number
  boosted_share?: number
}

export interface EngineStatsResponse {
  enabled: boolean
  connected: boolean
  mode?: string
  engine_url?: string
  has_api_key?: boolean
  selected_repo_id?: string
  project_repo_id?: string
  totals?: EngineStatsTotals
  repos?: EngineRepoReport[]
  loaded_vocabs?: Record<string, string>
  error?: string
}

export interface EngineResetResponse {
  enabled: boolean
  connected: boolean
  status: string
  tables_reset: number
  error?: string
}

export interface EnginePrewarmResponse {
  enabled: boolean
  connected: boolean
  status: string
  repo_id?: string
  texts_sent: number
  entries_added: number
  ingested_entries: number
  total_entries: number
  duration_ms: number
  error?: string
}

export interface EngineAutofillResponse {
  detected: boolean
  running: boolean
  engine_url?: string
  has_api_key: boolean
  filled_url: boolean
  filled_api_key: boolean
  source?: string
  error?: string
}

export type OptClusterKind =
  | 'synonym_local'
  | 'naming_drift'
  | 'signature_drift'
  | 'boilerplate_idiom'

export interface OptVariantStat {
  name: string
  count: number
}

export interface OptByteEdit {
  file: string
  start_byte: number
  end_byte: number
  old_text: string
  new_text: string
  line: number
}

export interface OptSimDelta {
  before_steps: number
  after_steps: number
  saved_decode_steps: number
  before_hit_rate: number
  after_hit_rate: number
}

export interface OptCandidateCluster {
  id: string
  kind: OptClusterKind
  canonical_name: string
  variants: OptVariantStat[]
  edits: OptByteEdit[]
  score: number
  sim_delta: OptSimDelta
  reason: string
  includes_exported?: boolean
}

export interface OptAdvisoryItem {
  file: string
  name: string
  reason: string
  line: number
}

export interface OptReport {
  repo_root: string
  tokenizer_mode: string
  clusters?: OptCandidateCluster[]
  advisories?: OptAdvisoryItem[]
  suppressed_count: number
  total_saved_steps: number
}

export interface OptFileDiff {
  file: string
  edits: number
  diff: string
  added: number
  removed: number
}

export interface OptDiffPreview {
  repo_root: string
  cluster_count: number
  edit_count: number
  added: number
  removed: number
  total_saved_steps: number
  files?: OptFileDiff[]
  unified_diff: string
}

export interface OptConventionsOutput {
  toml_snippet: string
  agents_snippet: string
  compact_summary?: string
  conventions_path?: string
  agents_path?: string
  wrote_conventions?: boolean
  wrote_agents?: boolean
}

export interface OptClusterApplyResult {
  cluster_id: string
  canonical_name: string
  status: 'kept' | 'reverted' | 'dry_run' | 'skipped'
  saved_decode_steps: number
  error?: string
}

export interface OptApplyReport {
  repo_root: string
  results?: OptClusterApplyResult[]
  net_saved_steps: number
  dry_run: boolean
}

export interface OptAnalyzeResponse {
  opt_report: OptReport
  diff: OptDiffPreview
  conventions: OptConventionsOutput
  auto_conventions_enabled: boolean
}

export interface OptConvertRequest {
  project_path: string
  scope?: string
  cluster_ids?: string[]
  test_cmd?: string
  allow_dirty?: boolean
  write?: boolean
  include_exported?: boolean
  write_conventions?: boolean
  write_agents?: boolean
  prewarm?: boolean
  repo_id?: string
  model?: string
}

export interface OptConvertResponse {
  opt_report: OptReport
  diff: OptDiffPreview
  apply_report?: OptApplyReport
  conventions: OptConventionsOutput
  prewarm?: {
    mode: string
    added: number
    updated: number
    total_entries: number
    preserved_hits: number
    snapshot_path?: string
  }
  applied: boolean
  memory_ref?: string
  error?: string
}

export interface OptConventionsRequest {
  project_path: string
  scope?: string
  include_exported?: boolean
  write_toml?: boolean
  write_agents?: boolean
  store_memory?: boolean
}

export interface OptConventionsResponse {
  conventions: OptConventionsOutput
  memory_ref?: string
  total_saved_steps: number
  cluster_count: number
  error?: string
}

export interface OptStatusResponse {
  enabled: boolean
  auto_conventions_enabled: boolean
  engine_enabled: boolean
  engine_connected: boolean
}

/** Where a project's retention comes from. */
export type RetentionSource = 'default' | 'pinned' | 'base_clone' | 'space' | 'explicit'

/** One project's retention and activity, as /api/retention reports it. */
export interface RetentionStatus {
  project_path: string
  /** "never" or a number of days as a string. */
  retention: string
  source: RetentionSource
  /** For source "space": the space folder the retention comes from. */
  source_path?: string
  set_by?: string
  set_via?: string
  set_at?: string
  last_activity?: string
  last_activity_estimated?: boolean
  last_activity_from?: string
  days_until_dormant?: number
  dormant: boolean
  dormant_since?: string
  pinned?: boolean
  base_clone?: boolean
  space?: string
}

/** An indexed project row in the Dormant projects table. */
export interface RetentionProject extends RetentionStatus {
  files: number
  symbols: number
}

/** The per-instance dormancy settings. Retentions are "never" or days as a string. */
export interface RetentionSettings {
  enabled: boolean
  retention_default: string
  retention_pinned: string
  retention_base_clone: string
  base_clone_roots: string[]
}

export type RetentionSettingKey = keyof RetentionSettings

export type RetentionSettingsUpdate = Partial<RetentionSettings>

export type RetentionOutcome = 'would_go_dormant' | 'went_dormant' | 'busy' | 'kept_as_copy_source' | 'error'

/** A project a sweep found past its retention. */
export interface RetentionCandidate extends RetentionStatus {
  idle_days: number
  outcome: RetentionOutcome | string
  reason?: string
}

/** Which projects a sweep looks at: all, standalone projects, or checkouts inside spaces. */
export type RetentionSweepScope = 'all' | 'projects' | 'spaces'

/** The result of one dormancy sweep (the daily one, one run by hand, or a preview). */
export interface RetentionReport {
  at: string
  enabled: boolean
  dry_run: boolean
  scope?: RetentionSweepScope
  checked: number
  would_go_dormant: number
  went_dormant: number
  skipped: number
  candidates: RetentionCandidate[] | null
  truncated?: boolean
}

/** One entry in a project's dormancy history. */
export interface RetentionEvent {
  id: number
  project_path: string
  event: string
  detail?: string
  actor?: string
  via?: string
  at: string
}

/** GET /api/retention/sweep: the instance switch, the sweep in progress and the last stored report. */
export interface RetentionSweepStatus {
  enabled: boolean
  running?: { started_at: string; dry_run: boolean; scope: RetentionSweepScope }
  report?: RetentionReport
}

export interface RetentionOverview {
  settings: RetentionSettings
  env_locked: string[] | null
  projects: RetentionProject[] | null
  dormant: RetentionStatus[] | null
  events: RetentionEvent[] | null
  report?: RetentionReport
}
