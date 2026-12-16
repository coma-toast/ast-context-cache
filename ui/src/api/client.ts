import type {
  AnalyticsData,
  AnalyticsRangeId,
  AnalyticsSlowCall,
  ApiError,
  BrowseDirResult,
  ContextNoteDetailResponse,
  ContextNoteListParams,
  ContextNoteListResponse,
  ContextSessionsResponse,
  DataDirMoveOnConflict,
  DataDirMoveStatus,
  DocEntriesResponse,
  EngineAutofillResponse,
  EnginePrewarmResponse,
  EngineResetResponse,
  EngineStatsResponse,
  FeatureCoverage,
  FlagsResponse,
  FlushHandoffTreeResponse,
  HandoffTreeDetail,
  HandoffTreesResponse,
  Health,
  HostDiskTestResult,
  HostUsageResponse,
  IndexHealth,
  InstallerApplyResult,
  InstallerBackupsResponse,
  InstallerOverview,
  InstallerPlan,
  InstallerPlanRequest,
  KBActionRequest,
  KBActionResponse,
  KBCreateInput,
  KBDetailResponse,
  KBListParams,
  KBListResponse,
  KBMutationResponse,
  KBUpdateInput,
  MCPTier,
  MemoryData,
  NetworkState,
  NetworkUpdate,
  ONNXRuntimeInstallResult,
  Project,
  PruneStatus,
  ReconcileSpacesResult,
  RemovalsStatus,
  RetentionOverview,
  RetentionProject,
  RetentionReport,
  RetentionSweepScope,
  RetentionSweepStatus,
  RetentionSettings,
  RetentionSettingsUpdate,
  SetFlagResponse,
  SettingsBatchResult,
  SettingsData,
  StartWatcherSpaceResult,
  Stats,
  UpdateCheckResult,
  UpdateStatus,
  WeeklyDigest,
} from './types'

function qs(projectId?: string, extra?: Record<string, string>): string {
  const p = new URLSearchParams()
  if (projectId) p.set('project_id', projectId)
  if (extra) {
    for (const [k, v] of Object.entries(extra)) p.set(k, v)
  }
  const s = p.toString()
  return s ? `?${s}` : ''
}

/** Absolute path from site root — works when SPA is served at /dashboard/ */
export function apiUrl(path: string): string {
  if (path.startsWith('http://') || path.startsWith('https://')) return path
  const normalized = path.startsWith('/') ? path : `/${path}`
  if (typeof window !== 'undefined') return `${window.location.origin}${normalized}`
  return normalized
}

/** Where the server sends remote browsers without a session (`httpguard.LoginPath`). */
export const LOGIN_PATH = '/login'

/**
 * A 401 means this browser reached the dashboard remotely and its session cookie is missing or
 * stale (the access token was rotated): send it to the login form instead of showing API errors.
 */
function redirectOnUnauthorized(status: number) {
  if (status === 401 && typeof window !== 'undefined' && window.location.pathname !== LOGIN_PATH) {
    window.location.assign(LOGIN_PATH)
  }
}

async function get<T>(path: string): Promise<T> {
  const url = apiUrl(path)
  let r: Response
  try {
    r = await fetch(url, { headers: { Accept: 'application/json' } })
  } catch (e) {
    throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
  }
  redirectOnUnauthorized(r.status)
  const text = await r.text()
  if (!r.ok) {
    throw new Error(`${path}: HTTP ${r.status}${text ? ` — ${text.slice(0, 120)}` : ''}`)
  }
  if (!text.trim()) {
    throw new Error(`${path}: empty response`)
  }
  try {
    return JSON.parse(text) as T
  } catch {
    throw new Error(`${path}: invalid JSON`)
  }
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const url = apiUrl(path)
  let r: Response
  try {
    r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
    })
  } catch (e) {
    throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
  }
  redirectOnUnauthorized(r.status)
  const text = await r.text()
  let data: T & ErrorBody
  try {
    data = JSON.parse(text) as T & ErrorBody
  } catch {
    throw new Error(`${path}: invalid JSON (HTTP ${r.status})`)
  }
  if (!r.ok || data.error) throw apiError(data.error || `${path}: HTTP ${r.status}`, data)
  return data
}

async function put<T>(path: string, body: unknown): Promise<T> {
  const url = apiUrl(path)
  let r: Response
  try {
    r = await fetch(url, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
    })
  } catch (e) {
    throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
  }
  redirectOnUnauthorized(r.status)
  const text = await r.text()
  let data: T & ErrorBody
  try {
    data = JSON.parse(text) as T & ErrorBody
  } catch {
    throw new Error(`${path}: invalid JSON (HTTP ${r.status})`)
  }
  if (!r.ok || data.error) throw apiError(data.error || `${path}: HTTP ${r.status}`, data)
  return data
}

async function del<T>(path: string): Promise<T> {
  const url = apiUrl(path)
  let r: Response
  try {
    r = await fetch(url, {
      method: 'DELETE',
      credentials: 'same-origin',
      headers: { Accept: 'application/json' },
    })
  } catch (e) {
    throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
  }
  redirectOnUnauthorized(r.status)
  const text = await r.text()
  let data: T & ErrorBody
  try {
    data = JSON.parse(text) as T & ErrorBody
  } catch {
    throw new Error(`${path}: invalid JSON (HTTP ${r.status})`)
  }
  if (!r.ok || data.error) throw apiError(data.error || `${path}: HTTP ${r.status}`, data)
  return data
}

function kbQueryString(params: KBListParams = {}, extra?: Record<string, string>): string {
  const p = new URLSearchParams()
  if (params.q) p.set('q', params.q)
  if (params.kinds?.length) p.set('kinds', params.kinds.join(','))
  if (params.scope) p.set('scope', params.scope)
  if (params.project_id) p.set('project_id', params.project_id)
  if (params.session_id) p.set('session_id', params.session_id)
  if (params.status) p.set('status', params.status)
  if (params.tags?.length) p.set('tags', params.tags.join(','))
  if (params.actor) p.set('actor', params.actor)
  if (params.since) p.set('since', params.since)
  if (params.until) p.set('until', params.until)
  if (params.verified_only) p.set('verified_only', 'true')
  if (params.sort) p.set('sort', params.sort)
  if (params.page != null) p.set('page', String(params.page))
  if (params.per_page != null) p.set('per_page', String(params.per_page))
  if (extra) {
    for (const [k, v] of Object.entries(extra)) p.set(k, v)
  }
  const s = p.toString()
  return s ? `?${s}` : ''
}

function contextNotesQueryString(params: ContextNoteListParams = {}): string {
  const p = new URLSearchParams()
  if (params.q) p.set('q', params.q)
  if (params.filter) p.set('filter', params.filter)
  if (params.sort) p.set('sort', params.sort)
  if (params.session_id) p.set('session_id', params.session_id)
  if (params.project_id) p.set('project_id', params.project_id)
  if (params.kind) p.set('kind', params.kind)
  if (params.tags?.length) p.set('tags', params.tags.join(','))
  if (params.page != null) p.set('page', String(params.page))
  if (params.per_page != null) p.set('per_page', String(params.per_page))
  const s = p.toString()
  return s ? `?${s}` : ''
}

interface ErrorBody {
  error?: string
  code?: string
  repreview?: boolean
  /** Settings saves: the message for each rejected key. */
  errors?: Record<string, string>
  field?: string
}

/**
 * Carries the server's error code, repreview hint (installer apply, IN-5) and per-key settings
 * errors on the thrown Error.
 */
function apiError(message: string, body: ErrorBody): ApiError {
  const fields = body.errors ?? (body.field ? { [body.field]: message } : {})
  return Object.assign(new Error(message), { code: body.code ?? '', repreview: body.repreview === true, fields })
}

/** POST that returns JSON even when the server signals failure via ok:false / HTTP 4xx/5xx. */
async function postEmbedderAction<T extends { ok?: boolean; error?: string }>(path: string): Promise<T> {
  const url = apiUrl(path)
  let r: Response
  try {
    r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: '{}',
    })
  } catch (e) {
    throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
  }
  const text = await r.text()
  try {
    return JSON.parse(text) as T
  } catch {
    throw new Error(`${path}: invalid JSON (HTTP ${r.status})`)
  }
}

export const api = {
  health: () => get<Health>('/api/dashboard/health'),
  stats: (projectId?: string) => get<Stats>(`/api/dashboard/stats${qs(projectId)}`),
  weeklyDigest: (projectId?: string) => get<WeeklyDigest>(`/api/dashboard/weekly-digest${qs(projectId)}`),
  featureCoverage: (projectId?: string) => get<FeatureCoverage>(`/api/dashboard/feature-coverage${qs(projectId)}`),
  hostUsage: () => get<HostUsageResponse>('/api/dashboard/host-usage'),
  contextSessions: (projectId?: string) =>
    get<ContextSessionsResponse>(`/api/dashboard/context-sessions${qs(projectId)}`),
  indexHealth: (projectId?: string) => get<IndexHealth>(`/api/dashboard/index-health${qs(projectId)}`),
  memory: (projectId?: string, page = 1) =>
    get<MemoryData>(`/api/dashboard/memory${qs(projectId, { doc_sources_page: String(page) })}`),
  kbList: (params: KBListParams = {}) => get<KBListResponse>(`/api/dashboard/kb${kbQueryString(params)}`),
  kbGetEntry: (ref: string) => get<KBDetailResponse>(`/api/dashboard/kb/entry?ref=${encodeURIComponent(ref)}`),
  kbCreateEntry: (body: KBCreateInput) => post<KBMutationResponse>('/api/dashboard/kb/entry', body),
  kbUpdateEntry: (body: KBUpdateInput) => put<KBMutationResponse>('/api/dashboard/kb/entry', body),
  kbEntryAction: (body: KBActionRequest) => post<KBActionResponse>('/api/dashboard/kb/entry/action', body),
  kbExportUrl: (params: KBListParams, format: 'markdown' | 'json') =>
    apiUrl(`/api/dashboard/kb/export${kbQueryString(params, { format })}`),
  kbExportDownload: async (params: KBListParams, format: 'markdown' | 'json'): Promise<void> => {
    const path = `/api/dashboard/kb/export${kbQueryString(params, { format })}`
    const url = apiUrl(path)
    let r: Response
    try {
      r = await fetch(url, { credentials: 'same-origin' })
    } catch (e) {
      throw new Error(`${path}: network error (${e instanceof Error ? e.message : 'fetch failed'})`)
    }
    redirectOnUnauthorized(r.status)
    if (!r.ok) {
      const text = await r.text()
      let msg = `${path}: HTTP ${r.status}`
      try {
        const parsed = JSON.parse(text) as ErrorBody
        if (parsed.error) msg = parsed.error
      } catch {
        if (text) msg = `${msg} — ${text.slice(0, 120)}`
      }
      throw new Error(msg)
    }
    const blob = await r.blob()
    const defaultName = format === 'markdown' ? 'knowledge-base.md' : 'knowledge-base.json'
    const disp = r.headers.get('Content-Disposition') || ''
    const match = /filename="([^"]+)"/i.exec(disp)
    const filename = match?.[1] || defaultName
    if (typeof document !== 'undefined') {
      const objUrl = URL.createObjectURL(blob)
      try {
        const a = document.createElement('a')
        a.href = objUrl
        a.download = filename
        document.body.appendChild(a)
        a.click()
        a.remove()
      } finally {
        URL.revokeObjectURL(objUrl)
      }
    }
  },
  contextNotesList: (params: ContextNoteListParams = {}) =>
    get<ContextNoteListResponse>(`/api/dashboard/context-notes${contextNotesQueryString(params)}`),
  contextNoteDetail: (ref: string) =>
    get<ContextNoteDetailResponse>(`/api/dashboard/context-notes/detail?ref=${encodeURIComponent(ref)}`),
  contextNoteDelete: (ref: string) =>
    del<{ status: string; ref: string; virtual_tokens_freed: number }>(
      `/api/dashboard/context-notes?ref=${encodeURIComponent(ref)}`,
    ),
  docEntries: (sourceId: number, q?: string, page?: number, perPage?: number) => {
    const p = new URLSearchParams({ source_id: String(sourceId) })
    if (q) p.set('q', q)
    if (page != null) p.set('page', String(page))
    if (perPage != null) p.set('per_page', String(perPage))
    return get<DocEntriesResponse>(`/api/dashboard/doc-entries?${p.toString()}`)
  },
  settings: () => get<SettingsData>('/api/dashboard/settings'),
  projects: () => get<Project[]>('/api/projects'),
  recentSplit: (projectId?: string) =>
    get<{ mcp: import('./types').RecentQuery[]; indexing: import('./types').RecentQuery[] }>(
      `/api/dashboard/recent-split${qs(projectId)}`,
    ),
  recentLogs: () =>
    get<{ lines: import('./types').RecentLogLine[]; path: string; file_truncated: boolean; tail_lines: number }>(
      '/api/dashboard/recent-logs',
    ),
  analytics: (projectId: string | undefined, range: AnalyticsRangeId) =>
    get<AnalyticsData>(`/api/dashboard/analytics${qs(projectId, { range })}`),
  analyticsSlowest: (projectId: string | undefined, range: AnalyticsRangeId, tool: string) =>
    get<AnalyticsSlowCall[]>(`/api/dashboard/analytics/slowest${qs(projectId, { range, tool })}`),
  symbolKinds: (projectId?: string) => get<{ kind: string; count: number }[]>(`/api/symbol-kinds${qs(projectId)}`),
  languageStats: (projectId?: string) =>
    get<{ language: string; count: number; symbols?: number; files?: number }[]>(
      `/api/language-stats${qs(projectId)}`,
    ),
  topImports: (projectId?: string) => get<{ target: string; count: number }[]>(`/api/top-imports${qs(projectId)}`),
  mcpTier: () => get<MCPTier>('/api/dashboard/mcp-tier'),
  flags: () => get<FlagsResponse>('/api/dashboard/flags'),
  setFlag: (key: string, enabled: boolean) => post<SetFlagResponse>('/api/dashboard/flags', { key, enabled }),
  network: () => get<NetworkState>('/api/dashboard/network'),
  setNetwork: (update: NetworkUpdate) => post<NetworkState>('/api/dashboard/network', update),
  handoffTrees: (limit = 20) => get<HandoffTreesResponse>(`/api/dashboard/handoff-trees?limit=${limit}`),
  handoffTreeDetail: (treeId: string) =>
    get<HandoffTreeDetail>(`/api/dashboard/handoff-trees/detail?tree_id=${encodeURIComponent(treeId)}`),
  flushHandoffTree: (treeId: string) =>
    post<FlushHandoffTreeResponse>('/api/dashboard/handoff-trees/flush', { tree_id: treeId }),
  saveSetting: (key: string, value: string) => post<{ status?: string; error?: string }>('/api/settings', { key, value }),
  /** Validates every key, then saves them together; rejects with ApiError.fields on a 4xx. */
  saveSettings: (settings: Record<string, string>) => post<SettingsBatchResult>('/api/settings/batch', { settings }),
  pinProject: (project_path: string, pinned: boolean) => post('/api/pin-project', { project_path, pinned }),
  getPinnedNote: (project: string) => get<{ ref: string; project_path: string; content: string; token_est: number; created_at: string } | { error: string }>(`/api/pinned-note?project=${encodeURIComponent(project)}`),
  savePinnedNote: (project_path: string, content: string, origin?: string) => put<{ ref: string; project_path: string; content: string; token_est: number; created_at: string } | { error: string }>('/api/pinned-note', { project_path, content, origin }),
  countTokens: (text: string) => post<{ token_est: number }>('/api/count-tokens', { text }),
  resetProject: (project_path: string) => post('/api/reset-project', { project_path }),
  deleteWatcher: (project_path: string) => post('/api/delete-watcher', { project_path }),
  startWatcher: (project_path: string) => post<{ status?: string }>('/api/start-watcher', { project_path }),
  startWatcherSpace: (space: string) => post<StartWatcherSpaceResult>('/api/start-watcher-space', { space }),
  reconcileSpaces: () => post<ReconcileSpacesResult>('/api/reconcile-spaces', {}),
  retention: () => get<RetentionOverview>('/api/retention'),
  /** retention is a number of days, "never", or "default" to go back to the default. */
  setRetention: (project_path: string, retention: string) =>
    post<{ status: string; project: RetentionProject }>('/api/retention', { project_path, retention, actor: 'dashboard' }),
  /** Saves only the fields given; rejects with the server's message on a 400. */
  saveRetentionSettings: (update: RetentionSettingsUpdate) =>
    post<{ status: string; settings: RetentionSettings; env_locked: string[] }>('/api/retention/settings', update),
  /** The dormancy switch, the sweep in progress (if any) and the last stored report. */
  retentionSweepStatus: () => get<RetentionSweepStatus>('/api/retention/sweep'),
  /** Previews a dormancy sweep; nothing goes dormant. */
  previewRetentionSweep: (scope: RetentionSweepScope = 'all') => post<RetentionReport>('/api/retention/sweep', { dry_run: true, scope }),
  /** Starts the real sweep in the background; rejects while another sweep is running. */
  runRetentionSweep: (scope: RetentionSweepScope = 'all') =>
    post<RetentionSweepStatus>('/api/retention/sweep', { dry_run: false, scope, background: true }),
  stopWatcher: (project_path: string) => post<{ status?: string }>('/api/stop-watcher', { project_path }),
  indexProject: (project_path: string) =>
    post<{ status?: string; symbols?: number }>('/api/index-project', { project_path }),
  setProjectLabel: (project_path: string, label: string) =>
    post<{ status?: string; label?: string; custom?: boolean }>('/api/project-label', { project_path, label }),
  setProjectExcludes: (project_path: string, patterns: string[]) =>
    post<{ status?: string; patterns?: string[] | null }>('/api/project-excludes', { project_path, patterns }),
  linkProject: (parent_path: string, child_path: string) =>
    post('/api/project-links', { parent_path, child_path }),
  unlinkProject: (parent_path: string, child_path: string) =>
    fetch(apiUrl('/api/project-links'), {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ parent_path, child_path }),
    }).then(async (r) => {
      const d = await r.json()
      if (!r.ok || d.error) throw new Error(d.error || 'unlink failed')
      return d
    }),
  flushContextAll: () => post('/api/flush-context', { all: true }),
  flushContextOrphans: (projectPath?: string) =>
    post<{ flushed_refs: number; virtual_tokens_freed: number; kept_recent: number }>('/api/flush-context', {
      orphans: true,
      project_path: projectPath ?? '',
    }),
  flushContextSession: (session_id: string) => post('/api/flush-context', { session_id }),
  docSourceAction: (action: string, id: number) => post('/api/doc-sources', { action, id }),
  addDocSource: (name: string, url: string, type: string, version = '') =>
    post('/api/doc-sources', { action: 'add', name, url, type, version }),
  installDocPack: () =>
    post<{ status?: string; pack?: string; added?: number }>('/api/doc-packs/install', {}),
  installer: () => get<InstallerOverview>('/api/dashboard/installer'),
  installerPreview: (req: InstallerPlanRequest) => post<InstallerPlan>('/api/dashboard/installer/preview', req),
  /** Rejects with an ApiError whose `repreview` is set when the plan must be previewed again. */
  installerApply: (plan_id: string) => post<InstallerApplyResult>('/api/dashboard/installer/apply', { plan_id }),
  installerBackups: () => get<InstallerBackupsResponse>('/api/dashboard/installer/backups'),
  installerRestore: (backup_id: string) =>
    post<{ status: string; backup_id: string }>('/api/dashboard/installer/restore', { backup_id }),
  installerDismissLegacy: () => post<{ status: string }>('/api/dashboard/installer/legacy/dismiss', {}),
  embedderTest: () => post<{ status?: string; error?: string }>('/api/embedder/test', {}),
  hostDiskTest: (url: string) => post<HostDiskTestResult>('/api/host-disk/test', { url }),
  embedderRetry: () =>
    postEmbedderAction<{ ok?: boolean; state?: string; error?: string; skipped?: boolean }>('/api/embedder/retry'),
  retryPendingEmbeds: () => post<{ status?: string; queued: number }>('/api/embed-pending/retry', {}),
  embedderDismissAlert: () =>
    postEmbedderAction<{ ok?: boolean; state?: string; error?: string }>('/api/embedder/dismiss-alert'),
  walCheckpoint: () => post<{ started?: boolean; status?: string }>('/api/wal-checkpoint', {}),
  moveDataDir: (target: string, onConflict: DataDirMoveOnConflict = 'ask') =>
    post<{ started?: boolean; cancelled?: boolean; status?: string; error?: string }>('/api/data-dir/move', {
      target,
      on_conflict: onConflict,
    }),
  clearDataDirOverride: () => post<{ status?: string; message?: string }>('/api/data-dir/clear-override', {}),
  dataDirMoveStatus: () => get<DataDirMoveStatus>('/api/data-dir/status'),
  updateCheck: (force = false) => get<UpdateCheckResult>(`/api/update/check${force ? '?force=1' : ''}`),
  startUpdate: () => post<{ started?: boolean; error?: string }>('/api/update/start', {}),
  updateStatus: () => get<UpdateStatus>('/api/update/status'),
  restartNow: () => post<{ status?: string; error?: string }>('/api/restart-now', {}),
  installONNXRuntime: () => post<ONNXRuntimeInstallResult>('/api/onnxruntime/install', {}),
  prune: () => post<{ started?: boolean; status?: string; error?: string }>('/api/prune', {}),
  pruneStatus: () => get<PruneStatus>('/api/prune/status'),
  removals: () => get<RemovalsStatus>('/api/removals'),
  browseDir: (path?: string) => get<BrowseDirResult>(`/api/browse-dir${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  adjustEmbedWorkers: (delta: number) => post<{ status?: string; workers?: number; error?: string }>('/api/embed-workers', { delta }),
  adjustEmbedAuxWorkers: (delta: number) =>
    post<{ status?: string; workers?: number; error?: string }>('/api/embed-aux-workers', { delta }),
  setEmbedWorkers: (count: number) =>
    post<{ status?: string; workers?: number; error?: string }>('/api/embed-workers', { count }),
  setEmbedAuxWorkers: (count: number) =>
    post<{ status?: string; workers?: number; error?: string }>('/api/embed-aux-workers', { count }),
  engineStats: (opts?: { projectPath?: string; repoId?: string }) => {
    const p = new URLSearchParams()
    if (opts?.projectPath) p.set('project_path', opts.projectPath)
    if (opts?.repoId) p.set('repo_id', opts.repoId)
    const q = p.toString()
    return get<EngineStatsResponse>(`/api/engine/stats${q ? `?${q}` : ''}`)
  },
  engineAutofill: (opts?: { force?: boolean }) =>
    post<EngineAutofillResponse>('/api/engine/autofill', { force: Boolean(opts?.force) }),
  engineReset: (repoId?: string, clearEntries = false) =>
    post<EngineResetResponse>('/api/engine/reset', {
      repo_id: repoId ?? '',
      clear_entries: clearEntries,
    }),
  enginePrewarm: (projectPath: string, repoId?: string, model?: string) =>
    post<EnginePrewarmResponse>('/api/engine/prewarm', {
      project_path: projectPath,
      repo_id: repoId ?? '',
      model: model ?? '',
    }),
  optimizeStatus: () => get<import('./types').OptStatusResponse>('/api/optimize/status'),
  optimizeAnalyze: (projectPath: string, opts?: { scope?: string; includeExported?: boolean }) =>
    post<import('./types').OptAnalyzeResponse>('/api/optimize/analyze', {
      project_path: projectPath,
      scope: opts?.scope ?? '',
      include_exported: opts?.includeExported ?? false,
    }),
  optimizeConvert: (req: import('./types').OptConvertRequest) =>
    post<import('./types').OptConvertResponse>('/api/optimize/convert', req),
  optimizeConventions: (req: import('./types').OptConventionsRequest) =>
    post<import('./types').OptConventionsResponse>('/api/optimize/conventions', req),
}

export function formatUptime(ns: number): string {
  const sec = Math.floor(ns / 1e9)
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  if (h > 0) return `${h}h ${m}m`
  return `${m}m`
}

export function formatNum(n: number): string {
  if (n == null || !Number.isFinite(n)) return '0'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

export function formatBytes(n: number): string {
  if (n == null || !Number.isFinite(n)) return '0 B'
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB`
  if (n >= 1024) return `${Math.round(n / 1024)} KB`
  return `${n} B`
}
