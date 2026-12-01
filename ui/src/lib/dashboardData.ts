/** One dashboard endpoint (or group fetched together) that the app keeps in state. */
export type DataKey =
  | 'health'
  | 'stats'
  | 'weeklyDigest'
  | 'featureCoverage'
  | 'contextSessions'
  | 'handoffTrees'
  | 'hostUsage'
  | 'indexHealth'
  | 'memory'
  | 'settings'
  | 'mcpTier'
  | 'timeseries'
  | 'tools'
  | 'symbolKinds'
  | 'languageStats'
  | 'topImports'
  | 'recent'
  | 'projects'

export const ALL_DATA_KEYS: readonly DataKey[] = [
  'health',
  'stats',
  'weeklyDigest',
  'featureCoverage',
  'contextSessions',
  'handoffTrees',
  'hostUsage',
  'indexHealth',
  'memory',
  'settings',
  'mcpTier',
  'timeseries',
  'tools',
  'symbolKinds',
  'languageStats',
  'topImports',
  'recent',
  'projects',
]

/** Shown on every tab: the health bar, the project filter, and the instance name and scope. */
export const SHELL_KEYS: readonly DataKey[] = ['health', 'projects', 'settings']

/** What each tab shows. A tab fetches only these (plus SHELL_KEYS). */
export const TAB_KEYS: Record<string, readonly DataKey[]> = {
  overview: ['stats', 'weeklyDigest', 'featureCoverage', 'contextSessions', 'handoffTrees', 'hostUsage', 'indexHealth'],
  memory: ['memory'],
  activity: ['timeseries'],
  analytics: ['tools', 'symbolKinds', 'languageStats', 'topImports'],
  recent: ['recent'],
  settings: ['mcpTier', 'indexHealth'],
}

/** Keys whose data depends on the project filter. */
export const PROJECT_SCOPED_KEYS: readonly DataKey[] = [
  'stats',
  'weeklyDigest',
  'featureCoverage',
  'contextSessions',
  'indexHealth',
  'memory',
  'timeseries',
  'tools',
  'symbolKinds',
  'languageStats',
  'topImports',
  'recent',
]

export function keysForTab(tab: string): DataKey[] {
  return [...new Set([...SHELL_KEYS, ...(TAB_KEYS[tab] ?? [])])]
}

const FAST_MS = 5_000
const DEFAULT_MS = 15_000
const SLOW_MS = 30_000

/**
 * Minimum gap between server-pushed refreshes of a key. The server pushes health and index
 * health every 2 s; the health bar keeps a 5 s beat, heavier panels 15 s, and data that
 * changes rarely 30 s. The user's own actions are not held to this.
 */
export function minRefreshMs(key: DataKey): number {
  switch (key) {
    case 'health':
    case 'recent':
      return FAST_MS
    case 'settings':
    case 'projects':
    case 'mcpTier':
    case 'timeseries':
    case 'tools':
    case 'symbolKinds':
    case 'languageStats':
    case 'topImports':
    case 'hostUsage':
      return SLOW_MS
    default:
      return DEFAULT_MS
  }
}
