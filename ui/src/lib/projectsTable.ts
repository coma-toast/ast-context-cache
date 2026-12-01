import type { Project, RetentionStatus } from '../api/types'

export type ProjectSortKey = 'name' | 'symbols' | 'files' | 'queries' | 'retention' | 'last'
export type SortDir = 'asc' | 'desc'

/** One line of the Settings Projects table. */
export interface ProjectRow {
  project: Project
  label: string
  /** Nothing indexed and never queried: listed last. */
  empty: boolean
  hasNote: boolean
  excludes: string[]
  /** Retention and last activity from /api/retention; undefined until it loads or when it has no row. */
  retention?: RetentionStatus
}

export const buildProjectRows = (
  projects: Project[],
  excludes: Record<string, string[]> | null | undefined,
  retention: RetentionStatus[],
): ProjectRow[] => {
  const byPath = new Map(retention.map((r) => [r.project_path, r]))
  return projects.map((project) => ({
    project,
    label: project.Label || project.Name || project.Path,
    empty: project.SymbolCount === 0 && project.FileCount === 0 && project.QueryCount === 0,
    hasNote: !!project.PinnedNote?.trim(),
    excludes: excludes?.[project.Path] ?? [],
    retention: byPath.get(project.Path),
  }))
}

export const filterProjectRows = (rows: ProjectRow[], query: string): ProjectRow[] => {
  const q = query.trim().toLowerCase()
  if (!q) return rows
  return rows.filter((r) => r.label.toLowerCase().includes(q) || r.project.Path.toLowerCase().includes(q))
}

/** Retention as days for sorting: "never" sorts as the longest, unknown as the shortest. */
const retentionDays = (r?: RetentionStatus): number => {
  if (!r) return -1
  if (r.retention === 'never') return Number.POSITIVE_INFINITY
  const n = Number(r.retention)
  return Number.isFinite(n) ? n : -1
}

const lastActive = (r?: RetentionStatus): number => (r?.last_activity ? Date.parse(r.last_activity) || 0 : 0)

const tier = (r: ProjectRow) => (r.project.Pinned ? 0 : r.empty ? 2 : 1)

/**
 * Sorts the table. Pinned projects always come first and empty ones last; the chosen column
 * orders the projects inside each of those groups, with the name breaking ties.
 */
export const sortProjectRows = (rows: ProjectRow[], key: ProjectSortKey, dir: SortDir): ProjectRow[] => {
  const sign = dir === 'asc' ? 1 : -1
  const byName = (a: ProjectRow, b: ProjectRow) => a.label.localeCompare(b.label, undefined, { sensitivity: 'base' }) || a.project.Path.localeCompare(b.project.Path)
  const value = (r: ProjectRow): number => {
    switch (key) {
      case 'symbols':
        return r.project.SymbolCount
      case 'files':
        return r.project.FileCount
      case 'queries':
        return r.project.QueryCount
      case 'retention':
        return retentionDays(r.retention)
      case 'last':
        return lastActive(r.retention)
      default:
        return 0
    }
  }
  return [...rows].sort((a, b) => {
    const t = tier(a) - tier(b)
    if (t !== 0) return t
    if (key === 'name') return sign * byName(a, b)
    const va = value(a)
    const vb = value(b)
    if (va !== vb) return va < vb ? -sign : sign
    return byName(a, b)
  })
}

/** "never" or "14 days", or a dash when retention is not known. */
export const formatRetention = (r?: RetentionStatus): string => {
  if (!r) return '—'
  if (r.retention === 'never') return 'never'
  return `${r.retention} ${r.retention === '1' ? 'day' : 'days'}`
}

/** "today", "yesterday", "5 days ago" or a date, or a dash when there is no activity on record. */
export const formatLastActive = (r: RetentionStatus | undefined, now: number): string => {
  const at = lastActive(r)
  if (!at) return '—'
  const days = Math.floor((now - at) / 86_400_000)
  const text = days <= 0 ? 'today' : days === 1 ? 'yesterday' : days < 60 ? `${days} days ago` : new Date(at).toLocaleDateString()
  return r?.last_activity_estimated ? `~${text}` : text
}
