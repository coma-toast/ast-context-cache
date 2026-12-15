import type { Stats } from '../api/types'

/** Notes stored, split by whether anything ever fetched them back. */
export interface FetchFunnel {
  stored: number
  fetched: number
  neverFetched: number
  /** fetched ÷ stored as a whole percentage; 0 with nothing stored. */
  fetchedPct: number
  neverFetchedPct: number
}

export function fetchFunnel(stats: Pick<Stats, 'VirtualNotesCount' | 'VirtualOrphanCount'>): FetchFunnel {
  const stored = Math.max(0, stats.VirtualNotesCount ?? 0)
  const neverFetched = Math.min(stored, Math.max(0, stats.VirtualOrphanCount ?? 0))
  const fetched = stored - neverFetched
  const pct = (n: number) => (stored > 0 ? Math.round((n / stored) * 100) : 0)
  return { stored, fetched, neverFetched, fetchedPct: pct(fetched), neverFetchedPct: pct(neverFetched) }
}

/** The cleanup views of the Virtual context card. */
export type CleanupView = 'orphans' | 'stale' | 'largest'

export const CLEANUP_VIEWS: { value: CleanupView; label: string; hint: string; empty: string }[] = [
  { value: 'orphans', label: 'Never fetched', hint: 'Notes stored but never fetched back, oldest first', empty: 'Every stored note has been fetched back at least once.' },
  { value: 'stale', label: 'Stale 30d+', hint: 'Notes nobody stored or fetched for 30 days, oldest first', empty: 'No note has gone 30 days unread.' },
  { value: 'largest', label: 'Largest', hint: 'The notes holding the most tokens', empty: 'No notes stored.' },
]

/** List query for a cleanup view. */
export function cleanupQuery(view: CleanupView): { filter?: 'orphans' | 'stale'; sort: 'oldest' | 'largest' } {
  if (view === 'orphans') return { filter: 'orphans', sort: 'oldest' }
  if (view === 'stale') return { filter: 'stale', sort: 'oldest' }
  return { sort: 'largest' }
}

/** Parses a note time: SQLite's UTC "YYYY-MM-DD HH:MM:SS" or an ISO string. NaN when malformed. */
export function parseNoteTime(s?: string): number {
  if (!s) return NaN
  const iso = s.includes('T') ? s : `${s.replace(' ', 'T')}Z`
  return Date.parse(iso)
}

/** Short age ("45s", "12m", "3h", "2d"); "" when the time is missing or malformed. */
export function noteAge(s: string | undefined, now: number = Date.now()): string {
  const at = parseNoteTime(s)
  if (Number.isNaN(at)) return ''
  const sec = Math.max(0, Math.round((now - at) / 1000))
  if (sec < 60) return `${sec}s`
  if (sec < 3600) return `${Math.floor(sec / 60)}m`
  if (sec < 86400) return `${Math.floor(sec / 3600)}h`
  return `${Math.floor(sec / 86400)}d`
}
