import type { CompactionResult, Removal } from '../api/types'

/** Why an index was removed, in the dashboard's words. Dormancy is "went dormant", never "pruned". */
const REASON_LABELS: Record<string, string> = {
  went_dormant: 'went dormant',
  deleted: 'deleted by a person',
  reset: 'reset',
  folder_missing: 'folder missing',
  prune: 'prune',
  space_root: 'space folder',
  other: 'removed',
}

const PHASE_LABELS: Record<string, string> = {
  stopping_watcher: 'Stopping watcher',
  waiting_for_maintenance: 'Waiting for database maintenance to finish',
  counting: 'Counting rows',
  removing_edges: 'Removing edges',
  removing_vectors: 'Removing vectors',
  removing_files: 'Removing file records',
  removing_summaries: 'Removing summaries',
  removing_pending_embeds: 'Removing pending embeds',
  removing_symbols: 'Removing symbols',
  rebuilding_search_index: 'Rebuilding search index',
  committing: 'Saving the changes',
  removing_notes_and_memory: 'Removing notes, memory and handoffs',
  waiting_to_compact: 'Waiting for queued removals before reclaiming disk space',
  compacting: 'Reclaiming disk space',
}

/** Phases that come after the rows are gone: the row count is final, so no bar. */
const AFTER_ROWS = new Set(['rebuilding_search_index', 'committing', 'removing_notes_and_memory', 'waiting_to_compact', 'compacting'])

export const reasonLabel = (reason: string) => REASON_LABELS[reason] ?? reason.replace(/_/g, ' ')

export const phaseLabel = (phase?: string) => (phase ? (PHASE_LABELS[phase] ?? phase.replace(/_/g, ' ')) : 'Working')

const count = (n: number) => n.toLocaleString('en-US')

/** "8s", "1m 05s", "1h 02m". */
export const formatDuration = (ms?: number): string => {
  const s = Math.max(0, Math.round((ms ?? 0) / 1000))
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, '0')}s`
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`
}

/** "project 2 of 5" for a removal queued by a sweep with others, else ''. */
export const batchLabel = (r: Removal) => (r.batch_size && r.batch_size > 1 ? `project ${r.batch_index} of ${r.batch_size}` : '')

/**
 * Share of rows removed, 0 to 100, or null when there is no true measure: the removal is
 * queued, the rows are not counted yet, or it has moved on to a step with no row count.
 */
export const removalPercent = (r: Removal): number | null => {
  if (r.state !== 'running' || !r.rows_total || AFTER_ROWS.has(r.phase ?? '')) return null
  return Math.min(100, Math.round((r.rows_removed / r.rows_total) * 100))
}

/** One line saying where a queued or running removal is. Counts and elapsed time, never a guess. */
export const removalProgressText = (r: Removal): string => {
  if (r.state === 'queued') {
    const ahead = (r.queue_position ?? 1) - 1
    return ahead > 0 ? `Queued · ${ahead} ahead of it` : 'Queued · next'
  }
  const rows = AFTER_ROWS.has(r.phase ?? '')
    ? `${count(r.rows_removed)} rows removed`
    : r.rows_total
      ? `${count(r.rows_removed)} of ${count(r.rows_total)} rows`
      : ''
  return [phaseLabel(r.phase), rows, formatDuration(r.elapsed_ms)].filter(Boolean).join(' · ')
}

const UNITS = ['B', 'KB', 'MB', 'GB', 'TB']

export const bytes = (n: number): string => {
  let v = n
  let u = 0
  while (v >= 1024 && u < UNITS.length - 1) {
    v /= 1024
    u++
  }
  return `${u === 0 || v >= 100 ? Math.round(v) : v.toFixed(1)} ${UNITS[u]}`
}

/**
 * Space a finished removal freed. "on disk" after a compaction; otherwise "for reuse": free
 * pages inside the database that later indexing fills, returned to the disk by the next prune.
 */
export const bytesFreedLabel = (r: Removal): string => {
  if (r.bytes_freed == null) return '—'
  return `${bytes(r.bytes_freed)} ${r.bytes_kind === 'disk' ? 'on disk' : 'for reuse'}`
}

const clock = (iso: string) => new Date(iso).toLocaleTimeString()

/**
 * What a compaction did: the database files' size before and after, or why it failed and when
 * it will be tried again. A pass that worked without shrinking anything says so.
 */
export const compactionLabel = (c: CompactionResult): string => {
  if (c.error) {
    const retry = c.retry_at ? `retrying at ${clock(c.retry_at)}` : 'the daily compaction will try again'
    return `Compaction failed (${c.error}); ${retry}`
  }
  if (c.after_bytes < c.before_bytes) return `Database files ${bytes(c.before_bytes)} → ${bytes(c.after_bytes)}`
  if (c.checkpoint_pending) return 'Compacted; the file on disk shrinks once the WAL checkpoint gets through (readers were busy)'
  return `Compaction ran; database files unchanged at ${bytes(c.after_bytes)}`
}

/** What a removal takes, for the reason column: a full delete says so. */
export const scopeNote = (r: Removal) => (r.scope === 'everything' ? 'index, notes, memory and handoffs' : 'index only')
