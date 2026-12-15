export function pendingRingCap(pending: number, peak?: number): number {
  if (pending <= 0) return 1
  let cap = peak ?? pending
  if (cap < pending) cap = pending
  return cap < 1 ? 1 : cap
}

export function fillPct(used: number, cap: number): number {
  if (cap <= 0) return 0
  const p = (used / cap) * 100
  return p > 100 ? 100 : p
}

export function throughputPct(rate: number): number {
  const max = 80
  const p = (rate / max) * 100
  return p > 100 ? 100 : p
}

export function workerPillCount(total: number, visibleMax = 20): { dots: number; ellipsis: boolean } {
  if (total > visibleMax) return { dots: visibleMax - 1, ellipsis: true }
  return { dots: total, ellipsis: false }
}

/** Hover text for the embed queue's "queued" gauge. */
export const QUEUED_TOOLTIP =
  'Queued: files waiting in line to be embedded right now (Priority + Background lanes below). ' +
  'Workers take them in order; this drains on its own as long as workers are running.'

/** Hover text for the embed queue's "pending" gauge. */
export const PENDING_TOOLTIP =
  'Pending: files that could not be embedded yet and are parked for a retry: an embed failed, ' +
  'the embedder was down (with no aux catch-up to take over), DB maintenance paused the queue, or ' +
  'a sync check found indexed files with missing or stale vectors. They are re-queued automatically when the embedder is ' +
  'healthy; the ring is scaled to the peak since pending was last empty.'
