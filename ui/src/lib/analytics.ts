import type { AnalyticsBucketUnit, AnalyticsRangeId } from '../api/types'

/** The ranges the Analytics tab offers, shortest first. */
export const ANALYTICS_RANGES: { id: AnalyticsRangeId; label: string; previous: string }[] = [
  { id: '1h', label: '1 hour', previous: 'previous hour' },
  { id: '24h', label: '24 hours', previous: 'previous 24 hours' },
  { id: '7d', label: '7 days', previous: 'previous 7 days' },
  { id: '30d', label: '30 days', previous: 'previous 30 days' },
]

export const DEFAULT_ANALYTICS_RANGE: AnalyticsRangeId = '30d'

/** Series colours, validated as pairs on the dashboard's dark surface (dataviz validator). */
export const analyticsColors = {
  calls: '#3987e5',
  typical: '#3987e5',
  slowest: '#d95926',
  tokens: '#199e70',
  errors: '#e66767',
  timeouts: '#9085e9',
  slowTool: '#d95926',
  tool: '#3987e5',
} as const

export function parseAnalyticsRange(raw: string | null | undefined): AnalyticsRangeId {
  return ANALYTICS_RANGES.some((r) => r.id === raw) ? (raw as AnalyticsRangeId) : DEFAULT_ANALYTICS_RANGE
}

export function previousLabel(range: AnalyticsRangeId): string {
  return ANALYTICS_RANGES.find((r) => r.id === range)?.previous ?? 'previous period'
}

/** What one bar covers, for chart titles: "per day", "per hour", "per 5 min". */
export function perBucket(unit: AnalyticsBucketUnit): string {
  return unit === 'day' ? 'per day' : unit === 'hour' ? 'per hour' : 'per 5 min'
}

/** A duration in the largest unit that keeps it readable: 0.4 ms, 12 ms, 1.2 s, 4.0 min, 1.3 h. */
export function formatDuration(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return '–'
  if (ms < 1) return ms <= 0 ? '0 ms' : `${ms.toFixed(1)} ms`
  if (ms < 1_000) return `${Math.round(ms)} ms`
  if (ms < 60_000) return `${(ms / 1_000).toFixed(1)} s`
  if (ms < 3_600_000) return `${(ms / 60_000).toFixed(1)} min`
  return `${(ms / 3_600_000).toFixed(1)} h`
}

const two = (n: number) => String(n).padStart(2, '0')
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']

/** Short axis label for a bucket: "Nov 4" for a day, "14:00" for an hour or five minutes. */
export function bucketLabel(start: string, unit: AnalyticsBucketUnit): string {
  const d = new Date(start)
  if (Number.isNaN(d.getTime())) return start
  if (unit === 'day') return `${MONTHS[d.getMonth()]} ${d.getDate()}`
  return `${two(d.getHours())}:${two(d.getMinutes())}`
}

/** Full label for a bucket, for tooltips: "Wed, Nov 4" or "Dec 1, 14:00". */
export function bucketTitle(start: string, unit: AnalyticsBucketUnit): string {
  const d = new Date(start)
  if (Number.isNaN(d.getTime())) return start
  const day = `${MONTHS[d.getMonth()]} ${d.getDate()}`
  if (unit === 'day') return `${DAYS[d.getDay()]}, ${day}`
  return `${day}, ${two(d.getHours())}:${two(d.getMinutes())}`
}

/** Evenly spaced tick positions for n buckets, always including the newest one. */
export function pickTicks(n: number, max = 7): number[] {
  if (n <= 0) return []
  if (n <= max) return Array.from({ length: n }, (_, i) => i)
  const step = Math.ceil(n / max)
  const out: number[] = []
  for (let i = n - 1; i >= 0; i -= step) out.unshift(i)
  return out
}

export interface Change {
  /** "▲ 12%", "▼ 8%", "no change", "new", or "" when both periods are empty. */
  text: string
  direction: 'up' | 'down' | 'flat' | 'new' | 'none'
}

/** How a value moved against the period before. */
export function describeChange(current: number | null | undefined, previous: number | null | undefined): Change {
  const cur = current ?? 0
  const prev = previous ?? 0
  if (cur === 0 && prev === 0) return { text: '', direction: 'none' }
  if (prev === 0) return { text: 'new', direction: 'new' }
  const pct = ((cur - prev) / prev) * 100
  if (Math.abs(pct) < 0.5) return { text: 'no change', direction: 'flat' }
  const shown = Math.abs(pct) >= 1000 ? `${Math.round(Math.abs(pct) / 100)}×` : `${Math.round(Math.abs(pct))}%`
  return pct > 0 ? { text: `▲ ${shown}`, direction: 'up' } : { text: `▼ ${shown}`, direction: 'down' }
}

/** Labels for the latency spread bins: one per edge, plus the open-ended last bin. */
export function histogramLabels(edgesMs: number[]): string[] {
  if (!edgesMs.length) return []
  const short = (ms: number) => formatDuration(ms).replace('.0', '')
  const out = [`under ${short(edgesMs[0])}`]
  for (let i = 1; i < edgesMs.length; i++) out.push(`${short(edgesMs[i - 1])} to ${short(edgesMs[i])}`)
  out.push(`${short(edgesMs[edgesMs.length - 1])} or more`)
  return out
}

/** A compact axis label for a duration: whole units, no decimals (10 ms, 100 s, 3 h). */
export function formatDurationTick(ms: number): string {
  if (ms < 1_000) return `${Math.round(ms)} ms`
  if (ms < 600_000) return `${Math.round(ms / 1_000)} s`
  if (ms < 7_200_000) return `${Math.round(ms / 60_000)} min`
  return `${Math.round(ms / 3_600_000)} h`
}

/** Powers of ten spanning the given positive values, for a log latency axis. */
export function logAxis(values: number[]): { domain: [number, number]; ticks: number[] } {
  const positive = values.filter((v) => Number.isFinite(v) && v > 0)
  if (!positive.length) return { domain: [1, 10], ticks: [1, 10] }
  const lo = Math.max(0, Math.floor(Math.log10(Math.max(1, Math.min(...positive)))))
  let hi = Math.ceil(Math.log10(Math.max(1, Math.max(...positive))))
  if (hi <= lo) hi = lo + 1
  const ticks: number[] = []
  for (let e = lo; e <= hi; e++) ticks.push(10 ** e)
  return { domain: [10 ** lo, 10 ** hi], ticks }
}

/** The last path segment of a project path, for compact tables. */
export function projectName(path: string): string {
  const parts = path.split('/').filter(Boolean)
  return parts[parts.length - 1] ?? path
}
