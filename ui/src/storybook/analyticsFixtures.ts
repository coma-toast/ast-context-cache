import type { AnalyticsBucket, AnalyticsData, AnalyticsSlowCall, AnalyticsTool, AnalyticsTotals } from '../api/types'
import type { IndexChartsData } from '../components/analytics/IndexCharts'

const EDGES = [10, 100, 1_000, 10_000, 60_000]
const DAYS = 30
// Fixed so stories and tests do not change from day to day.
const LAST_DAY = new Date(2026, 11, 1)

const dayStart = (daysAgo: number) => new Date(LAST_DAY.getFullYear(), LAST_DAY.getMonth(), LAST_DAY.getDate() - daysAgo).toISOString()

const noCalls: AnalyticsTotals = { calls: 0, tokens_saved: 0, errors: 0, timeouts: 0, p50_ms: null, p95_ms: null }

function series(callsPerDay: number[]): AnalyticsBucket[] {
  return callsPerDay.map((calls, i) => {
    const start = dayStart(DAYS - 1 - i)
    if (calls === 0) return { start, ...noCalls }
    const late = i > 18
    return {
      start,
      calls,
      tokens_saved: calls * (380 + ((i * 37) % 200)),
      errors: (i * 3) % 5,
      timeouts: late ? (i * 5) % 7 : 0,
      p50_ms: 12 + ((i * 7) % 20),
      p95_ms: late ? 60_000 + ((i * 9173) % 90_000) : 1_800 + ((i * 613) % 4_000),
    }
  })
}

function sum(buckets: AnalyticsBucket[], p50: number | null, p95: number | null): AnalyticsTotals {
  return buckets.reduce<AnalyticsTotals>(
    (t, b) => ({ ...t, calls: t.calls + b.calls, tokens_saved: t.tokens_saved + b.tokens_saved, errors: t.errors + b.errors, timeouts: t.timeouts + b.timeouts }),
    { ...noCalls, p50_ms: p50, p95_ms: p95 },
  )
}

function tool(name: string, calls: number, p50: number, p95: number, max: number, histogram: number[], extra: Partial<AnalyticsTool> = {}): AnalyticsTool {
  const avg = (p50 * 3 + p95) / 4
  return {
    tool_name: name,
    calls,
    prev_calls: Math.round(calls * 0.8),
    avg_ms: avg,
    p50_ms: p50,
    p95_ms: p95,
    max_ms: max,
    total_ms: avg * calls,
    prev_total_ms: avg * calls * 0.7,
    errors: 0,
    timeouts: 0,
    tokens_saved: 0,
    slow: p95 >= 10_000,
    histogram,
    trend: Array.from({ length: DAYS }, (_, i) => (busyDays[i] ? Math.max(1, Math.round((calls / 20) * (0.5 + ((i * 7) % 10) / 10))) : 0)),
    ...extra,
  }
}

const busyDays = [120, 210, 180, 90, 0, 0, 0, 0, 0, 0, 160, 240, 200, 0, 0, 310, 280, 0, 150, 220, 0, 90, 260, 330, 300, 180, 240, 210, 0, 410]
const busySeries = series(busyDays)

/** A month with gaps, three slow tools, and errors that grow late in the range. */
export const fixtureAnalytics: AnalyticsData = {
  range: '30d',
  bucket_unit: 'day',
  generated_at: new Date(2026, 11, 1, 14, 20).toISOString(),
  slow_threshold_ms: 10_000,
  histogram_edges_ms: EDGES,
  totals: sum(busySeries, 18, 74_000),
  previous: { calls: 3_900, tokens_saved: 1_650_000, errors: 21, timeouts: 4, p50_ms: 16, p95_ms: 3_100 },
  series: busySeries,
  tools: [
    tool('search_semantic', 420, 9_800, 238_902, 611_000, [0, 4, 60, 150, 96, 110], { timeouts: 31, errors: 6, tokens_saved: 610_000 }),
    tool('diff_impact', 180, 4_100, 97_571, 240_000, [0, 2, 30, 82, 40, 26], { timeouts: 9 }),
    tool('get_context_capsule', 960, 310, 74_253, 190_000, [12, 240, 420, 180, 70, 38], { timeouts: 12, errors: 14, tokens_saved: 1_240_000 }),
    tool('recall_memory', 254, 1_900, 9_200, 31_000, [4, 30, 80, 136, 4, 0]),
    tool('retrieve', 310, 420, 2_800, 9_400, [6, 70, 190, 44, 0, 0], { tokens_saved: 180_000 }),
    tool('get_file_context', 1_480, 6, 40, 900, [1_100, 360, 20, 0, 0, 0], { tokens_saved: 96_000 }),
    tool('store_memory', 80, 180, 900, 2_100, [0, 20, 56, 4, 0, 0], { errors: 4 }),
    tool('handoff', 232, 6, 22, 80, [200, 32, 0, 0, 0, 0]),
    tool('list_context', 222, 5, 14, 60, [210, 12, 0, 0, 0, 0]),
    tool('store_context', 144, 9, 40, 210, [80, 62, 2, 0, 0, 0]),
    tool('index_status', 96, 3, 9, 30, [96, 0, 0, 0, 0, 0]),
  ],
}

const sparseDays = busyDays.map((_, i) => (i === 3 ? 4 : i === 17 ? 1 : i === 29 ? 9 : 0))
const sparseSeries = series(sparseDays)

/** Three days of calls in a month: single points on the latency lines and mostly empty axes. */
export const fixtureAnalyticsSparse: AnalyticsData = {
  ...fixtureAnalytics,
  totals: sum(sparseSeries, 14, 2_400),
  previous: noCalls,
  series: sparseSeries,
  tools: [
    { ...tool('get_context_capsule', 9, 280, 2_400, 2_400, [0, 2, 5, 2, 0, 0], { tokens_saved: 4_200 }), prev_calls: 0, prev_total_ms: 0, trend: sparseDays.map((d, i) => (i === 29 ? d : 0)) },
    { ...tool('recall_memory', 5, 14, 60, 60, [1, 4, 0, 0, 0, 0]), prev_calls: 0, prev_total_ms: 0, trend: sparseDays.map((d, i) => (i === 3 ? d : i === 17 ? 1 : 0)) },
  ],
}

/** A fresh install: every bucket present, nothing in any of them. */
export const fixtureAnalyticsEmpty: AnalyticsData = {
  ...fixtureAnalytics,
  totals: noCalls,
  previous: noCalls,
  series: series(busyDays.map(() => 0)),
  tools: [],
}

export const fixtureSlowCalls: AnalyticsSlowCall[] = [
  { timestamp: new Date(2026, 11, 1, 11, 42).toISOString(), duration_ms: 611_000, project: '/home/demo/spaces/ai-billing/web', session_id: 'demo-1', error: 'context deadline exceeded', query: 'where are invoices rounded' },
  { timestamp: new Date(2026, 10, 30, 16, 3).toISOString(), duration_ms: 402_000, project: '/home/demo/work/billing', session_id: 'demo-2', error: '', query: 'retry policy for the payment webhook' },
  { timestamp: new Date(2026, 10, 28, 9, 15).toISOString(), duration_ms: 238_902, project: '/home/demo/git/web', session_id: 'demo-3', error: '', query: 'function that validates a session cookie' },
]

export const fixtureIndexCharts: IndexChartsData = {
  symbols: [
    { kind: 'function', count: 18_240 },
    { kind: 'method', count: 9_120 },
    { kind: 'type', count: 4_310 },
    { kind: 'const', count: 2_050 },
    { kind: 'class', count: 870 },
  ],
  languages: [
    { language: 'Go', symbols: 16_400 },
    { language: 'TypeScript', symbols: 9_800 },
    { language: 'TSX', symbols: 5_100 },
    { language: 'Python', symbols: 2_900 },
    { language: 'Bash', symbols: 390 },
  ],
  imports: [
    { target: 'react', count: 412 },
    { target: 'fmt', count: 388 },
    { target: 'context', count: 301 },
    { target: '@mui/material', count: 254 },
    { target: 'net/http', count: 170 },
  ],
}

export const fixtureIndexChartsEmpty: IndexChartsData = { symbols: [], languages: [], imports: [] }
