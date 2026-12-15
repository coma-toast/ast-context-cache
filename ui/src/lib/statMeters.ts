export interface MeterFill {
  overlapPct: number
  dayOnlyPct: number
  avgOnlyPct: number
  gaugePct: number
}

export function meterFillSegments(day: number, avg: number): MeterFill {
  if (avg <= 0) return { overlapPct: 0, dayOnlyPct: 0, avgOnlyPct: 0, gaugePct: 0 }
  const max = Math.max(day, avg)
  const overlap = Math.min(day, avg)
  const dayOnly = Math.max(0, day - overlap)
  const avgOnly = Math.max(0, avg - overlap)
  return {
    overlapPct: (overlap / max) * 100,
    dayOnlyPct: (dayOnly / max) * 100,
    avgOnlyPct: (avgOnly / max) * 100,
    gaugePct: (day / avg) * 100,
  }
}

export function todayMeterFill(today: number, total30d: number): MeterFill {
  if (total30d <= 0) return { overlapPct: 0, dayOnlyPct: 0, avgOnlyPct: 0, gaugePct: 0 }
  return meterFillSegments(today, total30d / 30)
}

export interface MeterBar {
  /** Share of the track the value fills, from the left (0–100). */
  fillPct: number
  /** Where the reference sits on the track (0–100); null when it is the track's full width. */
  markerPct: number | null
  /** Value as a share of the reference, e.g. 250 for 2.5×; 0 when there is no reference. */
  ratioPct: number
}

/**
 * One bar that reads left to right: the value fills from the left over a neutral track. When the
 * value is under the reference the full track is the reference; when it is over, the track is
 * the value and a tick marks where the reference falls.
 */
export function meterBar(fill: MeterFill): MeterBar {
  const valuePct = fill.overlapPct + fill.dayOnlyPct
  const referencePct = fill.overlapPct + fill.avgOnlyPct
  return {
    fillPct: Math.min(100, Math.max(0, valuePct)),
    markerPct: fill.dayOnlyPct > 0 && referencePct > 0 ? Math.min(100, referencePct) : null,
    ratioPct: fill.gaugePct,
  }
}

/** "2.5× the 30-day daily average", "40% of …", or "" with nothing to compare against. */
export function meterComparison(bar: MeterBar, reference: string): string {
  if (bar.ratioPct <= 0) return ''
  if (bar.ratioPct >= 200) return `${(bar.ratioPct / 100).toFixed(1).replace(/\.0$/, '')}× the ${reference}`
  return `${Math.round(bar.ratioPct)}% of the ${reference}`
}

// compact renders 60.67 as "60.7k" and 12.0 as "12k".
const compact = (v: number, unit: string): string => `${v.toFixed(1).replace(/\.0$/, '')}${unit}`

export function fmtDailyAvg(total30d: number): string {
  if (total30d <= 0) return '0'
  const avg = total30d / 30
  if (avg >= 1_000_000) return compact(avg / 1_000_000, 'M')
  if (avg >= 1000) return compact(avg / 1000, 'k')
  if (avg >= 100) return String(Math.round(avg))
  if (avg === Math.floor(avg)) return String(Math.floor(avg))
  return avg.toFixed(1)
}

export function gaugeLevelFromPct(pct: number): 'ok' | 'warn' | 'critical' {
  if (pct >= 85) return 'critical'
  if (pct >= 60) return 'warn'
  return 'ok'
}
