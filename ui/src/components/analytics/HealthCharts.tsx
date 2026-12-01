import type { ReactNode } from 'react'
import { Box, Card, CardContent, Typography, useTheme } from '@mui/material'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { formatNum } from '../../api/client'
import type { AnalyticsData } from '../../api/types'
import { analyticsColors, bucketLabel, bucketTitle, describeChange, formatDuration, formatDurationTick, logAxis, perBucket, pickTicks, previousLabel } from '../../lib/analytics'

const CHART_HEIGHT = 160
const compact = (v: number) => formatNum(v).replace('.0', '')
const BAR_RADIUS: [number, number, number, number] = [3, 3, 0, 0]
const MAX_BAR = 24

interface SeriesDef {
  key: string
  name: string
  color: string
  dashed?: boolean
  format: (v: number) => string
}

/** One row of the time axis; `start` is the unique x value. */
type Point = { start: string } & Record<string, number | string | null>

function Swatch({ color, line, dashed }: { color: string; line?: boolean; dashed?: boolean }) {
  return (
    <Box
      component="span"
      aria-hidden
      sx={{
        display: 'inline-block',
        width: line ? 14 : 10,
        height: line ? 0 : 10,
        borderRadius: line ? 0 : '2px',
        bgcolor: line ? 'transparent' : color,
        borderTop: line ? `2px ${dashed ? 'dashed' : 'solid'} ${color}` : 'none',
        verticalAlign: 'middle',
        mr: 0.5,
      }}
    />
  )
}

function HoverCard({ title, rows }: { title: string; rows: { def: SeriesDef; value: number | null }[] }) {
  const theme = useTheme()
  return (
    <Box sx={{ bgcolor: 'background.paper', border: `1px solid ${theme.palette.divider}`, borderRadius: 1, px: 1.25, py: 0.75 }}>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
        {title}
      </Typography>
      {rows.map(({ def, value }) => (
        <Typography key={def.key} variant="body2" sx={{ fontVariantNumeric: 'tabular-nums' }}>
          <Swatch color={def.color} line={def.dashed != null} dashed={def.dashed} />
          {def.name}: {value == null ? 'no calls' : def.format(value)}
        </Typography>
      ))}
    </Box>
  )
}

function ChartCard({
  title,
  headline,
  change,
  legend,
  empty,
  label,
  children,
}: {
  title: string
  headline: string
  change?: string
  legend?: SeriesDef[]
  empty: boolean
  label: string
  children: ReactNode
}) {
  return (
    <Card variant="outlined">
      <CardContent sx={{ pb: '12px !important' }}>
        <Typography variant="subtitle2">{title}</Typography>
        <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 1, flexWrap: 'wrap', minHeight: 28 }}>
          <Typography variant="h6" sx={{ fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
            {headline}
          </Typography>
          {change && (
            <Typography variant="caption" color="text.secondary">
              {change}
            </Typography>
          )}
        </Box>
        <Box sx={{ minHeight: 20 }}>
          {legend && (
            <Typography variant="caption" color="text.secondary">
              {legend.map((s) => (
                <Box component="span" key={s.key} sx={{ mr: 1.5 }}>
                  <Swatch color={s.color} line={s.dashed != null} dashed={s.dashed} />
                  {s.name}
                </Box>
              ))}
            </Typography>
          )}
        </Box>
        {empty ? (
          <Box sx={{ height: CHART_HEIGHT, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <Typography variant="body2" color="text.secondary">
              No calls in this range
            </Typography>
          </Box>
        ) : (
          <Box sx={{ height: CHART_HEIGHT }} role="img" aria-label={label}>
            {children}
          </Box>
        )}
      </CardContent>
    </Card>
  )
}

/** The four health graphs: calls, latency, tokens saved, and errors with timeouts. */
export function HealthCharts({ data }: { data: AnalyticsData }) {
  const theme = useTheme()
  const unit = data.bucket_unit
  const prev = previousLabel(data.range)
  const tickStyle = { fill: theme.palette.text.secondary, fontSize: 11, style: { whiteSpace: 'nowrap' as const } }
  const empty = data.totals.calls === 0

  const points: Point[] = data.series.map((b) => ({
    start: b.start,
    calls: b.calls,
    tokens_saved: b.tokens_saved,
    errors: b.errors,
    timeouts: b.timeouts,
    p50_ms: b.p50_ms,
    p95_ms: b.p95_ms,
    // A log axis has no zero, so sub-millisecond values sit on the 1 ms line.
    p50_plot: b.p50_ms == null ? null : Math.max(1, b.p50_ms),
    p95_plot: b.p95_ms == null ? null : Math.max(1, b.p95_ms),
  }))
  const ticks = pickTicks(points.length).map((i) => points[i].start)
  const byStart = new Map(points.map((p) => [p.start, p]))

  const xAxis = (
    <XAxis
      dataKey="start"
      ticks={ticks}
      interval={0}
      tickFormatter={(v: string) => bucketLabel(v, unit)}
      tick={tickStyle}
      tickLine={false}
      axisLine={{ stroke: theme.palette.divider }}
    />
  )
  const grid = <CartesianGrid stroke={theme.palette.divider} vertical={false} />
  const hover = (defs: SeriesDef[], valueKey: (d: SeriesDef) => string = (d) => d.key) => (
    <Tooltip
      cursor={{ fill: theme.palette.action.hover, stroke: theme.palette.divider }}
      isAnimationActive={false}
      content={({ active, label }) => {
        const p = active && typeof label === 'string' ? byStart.get(label) : undefined
        if (!p) return null
        return <HoverCard title={bucketTitle(p.start, unit)} rows={defs.map((def) => ({ def, value: p[valueKey(def)] as number | null }))} />
      }}
    />
  )
  const countAxis = (format: (v: number) => string) => (
    <YAxis tick={tickStyle} tickLine={false} axisLine={false} width={44} allowDecimals={false} tickFormatter={format} />
  )
  const vsPrev = (cur: number | null, before: number | null) => {
    const c = describeChange(cur, before)
    if (c.direction === 'none') return undefined
    return c.direction === 'new' ? `none in the ${prev}` : `${c.text} vs ${prev}`
  }

  const callsDef: SeriesDef = { key: 'calls', name: 'Calls', color: analyticsColors.calls, format: (v) => v.toLocaleString() }
  const tokensDef: SeriesDef = { key: 'tokens_saved', name: 'Tokens saved', color: analyticsColors.tokens, format: (v) => v.toLocaleString() }
  const latencyDefs: SeriesDef[] = [
    { key: 'p50_ms', name: 'Typical (median)', color: analyticsColors.typical, dashed: false, format: formatDuration },
    { key: 'p95_ms', name: 'Slowest 5%', color: analyticsColors.slowest, dashed: true, format: formatDuration },
  ]
  const failureDefs: SeriesDef[] = [
    { key: 'errors', name: 'Errors', color: analyticsColors.errors, format: (v) => v.toLocaleString() },
    { key: 'timeouts', name: 'Timeouts', color: analyticsColors.timeouts, format: (v) => v.toLocaleString() },
  ]
  const latency = logAxis(points.flatMap((p) => [p.p50_plot, p.p95_plot]).filter((v): v is number => typeof v === 'number'))
  const failures = data.totals.errors + data.totals.timeouts
  const margin = { top: 6, right: 20, bottom: 0, left: 0 }

  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: '1fr 1fr' }, gap: 2 }}>
      <ChartCard
        title={`Calls ${perBucket(unit)}`}
        headline={data.totals.calls.toLocaleString()}
        change={vsPrev(data.totals.calls, data.previous.calls)}
        empty={empty}
        label={`Bar chart of tool calls ${perBucket(unit)}`}
      >
        <ResponsiveContainer>
          <BarChart data={points} margin={margin}>
            {grid}
            {xAxis}
            {countAxis(compact)}
            {hover([callsDef])}
            <Bar dataKey="calls" fill={callsDef.color} radius={BAR_RADIUS} maxBarSize={MAX_BAR} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title="Latency"
        headline={empty ? '–' : `${formatDuration(data.totals.p50_ms)} typical · ${formatDuration(data.totals.p95_ms)} slowest 5%`}
        change={vsPrev(data.totals.p95_ms, data.previous.p95_ms)?.replace(' vs ', ' slowest 5% vs ')}
        legend={latencyDefs}
        empty={empty}
        label={`Line chart of typical and slowest 5% latency ${perBucket(unit)}, on a log scale`}
      >
        <ResponsiveContainer>
          <LineChart data={points} margin={margin}>
            {grid}
            {xAxis}
            <YAxis
              scale="log"
              domain={latency.domain}
              ticks={latency.ticks}
              allowDataOverflow
              tick={tickStyle}
              tickLine={false}
              axisLine={false}
              width={56}
              tickFormatter={formatDurationTick}
            />
            {hover(latencyDefs)}
            <Line dataKey="p50_plot" stroke={analyticsColors.typical} strokeWidth={2} dot={{ r: 2.5, fill: analyticsColors.typical, strokeWidth: 0 }} connectNulls={false} isAnimationActive={false} />
            <Line
              dataKey="p95_plot"
              stroke={analyticsColors.slowest}
              strokeWidth={2}
              strokeDasharray="5 3"
              dot={{ r: 2.5, fill: analyticsColors.slowest, strokeWidth: 0, strokeDasharray: '0' }}
              connectNulls={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title={`Tokens saved ${perBucket(unit)}`}
        headline={formatNum(data.totals.tokens_saved)}
        change={vsPrev(data.totals.tokens_saved, data.previous.tokens_saved)}
        empty={empty}
        label={`Bar chart of tokens saved ${perBucket(unit)}`}
      >
        <ResponsiveContainer>
          <BarChart data={points} margin={margin}>
            {grid}
            {xAxis}
            {countAxis(compact)}
            {hover([tokensDef])}
            <Bar dataKey="tokens_saved" fill={tokensDef.color} radius={BAR_RADIUS} maxBarSize={MAX_BAR} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title={`Errors and timeouts ${perBucket(unit)}`}
        headline={`${data.totals.errors.toLocaleString()} errors · ${data.totals.timeouts.toLocaleString()} timeouts`}
        change={vsPrev(failures, data.previous.errors + data.previous.timeouts)}
        legend={failureDefs}
        empty={empty}
        label={`Stacked bar chart of errors and timeouts ${perBucket(unit)}`}
      >
        <ResponsiveContainer>
          <BarChart data={points} margin={margin}>
            {grid}
            {xAxis}
            {countAxis(compact)}
            {hover(failureDefs)}
            <Bar dataKey="errors" stackId="failures" fill={analyticsColors.errors} maxBarSize={MAX_BAR} isAnimationActive={false} />
            <Bar dataKey="timeouts" stackId="failures" fill={analyticsColors.timeouts} radius={BAR_RADIUS} maxBarSize={MAX_BAR} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
    </Box>
  )
}
