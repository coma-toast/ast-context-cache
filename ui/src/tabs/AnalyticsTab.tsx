import { useCallback, useEffect, useRef, useState } from 'react'
import { Alert, Box, Button, LinearProgress, ToggleButton, ToggleButtonGroup, Typography } from '@mui/material'
import RefreshIcon from '@mui/icons-material/Refresh'

import { api } from '../api/client'
import type { AnalyticsData, AnalyticsRangeId, AnalyticsSlowCall } from '../api/types'
import { HealthCharts } from '../components/analytics/HealthCharts'
import { IndexCharts, type IndexChartsData } from '../components/analytics/IndexCharts'
import { SlowToolFinder } from '../components/analytics/SlowToolFinder'
import { ToolDetailDrawer } from '../components/analytics/ToolDetailDrawer'
import { ToolTable } from '../components/analytics/ToolTable'
import { ANALYTICS_RANGES, bucketTitle, parseAnalyticsRange } from '../lib/analytics'

/** How often the open tab re-reads its data. The server caches for up to a minute, so faster gains nothing. */
export const ANALYTICS_REFRESH_MS = 60_000

const EMPTY_INDEX: IndexChartsData = { symbols: null, languages: null, imports: null }

function SectionLabel({ children }: { children: string }) {
  return (
    <Typography variant="overline" color="text.secondary" component="h2" sx={{ display: 'block', mt: 3, mb: 1 }}>
      {children}
    </Typography>
  )
}

/** The Analytics page for data already loaded. */
export function AnalyticsView({
  data,
  index,
  range,
  loading,
  error,
  onRangeChange,
  onRefresh,
  loadSlowest,
}: {
  data: AnalyticsData | null
  index: IndexChartsData
  range: AnalyticsRangeId
  loading: boolean
  error: string
  onRangeChange: (range: AnalyticsRangeId) => void
  onRefresh: () => void
  loadSlowest: (tool: string) => Promise<AnalyticsSlowCall[]>
}) {
  const [selected, setSelected] = useState('')
  const tool = data?.tools.find((t) => t.tool_name === selected) ?? null

  return (
    <Box>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, flexWrap: 'wrap', mb: 1 }}>
        <ToggleButtonGroup size="small" value={range} exclusive onChange={(_, v) => v && onRangeChange(v)} aria-label="Time range">
          {ANALYTICS_RANGES.map((r) => (
            <ToggleButton key={r.id} value={r.id}>
              {r.label}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Box sx={{ flex: 1 }} />
        {data && (
          <Typography variant="caption" color="text.secondary">
            Updated {bucketTitle(data.generated_at, 'hour')}
          </Typography>
        )}
        <Button size="small" startIcon={<RefreshIcon />} onClick={onRefresh} disabled={loading}>
          Refresh
        </Button>
      </Box>
      <Box sx={{ height: 4, mb: 1 }}>{loading && <LinearProgress aria-label="Loading analytics" />}</Box>
      {error && (
        <Alert
          severity="warning"
          sx={{ mb: 2 }}
          action={
            <Button color="inherit" size="small" onClick={onRefresh}>
              Try again
            </Button>
          }
        >
          Couldn't load analytics{data ? '; showing the last result' : ''}. {error}
        </Alert>
      )}
      {!data ? (
        !error && (
          <Typography color="text.secondary" sx={{ py: 6, textAlign: 'center' }}>
            Loading analytics…
          </Typography>
        )
      ) : (
        <Box sx={{ opacity: loading && data.range !== range ? 0.5 : 1 }}>
          <HealthCharts data={data} />
          <Box sx={{ mt: 2 }}>
            <SlowToolFinder data={data} onSelect={setSelected} />
          </Box>
          <SectionLabel>Tool performance</SectionLabel>
          <ToolTable data={data} onSelect={setSelected} />
          <ToolDetailDrawer data={data} tool={tool} loadSlowest={loadSlowest} onClose={() => setSelected('')} />
        </Box>
      )}
      <SectionLabel>Index</SectionLabel>
      <IndexCharts {...index} />
    </Box>
  )
}

function rangeFromUrl(): AnalyticsRangeId {
  if (typeof window === 'undefined') return parseAnalyticsRange(null)
  return parseAnalyticsRange(new URLSearchParams(window.location.search).get('range'))
}

function writeRangeToUrl(range: AnalyticsRangeId) {
  if (typeof window === 'undefined') return
  const params = new URLSearchParams(window.location.search)
  params.set('range', range)
  window.history.replaceState(null, '', `${window.location.pathname}?${params.toString()}${window.location.hash}`)
}

/**
 * The Analytics tab. It loads only its own data, and only while it is mounted: once when
 * opened, when the range or project changes, on Refresh, and once a minute while the
 * browser tab is visible. A refresh is skipped while the last one is still open.
 */
export function AnalyticsTab({ projectId }: { projectId?: string }) {
  const [range, setRange] = useState<AnalyticsRangeId>(rangeFromUrl)
  const [data, setData] = useState<AnalyticsData | null>(null)
  const [index, setIndex] = useState<IndexChartsData>(EMPTY_INDEX)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const inFlight = useRef(false)
  // Bumped when the range or project changes, so a slower response for the old view is dropped.
  const view = useRef(0)

  const refresh = useCallback(() => {
    if (inFlight.current) return
    inFlight.current = true
    const forView = view.current
    setLoading(true)
    api
      .analytics(projectId, range)
      .then((d) => {
        if (forView !== view.current) return
        setData(d)
        setError('')
      })
      .catch((e) => {
        if (forView !== view.current) return
        setError(e instanceof Error ? e.message : String(e))
      })
      .finally(() => {
        if (forView !== view.current) return
        inFlight.current = false
        setLoading(false)
      })
  }, [projectId, range])

  useEffect(() => {
    view.current += 1
    inFlight.current = false
    refresh()
    const tick = () => {
      if (document.visibilityState === 'visible') refresh()
    }
    const id = window.setInterval(tick, ANALYTICS_REFRESH_MS)
    return () => window.clearInterval(id)
  }, [refresh])

  useEffect(() => {
    let stale = false
    setIndex(EMPTY_INDEX)
    const set = (patch: Partial<IndexChartsData>) => {
      if (!stale) setIndex((prev) => ({ ...prev, ...patch }))
    }
    // The index charts change slowly: load them once per project, never on the timer.
    api.symbolKinds(projectId).then((symbols) => set({ symbols }), () => set({ symbols: [] }))
    api.languageStats(projectId).then((languages) => set({ languages }), () => set({ languages: [] }))
    api.topImports(projectId).then((imports) => set({ imports }), () => set({ imports: [] }))
    return () => {
      stale = true
    }
  }, [projectId])

  const changeRange = useCallback((next: AnalyticsRangeId) => {
    setRange(next)
    writeRangeToUrl(next)
  }, [])
  const loadSlowest = useCallback((tool: string) => api.analyticsSlowest(projectId, range, tool), [projectId, range])

  return <AnalyticsView data={data} index={index} range={range} loading={loading} error={error} onRangeChange={changeRange} onRefresh={refresh} loadSlowest={loadSlowest} />
}
