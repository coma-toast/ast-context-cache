import { useEffect, useState } from 'react'
import { Alert, Box, Chip, Drawer, IconButton, Table, TableBody, TableCell, TableHead, TableRow, Typography, useTheme } from '@mui/material'
import CloseIcon from '@mui/icons-material/Close'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, XAxis, YAxis } from 'recharts'

import type { AnalyticsData, AnalyticsSlowCall, AnalyticsTool } from '../../api/types'
import { ANALYTICS_RANGES, analyticsColors, bucketTitle, formatDuration, histogramLabels, projectName } from '../../lib/analytics'

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Box>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
        {label}
      </Typography>
      <Typography variant="body1" sx={{ fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
        {value}
      </Typography>
    </Box>
  )
}

/** One tool's latency spread and its slowest recent calls. */
export function ToolDetailDrawer({
  data,
  tool,
  loadSlowest,
  onClose,
}: {
  data: AnalyticsData
  tool: AnalyticsTool | null
  loadSlowest: (tool: string) => Promise<AnalyticsSlowCall[]>
  onClose: () => void
}) {
  const theme = useTheme()
  const [calls, setCalls] = useState<AnalyticsSlowCall[] | null>(null)
  const [error, setError] = useState('')
  const name = tool?.tool_name ?? ''

  useEffect(() => {
    setCalls(null)
    setError('')
    if (!name) return
    let stale = false
    loadSlowest(name)
      .then((rows) => {
        if (!stale) setCalls(rows)
      })
      .catch((e) => {
        if (!stale) setError(e instanceof Error ? e.message : String(e))
      })
    return () => {
      stale = true
    }
  }, [name, loadSlowest])

  const labels = histogramLabels(data.histogram_edges_ms)
  const spread = tool ? tool.histogram.map((count, i) => ({ bin: labels[i] ?? String(i), count })) : []
  const rangeLabel = ANALYTICS_RANGES.find((r) => r.id === data.range)?.label ?? data.range
  const tickStyle = { fill: theme.palette.text.secondary, fontSize: 11 }

  return (
    <Drawer anchor="right" open={!!tool} onClose={onClose} slotProps={{ paper: { sx: { width: { xs: '100%', sm: 520 }, p: 2.5, boxSizing: 'border-box' } } }}>
      {tool && (
        <Box>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 0.5 }}>
            <Typography variant="h6" sx={{ fontWeight: 600, flex: 1, minWidth: 0, overflowWrap: 'anywhere' }}>
              {tool.tool_name}
            </Typography>
            {tool.slow && <Chip size="small" variant="outlined" color="warning" label="Slow" />}
            <IconButton onClick={onClose} aria-label="Close tool detail" size="small">
              <CloseIcon fontSize="small" />
            </IconButton>
          </Box>
          <Typography variant="caption" color="text.secondary">
            Last {rangeLabel}
          </Typography>
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 1.5, my: 2 }}>
            <Stat label="Calls" value={tool.calls.toLocaleString()} />
            <Stat label="Typical" value={formatDuration(tool.p50_ms)} />
            <Stat label="Slowest 5%" value={formatDuration(tool.p95_ms)} />
            <Stat label="Slowest call" value={formatDuration(tool.max_ms)} />
            <Stat label="Errors" value={tool.errors.toLocaleString()} />
            <Stat label="Timeouts" value={tool.timeouts.toLocaleString()} />
          </Box>

          <Typography variant="subtitle2">Latency spread</Typography>
          <Typography variant="caption" color="text.secondary">
            Calls by how long they took
          </Typography>
          <Box sx={{ height: spread.length * 28 + 12, mt: 0.5, mb: 2 }} role="img" aria-label={`Bar chart of ${tool.tool_name} calls by duration`}>
            <ResponsiveContainer>
              <BarChart data={spread} layout="vertical" margin={{ top: 0, right: 48, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={theme.palette.divider} horizontal={false} />
                <XAxis type="number" hide allowDecimals={false} />
                <YAxis type="category" dataKey="bin" width={128} tick={tickStyle} tickLine={false} axisLine={{ stroke: theme.palette.divider }} interval={0} />
                <Bar dataKey="count" fill={analyticsColors.calls} radius={[0, 3, 3, 0]} maxBarSize={16} isAnimationActive={false}>
                  <LabelList dataKey="count" position="right" formatter={(v: unknown) => Number(v).toLocaleString()} fill={theme.palette.text.secondary} fontSize={11} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </Box>

          <Typography variant="subtitle2" gutterBottom>
            Slowest recent calls
          </Typography>
          {error ? (
            <Alert severity="warning">Couldn't load the slowest calls. {error}</Alert>
          ) : !calls ? (
            <Typography variant="body2" color="text.secondary">
              Loading…
            </Typography>
          ) : calls.length === 0 ? (
            <Typography variant="body2" color="text.secondary">
              No calls in this range
            </Typography>
          ) : (
            <Table size="small" aria-label={`Slowest recent ${tool.tool_name} calls`}>
              <TableHead>
                <TableRow>
                  <TableCell>When</TableCell>
                  <TableCell align="right">Took</TableCell>
                  <TableCell>Project and query</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {calls.map((c, i) => (
                  <TableRow key={`${c.timestamp}-${i}`}>
                    <TableCell sx={{ whiteSpace: 'nowrap', verticalAlign: 'top' }}>{bucketTitle(c.timestamp, 'hour')}</TableCell>
                    <TableCell align="right" sx={{ whiteSpace: 'nowrap', verticalAlign: 'top', fontVariantNumeric: 'tabular-nums' }}>
                      {formatDuration(c.duration_ms)}
                    </TableCell>
                    <TableCell sx={{ overflowWrap: 'anywhere' }}>
                      <Typography variant="body2" title={c.project}>
                        {c.project ? projectName(c.project) : 'No project'}
                      </Typography>
                      {c.query && (
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                          {c.query}
                        </Typography>
                      )}
                      {c.error && (
                        <Typography variant="caption" color="error" sx={{ display: 'block' }}>
                          Error: {c.error.slice(0, 200)}
                        </Typography>
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </Box>
      )}
    </Drawer>
  )
}
