import { Box, Card, CardContent, Chip, Typography, useTheme } from '@mui/material'
import WarningAmberIcon from '@mui/icons-material/WarningAmber'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import type { AnalyticsData, AnalyticsTool } from '../../api/types'
import { analyticsColors, formatDuration, formatDurationTick } from '../../lib/analytics'

const TOP_TOOLS = 10
const ROW_HEIGHT = 30

/** Where the time goes: total time per tool, with tools whose slowest 5% is over the threshold called out. */
export function SlowToolFinder({ data, onSelect }: { data: AnalyticsData; onSelect: (tool: string) => void }) {
  const theme = useTheme()
  const tickStyle = { fill: theme.palette.text.secondary, fontSize: 12 }
  const top = data.tools.slice(0, TOP_TOOLS)
  const slow = data.tools.filter((t) => t.slow)
  const threshold = formatDuration(data.slow_threshold_ms).replace('.0', '')
  const byName = new Map(data.tools.map((t) => [t.tool_name, t]))

  return (
    <Card variant="outlined">
      <CardContent>
        <Typography variant="subtitle2">Slow-tool finder</Typography>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
          Total time per tool (calls × average). Select a tool for its latency spread and slowest recent calls.
        </Typography>
        {top.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No calls in this range
          </Typography>
        ) : (
          <>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap', mb: 1 }}>
              {slow.length === 0 ? (
                <Typography variant="body2" color="text.secondary">
                  No tool's slowest 5% of calls takes {threshold} or more.
                </Typography>
              ) : (
                <>
                  <Typography variant="body2">
                    {slow.length === 1 ? '1 tool has' : `${slow.length} tools have`} a slowest 5% of {threshold} or more:
                  </Typography>
                  {slow.map((t) => (
                    <Chip
                      key={t.tool_name}
                      size="small"
                      variant="outlined"
                      color="warning"
                      icon={<WarningAmberIcon />}
                      label={`${t.tool_name} · ${formatDuration(t.p95_ms)}`}
                      onClick={() => onSelect(t.tool_name)}
                    />
                  ))}
                </>
              )}
            </Box>
            <Box sx={{ height: top.length * ROW_HEIGHT + 28 }} role="img" aria-label="Bar chart of total time per tool, largest first">
              <ResponsiveContainer>
                <BarChart data={top} layout="vertical" margin={{ top: 0, right: 64, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke={theme.palette.divider} horizontal={false} />
                  <XAxis type="number" tick={{ ...tickStyle, fontSize: 11 }} tickLine={false} axisLine={false} tickFormatter={formatDurationTick} />
                  <YAxis type="category" dataKey="tool_name" width={170} tick={tickStyle} tickLine={false} axisLine={{ stroke: theme.palette.divider }} interval={0} />
                  <Tooltip
                    cursor={{ fill: theme.palette.action.hover }}
                    isAnimationActive={false}
                    content={({ active, label }) => {
                      const t = active && typeof label === 'string' ? byName.get(label) : undefined
                      if (!t) return null
                      return (
                        <Box sx={{ bgcolor: 'background.paper', border: `1px solid ${theme.palette.divider}`, borderRadius: 1, px: 1.25, py: 0.75 }}>
                          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                            {t.tool_name}
                            {t.slow ? ' · slow' : ''}
                          </Typography>
                          <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums' }}>
                            {formatDuration(t.total_ms)} total · {t.calls.toLocaleString()} calls
                          </Typography>
                          <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums' }}>
                            {formatDuration(t.p50_ms)} typical · {formatDuration(t.p95_ms)} slowest 5%
                          </Typography>
                        </Box>
                      )
                    }}
                  />
                  <Bar dataKey="total_ms" radius={[0, 3, 3, 0]} maxBarSize={18} isAnimationActive={false} cursor="pointer" onClick={(entry) => onSelect((entry as unknown as AnalyticsTool).tool_name)}>
                    {top.map((t) => (
                      <Cell key={t.tool_name} fill={t.slow ? analyticsColors.slowTool : analyticsColors.tool} />
                    ))}
                    <LabelList dataKey="total_ms" position="right" formatter={(v: unknown) => formatDuration(Number(v))} fill={theme.palette.text.secondary} fontSize={11} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Box>
            <Typography variant="caption" color="text.secondary">
              <Box component="span" aria-hidden sx={{ display: 'inline-block', width: 10, height: 10, borderRadius: '2px', bgcolor: analyticsColors.slowTool, mr: 0.5, verticalAlign: 'middle' }} />
              slowest 5% of {threshold} or more
              <Box component="span" aria-hidden sx={{ display: 'inline-block', width: 10, height: 10, borderRadius: '2px', bgcolor: analyticsColors.tool, ml: 1.5, mr: 0.5, verticalAlign: 'middle' }} />
              other tools
              {data.tools.length > top.length ? ` · top ${top.length} of ${data.tools.length} tools; the table below lists all` : ''}
            </Typography>
          </>
        )}
      </CardContent>
    </Card>
  )
}
