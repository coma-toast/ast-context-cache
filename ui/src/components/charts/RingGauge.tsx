import { Box, Tooltip, Typography } from '@mui/material'
import type { ReactNode } from 'react'
import { Gauge, gaugeClasses } from '@mui/x-charts/Gauge'
import { gaugeLevelFromPct } from '../../lib/statMeters'
import { chartColors } from '../../lib/chartColors'

const levelColor = {
  ok: chartColors.green,
  warn: chartColors.orange,
  critical: '#f85149',
} as const

export function RingGauge({
  value,
  max,
  caption,
  size = 88,
  tooltip,
}: {
  value: number
  max: number
  caption: string
  size?: number
  /** Hover explanation of what the gauge counts. */
  tooltip?: ReactNode
}) {
  const safeValue = Number.isFinite(value) ? value : 0
  const safeMax = Number.isFinite(max) && max > 0 ? max : 1
  const pct = Math.min(100, (safeValue / safeMax) * 100)
  const level = gaugeLevelFromPct(pct)
  const color = levelColor[level]
  const gauge = (
    <Box
      sx={{ position: 'relative', width: size, height: size, flexShrink: 0, cursor: tooltip ? 'help' : undefined }}
      tabIndex={tooltip ? 0 : undefined}
      aria-label={tooltip ? `${caption}: ${safeValue}` : undefined}
    >
      <Gauge
        width={size}
        height={size}
        value={pct}
        valueMax={100}
        startAngle={-110}
        endAngle={110}
        innerRadius="72%"
        outerRadius="100%"
        sx={{
          [`& .${gaugeClasses.referenceArc}`]: { fill: chartColors.track },
          [`& .${gaugeClasses.valueArc}`]: { fill: color },
          [`& .${gaugeClasses.valueText}`]: { display: 'none' },
        }}
      />
      <Box
        sx={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          pointerEvents: 'none',
          lineHeight: 1.1,
        }}
      >
        <Typography variant="body2" sx={{ fontWeight: 700, fontFamily: 'ui-monospace, monospace', fontSize: 15 }}>
          {safeValue}
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
          {caption}
        </Typography>
      </Box>
    </Box>
  )
  if (!tooltip) return gauge
  return (
    <Tooltip title={tooltip} arrow placement="top" enterDelay={200}>
      {gauge}
    </Tooltip>
  )
}
