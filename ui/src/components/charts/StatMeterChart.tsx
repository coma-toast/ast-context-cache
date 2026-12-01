import { Box, Stack, Tooltip, Typography } from '@mui/material'
import { meterBar, meterComparison, type MeterFill } from '../../lib/statMeters'
import { chartColors } from '../../lib/chartColors'

export interface MeterLabels {
  /** What the filled part is, e.g. "Today". */
  value: string
  /** What it is compared with, e.g. "30-day daily average". */
  reference: string
}

const DEFAULT_LABELS: MeterLabels = { value: 'Today', reference: '30-day daily average' }

/**
 * A single left-to-right bar: the value fills from the left in one colour over a grey track,
 * and a tick marks the reference when the value passes it. A legend names both parts and the
 * tooltip gives the comparison in words. Red is left for errors.
 */
export function StatMeterChart({ fill, labels = DEFAULT_LABELS, color = chartColors.accent }: { fill: MeterFill; labels?: MeterLabels; color?: string }) {
  const bar = meterBar(fill)
  const comparison = meterComparison(bar, labels.reference.toLowerCase())
  const summary = comparison ? `${labels.value}: ${comparison}` : `No ${labels.reference.toLowerCase()} yet`
  return (
    <Tooltip title={summary} placement="top" arrow>
      <Box role="img" aria-label={summary} data-testid="stat-meter">
        <Box sx={{ position: 'relative', height: 10, borderRadius: 1, overflow: 'hidden', bgcolor: chartColors.track, width: '100%' }}>
          <Box data-testid="stat-meter-fill" sx={{ width: `${bar.fillPct}%`, height: '100%', bgcolor: color, borderRadius: '0 4px 4px 0', transition: 'width 0.35s ease' }} />
          {bar.markerPct !== null && (
            <Box
              data-testid="stat-meter-marker"
              sx={{ position: 'absolute', top: 0, bottom: 0, left: `calc(${bar.markerPct}% - 1px)`, width: 2, bgcolor: 'background.paper', boxShadow: `0 0 0 1px ${chartColors.markerInk}` }}
            />
          )}
        </Box>
        <Stack direction="row" spacing={1.5} sx={{ mt: 0.5, alignItems: 'center', minWidth: 0 }}>
          <LegendItem swatch={<Box sx={{ width: 8, height: 8, borderRadius: 0.5, bgcolor: color, flexShrink: 0 }} />} label={labels.value} />
          <LegendItem
            swatch={
              bar.markerPct !== null ? (
                <Box sx={{ width: 2, height: 10, bgcolor: chartColors.markerInk, flexShrink: 0 }} />
              ) : (
                <Box sx={{ width: 8, height: 8, borderRadius: 0.5, bgcolor: chartColors.track, border: `1px solid ${chartColors.grid}`, flexShrink: 0 }} />
              )
            }
            label={labels.reference}
          />
        </Stack>
      </Box>
    </Tooltip>
  )
}

function LegendItem({ swatch, label }: { swatch: React.ReactNode; label: string }) {
  return (
    <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center', minWidth: 0 }}>
      {swatch}
      <Typography variant="caption" color="text.secondary" noWrap sx={{ fontSize: 10.5, lineHeight: 1.2 }}>
        {label}
      </Typography>
    </Stack>
  )
}
