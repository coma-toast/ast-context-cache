import { useMemo, useState } from 'react'
import { Box, Card, Chip, Table, TableBody, TableCell, TableHead, TableRow, TableSortLabel, Typography } from '@mui/material'

import { formatNum } from '../../api/client'
import type { AnalyticsData, AnalyticsTool } from '../../api/types'
import { analyticsColors, describeChange, formatDuration, perBucket, previousLabel } from '../../lib/analytics'

type SortKey = 'tool_name' | 'calls' | 'p50_ms' | 'p95_ms' | 'total_ms' | 'errors' | 'timeouts' | 'tokens_saved'

const COLUMNS: { key: SortKey; label: string; wide?: boolean }[] = [
  { key: 'calls', label: 'Calls' },
  { key: 'p50_ms', label: 'Typical' },
  { key: 'p95_ms', label: 'Slowest 5%' },
  { key: 'total_ms', label: 'Total time' },
  { key: 'errors', label: 'Errors', wide: true },
  { key: 'timeouts', label: 'Timeouts', wide: true },
  { key: 'tokens_saved', label: 'Tokens saved', wide: true },
]

const wideOnly = { display: { xs: 'none', md: 'table-cell' } }

/** Calls per bucket as a row of small bars; an empty bucket leaves a gap. */
function Sparkline({ values, label }: { values: number[]; label: string }) {
  const width = 72
  const height = 20
  const max = Math.max(1, ...values)
  const step = width / Math.max(1, values.length)
  return (
    <svg width={width} height={height} role="img" aria-label={label} style={{ display: 'block' }}>
      {values.map((v, i) => {
        const h = v === 0 ? 0 : Math.max(2, (v / max) * height)
        return <rect key={i} x={i * step} y={height - h} width={Math.max(1, step - 1)} height={h} fill={analyticsColors.calls} />
      })}
    </svg>
  )
}

/** Every tool called in the range, sortable, with its trend. Selecting a row opens the tool's detail. */
export function ToolTable({ data, onSelect }: { data: AnalyticsData; onSelect: (tool: string) => void }) {
  const [sort, setSort] = useState<{ key: SortKey; dir: 'asc' | 'desc' }>({ key: 'total_ms', dir: 'desc' })
  const rows = useMemo(() => {
    const sign = sort.dir === 'asc' ? 1 : -1
    return [...data.tools].sort((a, b) => {
      const x = a[sort.key]
      const y = b[sort.key]
      const cmp = typeof x === 'string' ? x.localeCompare(y as string) : (x as number) - (y as number)
      return cmp === 0 ? a.tool_name.localeCompare(b.tool_name) : cmp * sign
    })
  }, [data.tools, sort])
  const sortBy = (key: SortKey) => setSort((s) => (s.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: key === 'tool_name' ? 'asc' : 'desc' }))
  const cell = (t: AnalyticsTool, key: SortKey) => {
    switch (key) {
      case 'calls':
        return t.calls.toLocaleString()
      case 'p50_ms':
      case 'p95_ms':
      case 'total_ms':
        return formatDuration(t[key])
      case 'tokens_saved':
        return formatNum(t.tokens_saved)
      default:
        return (t[key] as number).toLocaleString()
    }
  }
  const header = (key: SortKey, label: string, align: 'left' | 'right', sx?: object) => (
    <TableCell key={key} align={align} sortDirection={sort.key === key ? sort.dir : false} sx={{ whiteSpace: 'nowrap', ...sx }}>
      <TableSortLabel active={sort.key === key} direction={sort.key === key ? sort.dir : 'desc'} onClick={() => sortBy(key)}>
        {label}
      </TableSortLabel>
    </TableCell>
  )

  return (
    <Card variant="outlined" sx={{ overflowX: 'auto' }}>
      <Table size="small" stickyHeader aria-label="Tool performance" sx={{ '& .MuiTableCell-root': { px: 1.25 } }}>
        <TableHead>
          <TableRow>
            {header('tool_name', 'Tool', 'left')}
            {COLUMNS.slice(0, 1).map((c) => header(c.key, c.label, 'right'))}
            <TableCell align="right" sx={{ ...wideOnly, whiteSpace: 'nowrap' }} title={`Calls compared with the ${previousLabel(data.range)}`}>
              Change
            </TableCell>
            {COLUMNS.slice(1).map((c) => header(c.key, c.label, 'right', c.wide ? wideOnly : undefined))}
            <TableCell sx={{ ...wideOnly, whiteSpace: 'nowrap' }}>Calls {perBucket(data.bucket_unit)}</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.length === 0 && (
            <TableRow>
              <TableCell colSpan={COLUMNS.length + 3}>
                <Typography color="text.secondary">No calls in this range</Typography>
              </TableCell>
            </TableRow>
          )}
          {rows.map((t) => {
            const change = describeChange(t.calls, t.prev_calls)
            return (
              <TableRow
                key={t.tool_name}
                hover
                tabIndex={0}
                sx={{ cursor: 'pointer' }}
                onClick={() => onSelect(t.tool_name)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    onSelect(t.tool_name)
                  }
                }}
              >
                <TableCell>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    {t.tool_name}
                    {t.slow && <Chip size="small" variant="outlined" color="warning" label="Slow" sx={{ height: 18, fontSize: 11 }} />}
                  </Box>
                </TableCell>
                <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums' }}>
                  {cell(t, 'calls')}
                </TableCell>
                <TableCell align="right" sx={{ ...wideOnly, color: 'text.secondary', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                  {change.text}
                </TableCell>
                {COLUMNS.slice(1).map((c) => (
                  <TableCell key={c.key} align="right" sx={{ ...(c.wide ? wideOnly : {}), fontVariantNumeric: 'tabular-nums' }}>
                    {cell(t, c.key)}
                  </TableCell>
                ))}
                <TableCell sx={wideOnly}>
                  <Sparkline values={t.trend} label={`${t.tool_name} calls ${perBucket(data.bucket_unit)}`} />
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </Card>
  )
}
