import { Box, Card, CardContent, Typography, useTheme } from '@mui/material'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { analyticsColors } from '../../lib/analytics'

export interface IndexChartsData {
  symbols: { kind: string; count: number }[] | null
  languages: { language: string; count?: number; symbols?: number }[] | null
  imports: { target: string; count: number }[] | null
}

const TOP_IMPORTS = 15

/** What the index holds: symbols by kind, languages, and the most imported modules. */
export function IndexCharts({ symbols, languages, imports }: IndexChartsData) {
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: '1fr 1fr' }, gap: 2 }}>
      <CountCard title="Symbols by kind" data={symbols?.map((s) => ({ name: s.kind, count: s.count }))} />
      <CountCard title="Symbols by language" data={languages?.map((l) => ({ name: l.language, count: l.symbols ?? l.count ?? 0 }))} />
      <CountCard title="Top imports" data={imports?.slice(0, TOP_IMPORTS).map((i) => ({ name: i.target, count: i.count }))} />
    </Box>
  )
}

function CountCard({ title, data }: { title: string; data: { name: string; count: number }[] | undefined }) {
  const theme = useTheme()
  const tickStyle = { fill: theme.palette.text.secondary, fontSize: 10 }
  return (
    <Card variant="outlined">
      <CardContent>
        <Typography variant="subtitle2" gutterBottom>
          {title}
        </Typography>
        {!data ? (
          <Typography variant="body2" color="text.secondary">
            Loading…
          </Typography>
        ) : data.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            Nothing indexed yet
          </Typography>
        ) : (
          <Box sx={{ height: Math.max(120, data.length * 20 + 30) }} role="img" aria-label={`Bar chart: ${title}`}>
            <ResponsiveContainer>
              <BarChart data={data} layout="vertical" margin={{ left: 0, right: 12 }}>
                <XAxis type="number" tick={tickStyle} tickLine={false} axisLine={false} allowDecimals={false} />
                <YAxis type="category" dataKey="name" width={150} tick={tickStyle} tickLine={false} axisLine={{ stroke: theme.palette.divider }} interval={0} />
                <Tooltip
                  cursor={{ fill: theme.palette.action.hover }}
                  isAnimationActive={false}
                  contentStyle={{ background: theme.palette.background.paper, border: `1px solid ${theme.palette.divider}` }}
                  formatter={(v) => [Number(v).toLocaleString(), 'Count']}
                />
                <Bar dataKey="count" fill={analyticsColors.calls} radius={[0, 3, 3, 0]} maxBarSize={14} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </Box>
        )}
      </CardContent>
    </Card>
  )
}
