import { useEffect, useState } from 'react'
import { Card, CardContent, Chip, Stack, Typography } from '@mui/material'

interface OrderStat {
  entries?: number
  hits?: number
  acceptance_rate?: number
}

interface EngineStatsResponse {
  enabled: boolean
  connected: boolean
  mode?: string
  totals?: {
    entries?: number
    hits?: number
    accepted_tokens?: number
    proposed_tokens?: number
    saved_decode_steps?: number
    hit_rate?: number
  }
  repos?: Array<{
    repo_id?: string
    by_order?: Record<string, OrderStat>
  }>
}

export function DragonflyEngineCard() {
  const [stats, setStats] = useState<EngineStatsResponse | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch('/api/engine/stats')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: EngineStatsResponse | null) => {
        if (!cancelled && data) setStats(data)
      })
      .catch(() => {
        if (!cancelled) setStats({ enabled: false, connected: false })
      })
    return () => {
      cancelled = true
    }
  }, [])

  if (!stats || !stats.enabled) {
    return (
      <Card variant="outlined" sx={{ mb: 2 }}>
        <CardContent sx={{ py: 1.5, '&:last-child': { pb: 1.5 } }}>
          <Stack direction="row" spacing={1.5} alignItems="center" justifyContent="space-between">
            <Typography variant="subtitle2" fontWeight={600}>
              Dragonfly Engine
            </Typography>
            <Chip size="small" label="Standalone" variant="outlined" />
          </Stack>
        </CardContent>
      </Card>
    )
  }

  const hitRatePct = Math.round((stats.totals?.hit_rate ?? 0) * 100)
  const savedSteps = stats.totals?.saved_decode_steps ?? 0
  const byOrder = stats.repos?.[0]?.by_order ?? {}
  const orders = Object.keys(byOrder).sort((a, b) => Number(a) - Number(b))

  return (
    <Card variant="outlined" sx={{ mb: 2 }}>
      <CardContent>
        <Stack direction="row" spacing={1.5} alignItems="center" justifyContent="space-between" sx={{ mb: 1.5 }}>
          <Typography variant="subtitle1" fontWeight={600}>
            Dragonfly Engine
          </Typography>
          <Chip
            size="small"
            color={stats.connected ? 'success' : 'default'}
            label={stats.connected ? `Connected · ${stats.mode ?? 'dynamic'}` : 'Disconnected'}
          />
        </Stack>
        {stats.connected && (
          <Stack spacing={1.5}>
            <Stack direction="row" spacing={3} flexWrap="wrap">
              <div>
                <Typography variant="caption" color="text.secondary">
                  Speculative hit rate
                </Typography>
                <Typography variant="h6">{hitRatePct}%</Typography>
              </div>
              <div>
                <Typography variant="caption" color="text.secondary">
                  Saved decode steps
                </Typography>
                <Typography variant="h6">{savedSteps}</Typography>
              </div>
              <div>
                <Typography variant="caption" color="text.secondary">
                  N-gram entries
                </Typography>
                <Typography variant="h6">{stats.totals?.entries ?? 0}</Typography>
              </div>
            </Stack>
            {orders.length > 0 && (
              <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                {orders.map((ord) => {
                  const s = byOrder[ord]
                  const accPct = Math.round((s.acceptance_rate ?? 0) * 100)
                  return (
                    <Chip
                      key={ord}
                      size="small"
                      variant="outlined"
                      label={`${ord}-gram · ${s.entries ?? 0} (${accPct}%)`}
                    />
                  )
                })}
              </Stack>
            )}
          </Stack>
        )}
      </CardContent>
    </Card>
  )
}
