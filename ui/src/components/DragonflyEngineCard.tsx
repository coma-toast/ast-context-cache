import { useEffect, useState } from 'react'
import { Card, CardContent, Chip, Stack, Typography } from '@mui/material'

interface OrderStat {
  entries?: number
  hits?: number
  acceptance_rate?: number
  accept_rate?: number
  avg_accepted_length?: number
}

interface EngineStatsResponse {
  enabled: boolean
  connected: boolean
  mode?: string
  totals?: {
    entries?: number
    total_entries?: number
    hits?: number
    accepted_tokens?: number
    proposed_tokens?: number
    saved_decode_steps?: number
    hit_rate?: number
    verify_hit_rate?: number
    token_accept_rate?: number
    avg_accepted_length?: number
    by_order?: Record<string, OrderStat>
  }
  repos?: Array<{
    repo_id?: string
    by_order?: Record<string, OrderStat>
  }>
}

export function DragonflyEngineCard({ initialStats }: { initialStats?: EngineStatsResponse } = {}) {
  const [stats, setStats] = useState<EngineStatsResponse | null>(initialStats ?? null)

  useEffect(() => {
    if (initialStats) return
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
  }, [initialStats])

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

  const rawHitRate = stats.totals?.hit_rate ?? stats.totals?.verify_hit_rate ?? 0
  const hitRatePct = Math.round(rawHitRate * 100)
  const savedSteps = stats.totals?.saved_decode_steps ?? 0
  const totalEntries = stats.totals?.entries ?? stats.totals?.total_entries ?? 0
  const tokenAcceptPct =
    stats.totals?.token_accept_rate != null ? Math.round(stats.totals.token_accept_rate * 100) : null
  const avgLen = stats.totals?.avg_accepted_length
  const byOrder = stats.repos?.[0]?.by_order ?? stats.totals?.by_order ?? {}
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
                <Typography variant="h6">{savedSteps.toLocaleString()}</Typography>
              </div>
              <div>
                <Typography variant="caption" color="text.secondary">
                  N-gram entries
                </Typography>
                <Typography variant="h6">{totalEntries.toLocaleString()}</Typography>
              </div>
              {tokenAcceptPct != null && (
                <div>
                  <Typography variant="caption" color="text.secondary">
                    Token accept rate
                  </Typography>
                  <Typography variant="h6">
                    {tokenAcceptPct}%
                    {avgLen != null ? ` (${avgLen.toFixed(2)} tok)` : ''}
                  </Typography>
                </div>
              )}
            </Stack>
            {orders.length > 0 && (
              <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                {orders.map((ord) => {
                  const s = byOrder[ord]
                  const rawAcc = s.acceptance_rate ?? s.accept_rate ?? 0
                  const accPct = Math.round(rawAcc * 100)
                  const countPart = s.entries != null ? ` · ${s.entries.toLocaleString()}` : ''
                  const lenPart = s.avg_accepted_length != null ? ` · ${s.avg_accepted_length.toFixed(1)}t` : ''
                  return (
                    <Chip
                      key={ord}
                      size="small"
                      variant="outlined"
                      label={`${ord}-gram${countPart} (${accPct}%${lenPart})`}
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
