import { useEffect, useState } from 'react'
import { Button, Card, CardContent, Chip, Stack, Typography } from '@mui/material'
import type { EngineOrderStat, EngineStatsResponse } from '../api/types'

function verdictChipProps(verdict?: string): { label: string; color: 'success' | 'warning' | 'info' | 'default' } {
  switch (verdict) {
    case 'helping':
      return { label: 'Helping vs MTP', color: 'success' }
    case 'overhead':
      return { label: 'Overhead vs MTP', color: 'warning' }
    case 'neutral':
      return { label: 'Neutral vs MTP', color: 'info' }
    case 'warming_up':
      return { label: 'Warming up', color: 'default' }
    default:
      return { label: '', color: 'default' }
  }
}

export function DragonflyEngineCard({
  initialStats,
  projectPath,
  onOpenAnalytics,
  onOpenSettings,
}: {
  initialStats?: EngineStatsResponse
  projectPath?: string
  onOpenAnalytics?: () => void
  onOpenSettings?: () => void
} = {}) {
  const [stats, setStats] = useState<EngineStatsResponse | null>(initialStats ?? null)

  useEffect(() => {
    if (initialStats) {
      setStats(initialStats)
      return
    }
    let cancelled = false
    const qs = projectPath ? `?project_path=${encodeURIComponent(projectPath)}` : ''
    fetch(`/api/engine/stats${qs}`)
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
  }, [initialStats, projectPath])

  if (!stats || !stats.enabled) {
    const configureHandler = onOpenSettings ?? onOpenAnalytics
    return (
      <Card variant="outlined" sx={{ mb: 2 }}>
        <CardContent sx={{ py: 1.5, '&:last-child': { pb: 1.5 } }}>
          <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', justifyContent: 'space-between' }}>
            <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
              Dragonfly Engine
            </Typography>
            <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
              <Chip size="small" label="Standalone" variant="outlined" />
              {configureHandler && (
                <Button size="small" onClick={configureHandler}>
                  Configure
                </Button>
              )}
            </Stack>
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
  const avgTps = stats.totals?.performance?.avg_tps
  const avgTtft = stats.totals?.performance?.avg_ttft_s
  const verdict = verdictChipProps(stats.totals?.comparison?.verdict)
  const matchingRepo =
    stats.project_repo_id && stats.repos
      ? stats.repos.find((r) => r.repo_id === stats.project_repo_id)
      : undefined
  const byOrder: Record<string, EngineOrderStat> =
    matchingRepo?.by_order ?? stats.repos?.[0]?.by_order ?? stats.totals?.by_order ?? {}
  const orders = Object.keys(byOrder).sort((a, b) => Number(a) - Number(b))

  return (
    <Card variant="outlined" sx={{ mb: 2 }}>
      <CardContent>
        <Stack
          direction="row"
          spacing={1.5}
          useFlexGap
          sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', mb: 1.5 }}
        >
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
            <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
              Dragonfly Engine
            </Typography>
            <Chip
              size="small"
              color={stats.connected ? 'success' : 'default'}
              label={stats.connected ? `Connected · ${stats.mode ?? 'dynamic'}` : 'Disconnected'}
            />
            {stats.connected && verdict.label && (
              <Chip size="small" variant="outlined" color={verdict.color} label={verdict.label} />
            )}
          </Stack>
          {onOpenAnalytics && (
            <Button size="small" variant="outlined" onClick={onOpenAnalytics}>
              Engine analytics
            </Button>
          )}
        </Stack>
        {stats.connected && (
          <Stack spacing={1.5}>
            <Stack direction="row" spacing={3} useFlexGap sx={{ flexWrap: 'wrap' }}>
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
              {avgTps != null && avgTps > 0 && (
                <div>
                  <Typography variant="caption" color="text.secondary">
                    Mean decode speed
                  </Typography>
                  <Typography variant="h6">
                    {avgTps.toFixed(1)} TPS
                    {avgTtft != null && avgTtft > 0 ? ` · ${avgTtft.toFixed(2)}s TTFT` : ''}
                  </Typography>
                </div>
              )}
            </Stack>
            {orders.length > 0 && (
              <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap' }}>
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
