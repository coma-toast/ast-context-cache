import { useState, type ReactNode } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Grid,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material'
import { api } from '../api/client'
import { FeatureCoverageCard } from '../components/FeatureCoverageCard'
import { HandoffTreesCard } from '../components/HandoffTreesCard'
import { RecoveryBanner } from '../components/RecoveryBanner'
import { DragonflyEngineCard } from '../components/DragonflyEngineCard'
import { VirtualContextCard } from '../components/VirtualContextCard'
import { useToast } from '../context/ToastContext'
import type { ContextSessionsResponse, FeatureCoverage, HandoffTreesResponse, HostUsageResponse, Stats, WeeklyDigest } from '../api/types'
import { formatStat } from '../components/HealthBar'
import { MetricStatCard } from '../components/charts/MetricStatCard'
import { chartColors } from '../lib/chartColors'
import { SEARCHLESS_WARN_PCT } from '../lib/coverage'
import { fmtDailyAvg, meterFillSegments, todayMeterFill } from '../lib/statMeters'
import { hostUsageBars, hostUsageTotals, ledgerSplit, showHostUsage, tokensSavedDetail, tokensSavedSub } from '../lib/ledger'

const TOP_TOOLS_PREVIEW = 5
const mono = '"JetBrains Mono", ui-monospace, monospace'

export function OverviewTab({
  stats,
  weeklyDigest,
  featureCoverage,
  contextSessions,
  handoffTrees,
  hostUsage,
  projectPath,
  onChanged,
  onHandoffsChanged,
  onOpenEngineAnalytics,
  onOpenEngineSettings,
}: {
  stats: Stats | null
  weeklyDigest?: WeeklyDigest | null
  /** Feature coverage report; undefined hides the card, null shows it loading. */
  featureCoverage?: FeatureCoverage | null
  contextSessions?: ContextSessionsResponse | null
  /** Handoff trees (OB-4); undefined hides the card, null shows it loading. */
  handoffTrees?: HandoffTreesResponse | null
  /** Host transcript usage (TL-5); the card shows only when the ingest setting is on. */
  hostUsage?: HostUsageResponse | null
  /** Dashboard project filter; scopes actions to the same set the stats describe. */
  projectPath?: string
  onChanged?: () => void
  /** Reloads the handoff trees after a flush. */
  onHandoffsChanged?: () => void
  onOpenEngineAnalytics?: () => void
  onOpenEngineSettings?: () => void
}) {
  if (!stats) return <Typography color="text.secondary">Loading stats…</Typography>

  const baseline = stats.ApproxBaselineTokens ?? 0
  const returned = stats.ApproxTokensReturned ?? 0
  const heuristicLabel = stats.HeuristicLabel || 'approximate'
  const saved30d = ledgerSplit(stats).total

  return (
    <>
      <RecoveryBanner />
      <DragonflyEngineCard projectPath={projectPath} onOpenAnalytics={onOpenEngineAnalytics} onOpenSettings={onOpenEngineSettings} />
      <Box sx={{ mb: 3 }}>
      <SectionHeader title="Activity" hint="Big number is today · the bar fills left to right: today against the 30-day daily average" />
      <Grid container spacing={2} sx={{ mb: 2 }}>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricStatCard
            title="Queries"
            value={formatStat(stats.TodayQueries)}
            accent={chartColors.accent}
            fill={todayMeterFill(stats.TodayQueries, stats.TotalQueries)}
            sub={`${formatStat(stats.TotalQueries)} in 30d · ${formatStat(stats.TodaySessions)} sessions today`}
            detail={`30d sessions: ${formatStat(stats.Sessions)} · avg/day: ${fmtDailyAvg(stats.TotalQueries)} queries`}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricStatCard
            title="Tokens saved"
            value={formatStat(stats.TodayTokens)}
            accent={chartColors.green}
            fill={todayMeterFill(stats.TodayTokens, saved30d)}
            sub={tokensSavedSub(stats, fmtDailyAvg(saved30d))}
            detail={`${tokensSavedDetail(stats)}${stats.TotalChars ? `\nChars returned: ${formatStat(stats.TotalChars)}` : ''}`}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricStatCard
            title="Avg latency"
            value={`${stats.TodayAvgDurationMs?.toFixed(1) ?? 0} ms`}
            accent={chartColors.orange}
            fill={meterFillSegments(stats.TodayAvgDurationMs ?? 0, stats.AvgDurationMs ?? 0)}
            sub={`30d avg ${stats.AvgDurationMs?.toFixed(1) ?? 0} ms`}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricStatCard
            title="Rounds avoided · 30d"
            value={(stats.ApproxRoundsAvoided ?? 0).toFixed(1)}
            accent={chartColors.purple}
            fill={meterFillSegments(returned, baseline)}
            meterLabels={{ value: 'Returned', reference: 'Full-source baseline' }}
            sub={`≈${formatStat(baseline)} baseline → ${formatStat(returned)} returned`}
            detail={`${heuristicLabel}: baseline ≈ full-source tokens before mode/dedup; rounds ≈ tokens saved ÷ 4000`}
          />
        </Grid>
      </Grid>

      <Grid container spacing={2}>
        <Grid size={{ xs: 12 }}>
          <WeekCard digest={weeklyDigest ?? null} onChanged={onChanged} />
        </Grid>
        <Grid size={{ xs: 12 }}>
          <VirtualContextCard
            stats={stats}
            digest={weeklyDigest ?? null}
            sessions={contextSessions ?? null}
            projectPath={projectPath}
            onChanged={onChanged}
          />
        </Grid>
        {featureCoverage !== undefined && (
          <Grid size={{ xs: 12 }}>
            <FeatureCoverageCard data={featureCoverage} trend={weeklyDigest?.Coverage} />
          </Grid>
        )}
        {showHostUsage(hostUsage) && (
          <Grid size={{ xs: 12 }}>
            <HostUsageCard data={hostUsage} />
          </Grid>
        )}
        {handoffTrees !== undefined && (
          <Grid size={{ xs: 12 }}>
            <HandoffTreesCard data={handoffTrees} onChanged={onHandoffsChanged} />
          </Grid>
        )}
      </Grid>
    </Box>
    </>
  )
}

function SectionHeader({ title, hint }: { title: string; hint?: string }) {
  return (
    <Stack direction="row" spacing={1.5} sx={{ alignItems: 'baseline', mb: 1 }}>
      <Typography variant="overline" color="text.secondary">
        {title}
      </Typography>
      {hint && (
        <Typography variant="caption" color="text.disabled" sx={{ display: { xs: 'none', sm: 'block' } }}>
          {hint}
        </Typography>
      )}
    </Stack>
  )
}

function InlineStat({ label, value, color, action }: { label: string; value: string; color?: string; action?: ReactNode }) {
  return (
    <Box sx={{ minWidth: 0 }}>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }} noWrap>
        {label}
      </Typography>
      <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center' }}>
        <Typography sx={{ fontFamily: mono, fontWeight: 700, fontSize: 18, lineHeight: 1.3, color }}>{value}</Typography>
        {action}
      </Stack>
    </Box>
  )
}

function WeekCard({ digest, onChanged }: { digest: WeeklyDigest | null; onChanged?: () => void }) {
  const { showToast } = useToast()
  const [retrying, setRetrying] = useState(false)
  const retryNow = async () => {
    setRetrying(true)
    try {
      const r = await api.retryPendingEmbeds()
      showToast(r.queued > 0 ? `Re-queued ${formatStat(r.queued)} file${r.queued === 1 ? '' : 's'} for embedding` : 'Nothing left to retry', 'success')
      onChanged?.()
    } catch (e) {
      showToast(e instanceof Error ? e.message : 'Retry failed', 'error')
    } finally {
      setRetrying(false)
    }
  }
  if (!digest) {
    return (
      <Card variant="outlined" sx={{ height: '100%' }}>
        <CardContent>
          <Typography variant="body2" color="text.secondary">
            Loading weekly digest…
          </Typography>
        </CardContent>
      </Card>
    )
  }
  const pendingFailures = digest.EmbedReliability?.Available ? digest.EmbedReliability.PendingFailures ?? 0 : 0
  const tools = (digest.TopTools ?? []).slice(0, TOP_TOOLS_PREVIEW)
  return (
    <Card variant="outlined" sx={{ height: '100%' }}>
      <CardContent sx={{ pb: '16px !important' }}>
        <Typography variant="subtitle2" gutterBottom>
          Last {digest.WindowDays} days
        </Typography>
        <Stack direction="row" spacing={3} sx={{ flexWrap: 'wrap', mb: 1.5 }} useFlexGap>
          <InlineStat label="Tokens saved" value={formatStat(digest.TokensSaved)} color={chartColors.green} />
          <InlineStat label="Queries" value={formatStat(digest.Queries)} color={chartColors.accent} />
          <InlineStat
            label="Rounds avoided"
            value={(digest.Heuristic?.ApproxRoundsAvoided ?? 0).toFixed(1)}
            color={chartColors.purple}
          />
          {digest.Coverage && digest.Coverage.ActiveSessions > 0 && (
            <InlineStat
              label="Search-less sessions"
              value={`${formatStat(digest.Coverage.SearchlessSessions)} / ${formatStat(digest.Coverage.ActiveSessions)}`}
              color={digest.Coverage.SearchlessPct >= SEARCHLESS_WARN_PCT ? chartColors.orange : undefined}
            />
          )}
        </Stack>
        {pendingFailures > 0 && (
          <Alert
            severity="warning"
            sx={{ mb: 1.5, py: 0, alignItems: 'center' }}
            action={
              <Button color="inherit" size="small" disabled={retrying} onClick={() => void retryNow()}>
                {retrying ? 'Retrying…' : 'Retry now'}
              </Button>
            }
          >
            {formatStat(pendingFailures)} file{pendingFailures === 1 ? '' : 's'} waiting to retry embedding
          </Alert>
        )}
        {tools.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No tool activity this week.
          </Typography>
        ) : (
          <Table size="small" sx={{ '& td, & th': { px: 1, py: 0.5 } }}>
            <TableHead>
              <TableRow>
                <TableCell>Top tools</TableCell>
                <TableCell align="right">Calls</TableCell>
                <TableCell align="right">Saved</TableCell>
                <TableCell align="right">Avg ms</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {tools.map((t) => (
                <TableRow key={t.ToolName} sx={{ '&:last-child td': { borderBottom: 0 } }}>
                  <TableCell sx={{ fontFamily: mono, fontSize: 12.5 }}>{t.ToolName}</TableCell>
                  <TableCell align="right">{formatStat(t.Calls)}</TableCell>
                  <TableCell align="right">{formatStat(t.TokensSaved)}</TableCell>
                  <TableCell align="right">{(t.AvgDurationMs ?? 0).toFixed(1)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  )
}

function HostUsageCard({ data }: { data: HostUsageResponse }) {
  const totals = hostUsageTotals(data.Days)
  const bars = hostUsageBars(data.Days)
  return (
    <Card variant="outlined">
      <CardContent sx={{ pb: '16px !important' }}>
        <Typography variant="subtitle2" gutterBottom>
          Host token usage · {data.WindowDays}d
        </Typography>
        <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 1, mb: 1.5 }}>
          <InlineStat label="Input" value={formatStat(totals.Input)} />
          <InlineStat label="Output" value={formatStat(totals.Output)} />
          <InlineStat label="Cache read" value={formatStat(totals.CacheRead)} />
          <InlineStat label="Cache write" value={formatStat(totals.CacheWrite)} />
        </Box>
        {bars.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No transcript usage ingested yet; the ingest runs hourly.
          </Typography>
        ) : (
          <Stack direction="row" spacing={0.25} sx={{ alignItems: 'flex-end', height: 48 }}>
            {bars.map((b) => (
              <Box
                key={b.day}
                title={`${b.day}: ${formatStat(b.total)} tokens`}
                sx={{ flex: 1, minWidth: 2, height: `${Math.max(2, b.pct)}%`, bgcolor: chartColors.accent, borderRadius: 0.5 }}
              />
            ))}
          </Stack>
        )}
      </CardContent>
    </Card>
  )
}
