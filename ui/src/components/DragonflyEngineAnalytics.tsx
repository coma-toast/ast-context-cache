import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  Grid,
  MenuItem,
  Select,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
  useTheme,
} from '@mui/material'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type {
  EngineRecentRequest,
  EngineRepoReport,
  EngineStatsResponse,
} from '../api/types'
import { chartColors } from '../lib/chartColors'

type TimelineMetric = 'tps' | 'accept' | 'ttft'

function pct(v?: number): string {
  return `${((v ?? 0) * 100).toFixed(1)}%`
}

function fmtNum(v?: number): string {
  return (v ?? 0).toLocaleString()
}

function fmtDelta(v?: number): string {
  if (v == null || !Number.isFinite(v)) return '0.00'
  return `${v >= 0 ? '+' : ''}${v.toFixed(2)}`
}

function fmtTimestamp(ts?: number): string {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function verdictBanner(
  verdict: string | undefined,
  delta: number,
  netTokens: number,
  repoCycles: number,
  mtpCycles: number,
): { severity: 'success' | 'warning' | 'info'; text: string } {
  if (verdict === 'helping') {
    return {
      severity: 'success',
      text: `Helping vs MTP/DFlash2: Repo N-gram accepts ${fmtDelta(delta)} tok/cycle more (${fmtDelta(netTokens)} net tokens across ${fmtNum(repoCycles)} repo cycles vs ${fmtNum(mtpCycles)} MTP cycles).`,
    }
  }
  if (verdict === 'overhead') {
    return {
      severity: 'warning',
      text: `Net overhead vs MTP/DFlash2: Repo N-gram averages ${fmtDelta(delta)} tok/cycle (${fmtDelta(netTokens)} net tokens). Consider prewarming this codebase or tightening min_order / adaptive thresholds.`,
    }
  }
  if (verdict === 'neutral') {
    return {
      severity: 'info',
      text: `Neutral vs MTP/DFlash2: ${fmtDelta(delta)} tok/cycle difference across ${fmtNum(repoCycles)} repo cycles (${fmtNum(mtpCycles)} MTP cycles).`,
    }
  }
  return {
    severity: 'info',
    text: `Warming up: ${fmtNum(repoCycles)} repo verify cycles and ${fmtNum(mtpCycles)} MTP cycles recorded so far (verdict activates at 10+ cycles each).`,
  }
}

export function DragonflyEngineAnalytics({
  projectPath,
  initialStats,
}: {
  projectPath?: string
  initialStats?: EngineStatsResponse
}) {
  const theme = useTheme()
  const [stats, setStats] = useState<EngineStatsResponse | null>(initialStats ?? null)
  const [loading, setLoading] = useState(!initialStats)
  const [selectedRepo, setSelectedRepo] = useState<string>(initialStats?.selected_repo_id ?? '')
  const [repoPinnedByUser, setRepoPinnedByUser] = useState(false)
  const [autoRefresh, setAutoRefresh] = useState(false)
  const [timelineMetric, setTimelineMetric] = useState<TimelineMetric>('tps')
  const [actionMsg, setActionMsg] = useState<{ severity: 'success' | 'error' | 'info'; text: string } | null>(null)
  const [busyAction, setBusyAction] = useState<'prewarm' | 'reset' | 'connect' | null>(null)
  const [resetOpen, setResetOpen] = useState(false)
  const [engineUrlInput, setEngineUrlInput] = useState(initialStats?.engine_url ?? 'http://127.0.0.1:8000')
  const [apiKeyInput, setApiKeyInput] = useState('')

  const refresh = useCallback(async () => {
    try {
      const next = await api.engineStats({ projectPath })
      setStats(next)
      if (next.engine_url && engineUrlInput === 'http://127.0.0.1:8000') {
        setEngineUrlInput(next.engine_url)
      }
    } catch (e) {
      setActionMsg({
        severity: 'error',
        text: e instanceof Error ? e.message : 'Failed to load Dragonfly Engine analytics',
      })
    } finally {
      setLoading(false)
    }
  }, [projectPath, engineUrlInput])

  useEffect(() => {
    if (initialStats) {
      setStats(initialStats)
      setLoading(false)
      return
    }
    setLoading(true)
    void refresh()
  }, [initialStats, refresh])

  useEffect(() => {
    if (!stats?.repos?.length || repoPinnedByUser) return
    if (stats.project_repo_id && stats.repos.some((r) => r.repo_id === stats.project_repo_id)) {
      setSelectedRepo(stats.project_repo_id)
    }
  }, [stats?.project_repo_id, stats?.repos, repoPinnedByUser])

  useEffect(() => {
    if (!autoRefresh) return
    const id = window.setInterval(() => {
      void refresh()
    }, 5000)
    return () => window.clearInterval(id)
  }, [autoRefresh, refresh])

  const activeReport: EngineRepoReport | undefined = useMemo(() => {
    if (!stats?.connected) return undefined
    if (selectedRepo && stats.repos?.length) {
      const found = stats.repos.find((r) => r.repo_id === selectedRepo)
      if (found) return found
    }
    return stats.totals
  }, [stats, selectedRepo])

  const tooltipStyle = {
    background: theme.palette.background.paper,
    border: `1px solid ${theme.palette.divider}`,
    fontSize: 12,
  }

  const handleConnect = async () => {
    const cleanUrl = engineUrlInput.trim()
    if (!cleanUrl) {
      setActionMsg({ severity: 'error', text: 'Engine URL is required' })
      return
    }
    setBusyAction('connect')
    setActionMsg(null)
    try {
      const updates: Record<string, string> = { dragonfly_engine_url: cleanUrl }
      if (apiKeyInput.trim()) updates.dragonfly_engine_api_key = apiKeyInput.trim()
      await api.saveSettings(updates)
      await api.setFlag('feature_dragonfly_engine', true)
      await refresh()
      setActionMsg({ severity: 'success', text: `Connected settings saved for ${cleanUrl}` })
    } catch (e) {
      setActionMsg({ severity: 'error', text: e instanceof Error ? e.message : 'Failed to enable Dragonfly Engine' })
    } finally {
      setBusyAction(null)
    }
  }

  const handlePrewarm = async () => {
    if (!projectPath) return
    setBusyAction('prewarm')
    setActionMsg(null)
    try {
      const res = await api.enginePrewarm(projectPath, selectedRepo || undefined)
      await refresh()
      setActionMsg({
        severity: res.connected ? 'success' : 'error',
        text: res.connected
          ? `Prewarmed ${res.repo_id ?? 'repo'} with ${res.texts_sent} files (+${fmtNum(res.entries_added)} new, ${fmtNum(res.total_entries)} total in ${res.duration_ms}ms)`
          : res.error || 'Engine prewarm failed',
      })
    } catch (e) {
      setActionMsg({ severity: 'error', text: e instanceof Error ? e.message : 'Prewarm failed' })
    } finally {
      setBusyAction(null)
    }
  }

  const handleReset = async (clearEntries: boolean) => {
    setResetOpen(false)
    setBusyAction('reset')
    setActionMsg(null)
    try {
      const res = await api.engineReset(selectedRepo, clearEntries)
      await refresh()
      setActionMsg({
        severity: res.connected ? 'success' : 'error',
        text: res.connected
          ? `Reset ${res.tables_reset} table${res.tables_reset === 1 ? '' : 's'} (${clearEntries ? 'counters & entries cleared' : 'counters cleared, N-grams preserved'})`
          : res.error || 'Engine reset failed',
      })
    } catch (e) {
      setActionMsg({ severity: 'error', text: e instanceof Error ? e.message : 'Reset failed' })
    } finally {
      setBusyAction(null)
    }
  }

  const handleExport = () => {
    if (!stats) return
    const blob = new Blob([JSON.stringify(stats, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dragonfly-engine-analytics-${selectedRepo || 'all'}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const recentList: EngineRecentRequest[] = useMemo(
    () => activeReport?.recent_requests ?? [],
    [activeReport?.recent_requests],
  )
  const recentChartData = useMemo(
    () =>
      recentList.map((r, i) => ({
        turn: `#${i + 1}`,
        tps: r.tps ?? 0,
        acceptPct: Number(((r.repo_ngram_accept_rate ?? 0) * 100).toFixed(1)),
        sharePct: Number(((r.repo_ngram_token_share ?? 0) * 100).toFixed(1)),
        ttft: r.ttft_s ?? 0,
        ingestMs: r.ingest_ms ?? 0,
        delta: r.delta_tok_per_cycle_vs_mtp ?? 0,
      })),
    [recentList],
  )

  const comp = activeReport?.comparison
  const drafterData = useMemo(
    () => [
      {
        name: 'Repo N-Gram',
        avgPerCycle: comp?.repo_ngram_avg_per_cycle ?? 0,
        acceptPct: Number(((comp?.repo_ngram_accept_rate ?? 0) * 100).toFixed(1)),
        accepted: comp?.repo_ngram_accepted ?? activeReport?.total_accepted_tokens ?? 0,
        cycles: comp?.repo_ngram_cycles ?? activeReport?.verify_cycles ?? 0,
      },
      {
        name: 'Context Copy',
        avgPerCycle: comp?.context_copy_avg_per_cycle ?? 0,
        acceptPct: Number(((comp?.context_copy_accept_rate ?? 0) * 100).toFixed(1)),
        accepted: comp?.context_copy_accepted ?? 0,
        cycles: comp?.context_copy_cycles ?? 0,
      },
      {
        name: 'MTP / DFlash2',
        avgPerCycle: comp?.mtp_head_avg_per_cycle ?? 0,
        acceptPct: Number(((comp?.mtp_head_accept_rate ?? 0) * 100).toFixed(1)),
        accepted: comp?.mtp_head_accepted ?? 0,
        cycles: comp?.mtp_head_cycles ?? 0,
      },
    ],
    [comp, activeReport],
  )

  const orderData = useMemo(() => {
    const bo = activeReport?.by_order ?? {}
    return Object.keys(bo)
      .sort((a, b) => Number(a) - Number(b))
      .map((ord) => {
        const s = bo[ord]
        return {
          order: `${ord}g`,
          proposals: s.proposals ?? 0,
          hits: s.hits ?? 0,
          acceptPct: Number((((s.accept_rate ?? s.acceptance_rate) ?? 0) * 100).toFixed(1)),
          avgLen: s.avg_accepted_length ?? 0,
          entries: s.entries ?? 0,
        }
      })
  }, [activeReport?.by_order])

  const perf = activeReport?.performance
  const adaptive = activeReport?.adaptive
  const ttl = activeReport?.ttl_health

  const headerControls = (
    <Stack
      direction="row"
      spacing={1}
      useFlexGap
      sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', mb: 1.5 }}
    >
      <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
        <Typography variant="overline" color="text.secondary">
          Dragonfly Engine Speculative Analytics
        </Typography>
        <Chip
          size="small"
          color={stats?.connected ? 'success' : stats?.enabled ? 'warning' : 'default'}
          label={
            stats?.connected
              ? `Connected${stats.engine_url ? ` · ${stats.engine_url}` : ''}`
              : stats?.enabled
                ? 'Disconnected'
                : 'Standalone'
          }
        />
      </Stack>
      <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
        {stats?.connected && (stats.repos?.length ?? 0) > 0 && (
          <Select
            size="small"
            value={selectedRepo}
            displayEmpty
            aria-label="Repository scope"
            onChange={(e) => {
              setRepoPinnedByUser(true)
              setSelectedRepo(e.target.value)
            }}
            sx={{ minWidth: 190, fontSize: 12 }}
          >
            <MenuItem value="">
              All repos ({stats.totals?.repo_count ?? stats.repos?.length ?? 0})
            </MenuItem>
            {(stats.repos ?? []).map((r) => (
              <MenuItem key={r.repo_id ?? 'default'} value={r.repo_id ?? ''}>
                {r.repo_id}
                {stats.project_repo_id && r.repo_id === stats.project_repo_id ? ' (project)' : ''}
                {' · '}
                {fmtNum(r.saved_decode_steps)} saved
              </MenuItem>
            ))}
          </Select>
        )}
        {stats?.connected && (
          <FormControlLabel
            sx={{ ml: 0.5, mr: 0.5 }}
            control={
              <Switch
                size="small"
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
              />
            }
            label={<Typography variant="caption">Live 5s</Typography>}
          />
        )}
        <Button size="small" variant="outlined" onClick={() => void refresh()} disabled={loading}>
          Refresh
        </Button>
        {stats?.connected && projectPath && (
          <Button
            size="small"
            variant="outlined"
            onClick={() => void handlePrewarm()}
            disabled={busyAction !== null}
          >
            {busyAction === 'prewarm' ? 'Prewarming…' : 'Prewarm project'}
          </Button>
        )}
        {stats?.connected && (
          <>
            <Button
              size="small"
              variant="outlined"
              onClick={handleExport}
              disabled={!stats}
            >
              Export JSON
            </Button>
            <Button
              size="small"
              color="warning"
              variant="outlined"
              onClick={() => setResetOpen(true)}
              disabled={busyAction !== null}
            >
              Reset
            </Button>
          </>
        )}
      </Stack>
    </Stack>
  )

  return (
    <Box sx={{ mb: 3 }}>
      {headerControls}
      {actionMsg && (
        <Alert severity={actionMsg.severity} sx={{ mb: 2 }} onClose={() => setActionMsg(null)}>
          {actionMsg.text}
        </Alert>
      )}

      {!stats?.enabled || !stats?.connected ? (
        <Card variant="outlined">
          <CardContent>
            <Stack spacing={1.5}>
              <Typography variant="subtitle2">
                {stats?.enabled
                  ? 'Dragonfly Engine is enabled but not currently reachable.'
                  : 'Connect Dragonfly Engine (patched oMLX) to track speculative decoding on live codebases.'}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                AST search, memory, and benchmarks continue working normally in standalone mode. To capture TPS, TTFT, per-order accept rates, prompt chunk dedup, and Repo N-gram vs MTP/DFlash2 head-to-head stats, point Dragonfly at your running oMLX instance:
              </Typography>
              <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ alignItems: { sm: 'center' } }}>
                <TextField
                  size="small"
                  label="Engine URL"
                  value={engineUrlInput}
                  onChange={(e) => setEngineUrlInput(e.target.value)}
                  sx={{ minWidth: 240 }}
                />
                <TextField
                  size="small"
                  type="password"
                  label="Admin API key (optional)"
                  value={apiKeyInput}
                  placeholder={stats?.has_api_key ? 'Saved in settings' : 'benchkey / optional'}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  sx={{ minWidth: 200 }}
                />
                <Button
                  variant="contained"
                  size="small"
                  onClick={() => void handleConnect()}
                  disabled={busyAction !== null}
                >
                  {busyAction === 'connect' ? 'Connecting…' : 'Enable & Connect'}
                </Button>
              </Stack>
            </Stack>
          </CardContent>
        </Card>
      ) : (
        <Stack spacing={2}>
          {(() => {
            const vb = verdictBanner(
              comp?.verdict,
              comp?.delta_tok_per_cycle_vs_mtp ?? 0,
              comp?.net_tokens_vs_mtp ?? 0,
              comp?.repo_ngram_cycles ?? activeReport?.verify_cycles ?? 0,
              comp?.mtp_head_cycles ?? 0,
            )
            return <Alert severity={vb.severity}>{vb.text}</Alert>
          })()}

          <Grid container spacing={1.5}>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Mean Decode TPS"
                value={perf?.avg_tps ? perf.avg_tps.toFixed(1) : '—'}
                sub={`${fmtNum(activeReport?.requests_served)} reqs · ${fmtNum(activeReport?.total_completion_tokens)} tok`}
              />
            </Grid>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Avg TTFT / Ingest"
                value={perf?.avg_ttft_s ? `${perf.avg_ttft_s.toFixed(2)}s` : '—'}
                sub={`${(perf?.avg_ingest_ms ?? 0).toFixed(1)} ms avg ingest`}
              />
            </Grid>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Hit / Token Accept"
                value={`${pct(activeReport?.verify_hit_rate ?? activeReport?.hit_rate)}`}
                sub={`${pct(activeReport?.token_accept_rate)} acc · ${(activeReport?.avg_accepted_length ?? 0).toFixed(2)} tok/hit`}
              />
            </Grid>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Saved Decode Steps"
                value={fmtNum(activeReport?.saved_decode_steps)}
                sub={`${pct(activeReport?.repo_ngram_token_share)} of generated tokens`}
              />
            </Grid>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Table & TTL Health"
                value={fmtNum(activeReport?.total_entries ?? (activeReport as { entries?: number } | undefined)?.entries)}
                sub={`${pct(ttl?.boosted_share ?? (activeReport as { boosted_share?: number } | undefined)?.boosted_share)} boosted · ${fmtNum(ttl?.ttl_extensions ?? (activeReport as { ttl_extensions?: number } | undefined)?.ttl_extensions)} ext`}
              />
            </Grid>
            <Grid size={{ xs: 6, sm: 4, md: 2 }}>
              <KpiTile
                label="Prompt / AST Dedup"
                value={pct(perf?.prompt_chunk_dedup_rate)}
                sub={`AST drafts: ${pct(perf?.ast_draft_dedup_rate)} (${fmtNum(perf?.deduped_ast_drafts)}/${fmtNum(perf?.total_ast_drafts)})`}
              />
            </Grid>
          </Grid>

          <Grid container spacing={2}>
            <Grid size={{ xs: 12, lg: 6 }}>
              <Card variant="outlined">
                <CardContent>
                  <Stack
                    direction="row"
                    useFlexGap
                    sx={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', mb: 1 }}
                  >
                    <Typography variant="subtitle2">Session Warmup &amp; Request Timeline</Typography>
                    <ToggleButtonGroup
                      size="small"
                      exclusive
                      value={timelineMetric}
                      onChange={(_e, next) => {
                        if (next) setTimelineMetric(next)
                      }}
                    >
                      <ToggleButton value="tps">TPS</ToggleButton>
                      <ToggleButton value="accept">Accept &amp; Share %</ToggleButton>
                      <ToggleButton value="ttft">TTFT (s)</ToggleButton>
                    </ToggleButtonGroup>
                  </Stack>
                  {recentChartData.length === 0 ? (
                    <Typography variant="body2" color="text.secondary" sx={{ py: 6, textAlign: 'center' }}>
                      Send requests to oMLX with <span style={{ fontFamily: 'monospace' }}>ngram_repo_id</span> (or <span style={{ fontFamily: 'monospace' }}>X-Ast-Session-Id</span>) to populate live warmup charts.
                    </Typography>
                  ) : (
                    <Box sx={{ height: 220 }}>
                      <ResponsiveContainer>
                        <LineChart data={recentChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
                          <XAxis dataKey="turn" tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                          <YAxis tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                          <Tooltip contentStyle={tooltipStyle} />
                          {timelineMetric === 'tps' && (
                            <Line type="monotone" dataKey="tps" name="Decode TPS" stroke={chartColors.green} strokeWidth={2} dot={{ r: 2.5 }} />
                          )}
                          {timelineMetric === 'accept' && (
                            <>
                              <Line type="monotone" dataKey="acceptPct" name="Repo Accept %" stroke={chartColors.accent} strokeWidth={2} dot={{ r: 2.5 }} />
                              <Line type="monotone" dataKey="sharePct" name="Output Share %" stroke={chartColors.purple} strokeWidth={2} dot={{ r: 2.5 }} />
                            </>
                          )}
                          {timelineMetric === 'ttft' && (
                            <Line type="monotone" dataKey="ttft" name="TTFT (s)" stroke={chartColors.orange} strokeWidth={2} dot={{ r: 2.5 }} />
                          )}
                        </LineChart>
                      </ResponsiveContainer>
                    </Box>
                  )}
                </CardContent>
              </Card>
            </Grid>

            <Grid size={{ xs: 12, lg: 6 }}>
              <Card variant="outlined">
                <CardContent>
                  <Typography variant="subtitle2" gutterBottom>
                    Drafter Head-to-Head (Avg Accepted / Verify Cycle) &amp; Per-Order Profile
                  </Typography>
                  <Grid container spacing={1.5}>
                    <Grid size={{ xs: 12, sm: 6 }}>
                      <Box sx={{ height: 220 }}>
                        <ResponsiveContainer>
                          <BarChart data={drafterData}>
                            <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
                            <XAxis dataKey="name" tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                            <YAxis tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                            <Tooltip contentStyle={tooltipStyle} />
                            <Bar dataKey="avgPerCycle" name="Avg tok / cycle" fill={chartColors.accent} />
                          </BarChart>
                        </ResponsiveContainer>
                      </Box>
                    </Grid>
                    <Grid size={{ xs: 12, sm: 6 }}>
                      {orderData.length === 0 ? (
                        <Typography variant="body2" color="text.secondary" sx={{ py: 6, textAlign: 'center' }}>
                          No per-order data yet
                        </Typography>
                      ) : (
                        <Box sx={{ height: 220 }}>
                          <ResponsiveContainer>
                            <BarChart data={orderData}>
                              <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
                              <XAxis dataKey="order" tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                              <YAxis tick={{ fill: theme.palette.text.secondary, fontSize: 10 }} />
                              <Tooltip contentStyle={tooltipStyle} />
                              <Bar dataKey="acceptPct" name="Accept %" fill={chartColors.green} />
                            </BarChart>
                          </ResponsiveContainer>
                        </Box>
                      )}
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </Grid>
          </Grid>

          <Grid container spacing={2}>
            <Grid size={{ xs: 12, md: 5 }}>
              <Card variant="outlined" sx={{ height: '100%' }}>
                <CardContent>
                  <Typography variant="subtitle2" gutterBottom>
                    Adaptive Gating, Ingestion &amp; Drafter Breakdown
                  </Typography>
                  <Table size="small">
                    <TableBody>
                      <TableRow>
                        <TableCell>Repo vs MTP / Context</TableCell>
                        <TableCell align="right">
                          {fmtNum(comp?.repo_ngram_accepted ?? activeReport?.total_accepted_tokens)} repo · {fmtNum(comp?.context_copy_accepted)} ctx · {fmtNum(comp?.mtp_head_accepted)} mtp
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Adaptive skips</TableCell>
                        <TableCell align="right">
                          {fmtNum(adaptive?.short_turn_skips)} short-turn · {fmtNum(adaptive?.cooldown_skips)} cooldown
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Peak adaptive budget / streak</TableCell>
                        <TableCell align="right">
                          {adaptive?.max_budget_reached ?? 0} tok · {adaptive?.max_streak_reached ?? 0} streak
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Prompt chunks (new / deduped)</TableCell>
                        <TableCell align="right">
                          {fmtNum((perf?.total_prompt_chunks ?? 0) - (perf?.deduped_prompt_chunks ?? 0))} / {fmtNum(perf?.deduped_prompt_chunks)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Table pruning &amp; evictions</TableCell>
                        <TableCell align="right">
                          {fmtNum(ttl?.miss_pruned)} miss · {fmtNum(ttl?.expired_pruned)} expired · {fmtNum(ttl?.evictions)} evicted
                        </TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>
            </Grid>

            <Grid size={{ xs: 12, md: 7 }}>
              <Card variant="outlined" sx={{ height: '100%', overflowX: 'auto' }}>
                <CardContent>
                  <Typography variant="subtitle2" gutterBottom>
                    Top Matched Code N-Grams
                  </Typography>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Order</TableCell>
                        <TableCell>Pattern → Continuation</TableCell>
                        <TableCell align="right">Hits</TableCell>
                        <TableCell align="right">Accept %</TableCell>
                        <TableCell align="right">TTL left</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {!(activeReport?.top_entries?.length) ? (
                        <TableRow>
                          <TableCell colSpan={5}>
                            <Typography variant="body2" color="text.secondary">
                              No matched patterns yet
                            </Typography>
                          </TableCell>
                        </TableRow>
                      ) : (
                        activeReport.top_entries.slice(0, 10).map((e, idx) => (
                          <TableRow key={`${e.key_len}-${idx}`}>
                            <TableCell>{e.key_len}g→{e.cont_len}</TableCell>
                            <TableCell sx={{ fontFamily: 'ui-monospace, monospace', fontSize: 11, maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {e.key_text ? `${e.key_text} ⟶ ${e.continuation_text ?? ''}` : `[${e.key_tokens.join(',')}] → [${e.continuation_tokens.join(',')}]`}
                            </TableCell>
                            <TableCell align="right">{fmtNum(e.hits)}</TableCell>
                            <TableCell align="right">{Math.round((e.accept_rate ?? 0) * 100)}%</TableCell>
                            <TableCell align="right">{Math.round(e.remaining_ttl_s ?? 0)}s</TableCell>
                          </TableRow>
                        ))
                      )}
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>
            </Grid>
          </Grid>

          <Card variant="outlined" sx={{ overflowX: 'auto' }}>
            <CardContent>
              <Typography variant="subtitle2" gutterBottom>
                Recent Requests ({fmtNum(recentList.length)})
              </Typography>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Time</TableCell>
                    {!selectedRepo && <TableCell>Repo</TableCell>}
                    <TableCell align="right">Prompt / Gen</TableCell>
                    <TableCell align="right">TPS</TableCell>
                    <TableCell align="right">TTFT</TableCell>
                    <TableCell align="right">Ingest</TableCell>
                    <TableCell align="right">Repo Acc%</TableCell>
                    <TableCell align="right">vs MTP (Δ/cyc)</TableCell>
                    <TableCell align="right">Share %</TableCell>
                    <TableCell align="right">Budget / Skips</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {recentList.length === 0 ? (
                    <TableRow>
                      <TableCell colSpan={selectedRepo ? 9 : 10}>
                        <Typography variant="body2" color="text.secondary">
                          No requests recorded yet
                        </Typography>
                      </TableCell>
                    </TableRow>
                  ) : (
                    [...recentList].reverse().slice(0, 25).map((r, idx) => (
                      <TableRow key={`${r.timestamp ?? 0}-${idx}`}>
                        <TableCell>{fmtTimestamp(r.timestamp)}</TableCell>
                        {!selectedRepo && <TableCell>{r.repo_id ?? '—'}</TableCell>}
                        <TableCell align="right">
                          {fmtNum(r.prompt_tokens)} / {fmtNum(r.completion_tokens)}
                          {(r.cached_tokens ?? 0) > 0 ? ` (${fmtNum(r.cached_tokens)} kv)` : ''}
                        </TableCell>
                        <TableCell align="right">{r.tps ? r.tps.toFixed(1) : '—'}</TableCell>
                        <TableCell align="right">{r.ttft_s ? `${r.ttft_s.toFixed(2)}s` : '—'}</TableCell>
                        <TableCell align="right">{r.ingest_ms ? `${r.ingest_ms.toFixed(1)}ms` : '0ms'}</TableCell>
                        <TableCell align="right">
                          {pct(r.repo_ngram_accept_rate)} ({fmtNum(r.repo_ngram_accepted)}/{fmtNum(r.repo_ngram_drafted)})
                        </TableCell>
                        <TableCell align="right">
                          {fmtDelta(r.delta_tok_per_cycle_vs_mtp)} ({fmtDelta(r.net_tokens_vs_mtp)})
                        </TableCell>
                        <TableCell align="right">{pct(r.repo_ngram_token_share)}</TableCell>
                        <TableCell align="right">
                          {r.peak_draft_budget ?? 0}t · {(r.adaptive_short_skips ?? 0) + (r.adaptive_cooldown_skips ?? 0)} skip
                        </TableCell>
                      </TableRow>
                    ))
                  )}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </Stack>
      )}

      <Dialog open={resetOpen} onClose={() => setResetOpen(false)}>
        <DialogTitle>Reset Dragonfly Engine Analytics</DialogTitle>
        <DialogContent>
          <Typography variant="body2" color="text.secondary">
            Scope: {selectedRepo ? `repo "${selectedRepo}"` : 'all resident repos'}. Resetting counters only keeps learned N-grams warm; clearing entries wipes the N-gram table too.
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setResetOpen(false)}>Cancel</Button>
          <Button onClick={() => void handleReset(false)}>Reset counters only</Button>
          <Button color="warning" onClick={() => void handleReset(true)}>
            Clear entries &amp; counters
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  )
}

function KpiTile({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <Card variant="outlined" sx={{ height: '100%' }}>
      <CardContent sx={{ py: 1.25, px: 1.5, '&:last-child': { pb: 1.25 } }}>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }} noWrap>
          {label}
        </Typography>
        <Typography variant="h6" sx={{ fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
          {value}
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }} noWrap title={sub}>
          {sub}
        </Typography>
      </CardContent>
    </Card>
  )
}
