import { Fragment, useCallback, useEffect, useRef, useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  FormControlLabel,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material'

import type { RetentionReport, RetentionStatus, RetentionSweepScope, RetentionSweepStatus } from '../api/types'

import { api } from '../api/client'
import { useToast } from '../context/ToastContext'
import { refreshRemovals } from '../hooks/useRemovals'
import { settingsCardSx } from '../lib/settingsSections'
import { announceRetentionChanged, groupCandidates, RETENTION_CHANGED_EVENT, SWEEP_POLL_MS, SWEEP_SECTION_ID, sweepScope } from '../lib/sweep'
import { DormantRemovals } from './RemovalsSection'

const NEVER = 'never'

const OUTCOME_LABELS: Record<string, string> = {
  would_go_dormant: 'would go dormant',
  went_dormant: 'went dormant',
  busy: 'kept: in use',
  kept_as_copy_source: 'kept: copy source',
  error: 'error',
}

const SCOPE_LABELS: Record<RetentionSweepScope, string> = {
  all: 'projects and spaces',
  projects: 'projects only',
  spaces: 'spaces only',
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e))
const formatDate = (iso?: string) => (iso ? new Date(iso).toLocaleDateString() : '—')
const formatDateTime = (iso?: string) => (iso ? new Date(iso).toLocaleString() : '—')
const days = (n: number | string) => `${n} ${String(n) === '1' ? 'day' : 'days'}`
const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`
const retentionLabel = (retention: string) => (retention === NEVER ? NEVER : days(retention))

const sourceLabel = (s: RetentionStatus): string => {
  switch (s.source) {
    case 'explicit':
      return `set by ${s.set_by || 'unknown'} via ${s.set_via || 'unknown'} on ${formatDate(s.set_at)}`
    case 'space':
      return `from space ${s.source_path || s.space || ''}`.trim()
    case 'pinned':
      return 'default for pinned projects'
    case 'base_clone':
      return 'default for base clones'
    default:
      return 'default'
  }
}

const pathCellSx = { fontFamily: 'monospace', fontSize: 12, wordBreak: 'break-all' } as const

/** How many of a report's candidates have the outcome, split into standalone projects and space checkouts. */
const split = (report: RetentionReport, outcome: string) => {
  const hit = (report.candidates ?? []).filter((c) => c.outcome === outcome)
  return { projects: hit.filter((c) => !c.space).length, spaces: hit.filter((c) => !!c.space).length }
}

/** One sweep's result: the totals, then each project past its retention grouped by space. */
export const SweepReport = ({ report, preview }: { report: RetentionReport; preview: boolean }) => {
  const candidates = report.candidates ?? []
  return (
    <Box>
      <Typography variant="body2" sx={{ mb: 1 }}>
        {preview ? 'Preview' : 'Last sweep'} ({SCOPE_LABELS[report.scope ?? 'all']}) ran {formatDateTime(report.at)} · checked{' '}
        {count(report.checked, 'project')} · {report.would_go_dormant} would go dormant · {report.went_dormant} went dormant ·{' '}
        {report.skipped} kept
        {preview ? '. Nothing was changed.' : report.enabled ? '.' : '. Report only: nothing was dropped.'}
      </Typography>
      {candidates.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          No project is past its retention.
        </Typography>
      ) : (
        <Box sx={{ overflowX: 'auto' }}>
          <Table size="small" aria-label="Past retention">
            <TableHead>
              <TableRow>
                <TableCell>Project</TableCell>
                <TableCell>Idle</TableCell>
                <TableCell>Retention</TableCell>
                <TableCell>Source</TableCell>
                <TableCell>Outcome</TableCell>
                <TableCell>Reason</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {groupCandidates(candidates).map((g) => (
                <Fragment key={g.label}>
                  <TableRow>
                    <TableCell colSpan={6} sx={{ fontWeight: 600, bgcolor: 'action.hover', wordBreak: 'break-all' }}>
                      {g.label} · {g.candidates.length}
                    </TableCell>
                  </TableRow>
                  {g.candidates.map((c) => (
                    <TableRow key={c.project_path}>
                      <TableCell sx={pathCellSx}>{c.project_path}</TableCell>
                      <TableCell>{days(c.idle_days)}</TableCell>
                      <TableCell>{retentionLabel(c.retention)}</TableCell>
                      <TableCell>{sourceLabel(c)}</TableCell>
                      <TableCell>{OUTCOME_LABELS[c.outcome] ?? c.outcome}</TableCell>
                      <TableCell>{c.reason || ''}</TableCell>
                    </TableRow>
                  ))}
                </Fragment>
              ))}
            </TableBody>
          </Table>
        </Box>
      )}
      {report.truncated && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.5 }}>
          The list is shortened; more projects are past their retention.
        </Typography>
      )}
    </Box>
  )
}

interface DormancySweepSectionProps {
  /** Changes whenever App reloads settings (a save, or a finished sweep storing its report), so this refetches too. */
  refreshKey?: unknown
}

/**
 * Settings card for running the dormancy sweep by hand: pick projects, spaces or both, preview
 * what would go dormant, then run the same sweep the daily job runs. A real run asks first,
 * runs in the background, and shows its progress and its result here.
 */
export const DormancySweepSection = ({ refreshKey }: DormancySweepSectionProps) => {
  const { showToast } = useToast()
  const [status, setStatus] = useState<RetentionSweepStatus | null>(null)
  const [loadError, setLoadError] = useState('')
  const [projects, setProjects] = useState(true)
  const [spaces, setSpaces] = useState(true)
  const [preview, setPreview] = useState<RetentionReport | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [starting, setStarting] = useState(false)
  /** True from the moment this card starts a real run until its result is announced. */
  const awaiting = useRef(false)

  const load = useCallback(async () => {
    try {
      setStatus(await api.retentionSweepStatus())
      setLoadError('')
    } catch (e) {
      setLoadError(errorText(e))
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load, refreshKey])

  useEffect(() => {
    const onChanged = () => void load()
    window.addEventListener(RETENTION_CHANGED_EVENT, onChanged)
    return () => window.removeEventListener(RETENTION_CHANGED_EVENT, onChanged)
  }, [load])

  const running = status?.running
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => void load(), SWEEP_POLL_MS)
    return () => clearInterval(id)
  }, [running, load])

  useEffect(() => {
    if (running || !awaiting.current || !status) return
    awaiting.current = false
    const r = status.report
    if (r) showToast(`Sweep finished: ${r.went_dormant} went dormant, ${r.skipped} kept`, 'success')
    announceRetentionChanged()
  }, [running, status, showToast])

  if (!status) {
    return (
      <Card variant="outlined" id={`settings-${SWEEP_SECTION_ID}`} sx={settingsCardSx(false)}>
        <CardContent>
          <Typography variant="subtitle1" gutterBottom>
            Dormancy sweep
          </Typography>
          {loadError ? <Alert severity="error">{loadError}</Alert> : <Typography color="text.secondary">Loading…</Typography>}
        </CardContent>
      </Card>
    )
  }

  const scope = sweepScope(projects, spaces)
  const busy = !!running || previewing || starting

  /** Fetches a fresh preview for the ticked scope and shows it. */
  const fetchPreview = async (): Promise<RetentionReport | null> => {
    if (!scope) return null
    setPreviewing(true)
    try {
      const report = await api.previewRetentionSweep(scope)
      setPreview(report)
      setStatus((prev) => (prev ? { ...prev, enabled: report.enabled } : prev))
      return report
    } catch (e) {
      showToast(errorText(e), 'error')
      return null
    } finally {
      setPreviewing(false)
    }
  }

  /** Run now, step one: a fresh preview, so the confirmation states a real count. */
  const askToRun = async () => {
    const report = await fetchPreview()
    if (!report) return
    if (report.would_go_dormant === 0) {
      showToast('Nothing is past its retention: there is nothing to run', 'info')
      return
    }
    setConfirming(true)
  }

  const run = async () => {
    if (!scope) return
    setStarting(true)
    try {
      const next = await api.runRetentionSweep(scope)
      awaiting.current = true
      setStatus(next)
      setPreview(null)
      void refreshRemovals()
    } catch (e) {
      showToast(errorText(e), 'error')
    } finally {
      setStarting(false)
      setConfirming(false)
    }
  }

  const changeScope = (set: (v: boolean) => void) => (e: { target: { checked: boolean } }) => {
    set(e.target.checked)
    setPreview(null)
    setConfirming(false)
  }

  const report = preview ?? status.report
  const going = preview ? split(preview, 'would_go_dormant') : { projects: 0, spaces: 0 }
  const kept = preview?.skipped ?? 0
  const runBlocked = !status.enabled
    ? 'Dormancy is off on this instance, so a sweep only reports. Turn on "Make idle projects dormant" under Dormant projects and save to run it for real.'
    : !scope
      ? 'Tick Projects, Spaces or both.'
      : ''

  return (
    <Card variant="outlined" id={`settings-${SWEEP_SECTION_ID}`} sx={settingsCardSx(false)}>
      <CardContent>
        <Typography variant="subtitle1" gutterBottom>
          Dormancy sweep
        </Typography>
        <Typography variant="caption" color="text.secondary" component="p" sx={{ mb: 1 }}>
          The sweep runs by itself once a day. Run it here to drop the index of everything past its retention right now. Notes,
          memory and handoffs stay, and the next tool call wakes a dormant project.
        </Typography>
        {loadError && (
          <Alert severity="warning" sx={{ mb: 1 }}>
            {loadError}
          </Alert>
        )}

        <Stack direction="row" spacing={2} sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }} useFlexGap>
          <Stack direction="row" spacing={1} sx={{ flexWrap: 'wrap' }} useFlexGap>
            <FormControlLabel
              label="Projects (checkouts not in a space)"
              control={
                <Checkbox
                  size="small"
                  disabled={busy}
                  checked={projects}
                  onChange={changeScope(setProjects)}
                  slotProps={{ input: { 'aria-label': 'Sweep projects' } }}
                />
              }
            />
            <FormControlLabel
              label="Spaces (checkouts inside a space)"
              control={
                <Checkbox
                  size="small"
                  disabled={busy}
                  checked={spaces}
                  onChange={changeScope(setSpaces)}
                  slotProps={{ input: { 'aria-label': 'Sweep spaces' } }}
                />
              }
            />
          </Stack>
          <Stack direction="row" spacing={1}>
            {preview && !confirming && (
              <Button size="small" onClick={() => setPreview(null)}>
                Show last sweep
              </Button>
            )}
            <Button size="small" variant="outlined" disabled={busy || !scope} onClick={() => void fetchPreview()}>
              {previewing ? 'Previewing…' : 'Preview sweep'}
            </Button>
            <Button
              size="small"
              variant="contained"
              color="warning"
              disabled={busy || confirming || !!runBlocked}
              onClick={() => void askToRun()}
            >
              {running && !running.dry_run ? 'Sweep running…' : 'Run sweep now'}
            </Button>
          </Stack>
        </Stack>
        {runBlocked && (
          <Typography variant="body2" color="text.secondary" role="note" sx={{ mt: 0.5 }}>
            {runBlocked}
          </Typography>
        )}

        {confirming && preview && (
          <Alert
            severity="warning"
            sx={{ mt: 1.5 }}
            action={
              <Stack direction="row" spacing={1}>
                <Button size="small" color="inherit" disabled={starting} onClick={() => setConfirming(false)}>
                  Cancel
                </Button>
                <Button size="small" color="warning" variant="contained" disabled={starting} autoFocus onClick={() => void run()}>
                  {starting ? 'Starting…' : `Drop ${count(preview.would_go_dormant, 'index', 'indexes')}`}
                </Button>
              </Stack>
            }
          >
            This drops the index of {count(preview.would_go_dormant, 'project')} now: {going.projects} standalone and {going.spaces} in
            spaces. {kept > 0 ? `${kept} past retention ${kept === 1 ? 'is' : 'are'} kept (in use, or a copy source). ` : ''}
            Notes, memory and handoffs stay. A project that became busy since this preview is skipped.
          </Alert>
        )}

        {running && (
          <Alert severity="info" role="status" sx={{ mt: 1.5 }}>
            {running.dry_run ? 'A preview sweep' : 'A sweep'} ({SCOPE_LABELS[running.scope] ?? running.scope}) has been running since{' '}
            {formatDateTime(running.started_at)}. The result appears here when it finishes.
          </Alert>
        )}
        <DormantRemovals />

        <Box sx={{ mt: 2 }}>
          {report ? (
            <SweepReport report={report} preview={!!preview} />
          ) : (
            <Typography variant="body2" color="text.secondary">
              No sweep has run yet.
            </Typography>
          )}
        </Box>
      </CardContent>
    </Card>
  )
}
