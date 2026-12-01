import { useCallback, useEffect, useMemo, useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Chip,
  FormControlLabel,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material'

import type {
  RetentionOverview,
  RetentionReport,
  RetentionSettingKey,
  RetentionSettings,
  RetentionSettingsUpdate,
  RetentionStatus,
} from '../api/types'

import { api } from '../api/client'
import { useToast } from '../context/ToastContext'
import { useReportDirty } from '../hooks/useSettingsDraft'
import { settingsCardSx } from '../lib/settingsSections'
import { DormantRemovals } from './RemovalsSection'

/** Section id: the nav chip links to #settings-dormant and reports unsaved edits under it. */
export const DORMANT_SECTION_ID = 'dormant'

/** Rows rendered at once in the projects table; the filter narrows the rest. */
export const MAX_VISIBLE_PROJECTS = 100

const NEVER = 'never'
const MAX_DAYS = 36500
const FALLBACK_DAYS = '30'
const MAX_EVENTS = 10
const ENV_LOCKED_NOTE = 'set by environment variable'

type RetentionKey = Extract<RetentionSettingKey, 'retention_default' | 'retention_pinned' | 'retention_base_clone'>

const RETENTION_FIELDS: { key: RetentionKey; label: string }[] = [
  { key: 'retention_default', label: 'Unpinned projects' },
  { key: 'retention_pinned', label: 'Pinned projects' },
  { key: 'retention_base_clone', label: 'Base clones' },
]

const OUTCOME_LABELS: Record<string, string> = {
  would_go_dormant: 'would go dormant',
  went_dormant: 'went dormant',
  busy: 'kept: in use',
  kept_as_copy_source: 'kept: copy source',
  error: 'error',
}

/** Unsaved edits to the instance settings; the roots are edited as text, one path per line. */
interface SettingsDraftState {
  enabled?: boolean
  retention_default?: string
  retention_pinned?: string
  retention_base_clone?: string
  roots?: string
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e))

const formatDate = (iso?: string) => (iso ? new Date(iso).toLocaleDateString() : '—')
const formatDateTime = (iso?: string) => (iso ? new Date(iso).toLocaleString() : '—')
const days = (n: number | string) => `${n} ${String(n) === '1' ? 'day' : 'days'}`

/** "never" or "30 days". */
const retentionLabel = (retention: string) => (retention === NEVER ? NEVER : days(retention))

/** Where a project's retention comes from, in plain words. */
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

const lastActivityLabel = (s: RetentionStatus) =>
  s.last_activity ? `${formatDateTime(s.last_activity)}${s.last_activity_estimated ? ' (estimated)' : ''}` : '—'

const untilDormantLabel = (s: RetentionStatus) => {
  if (s.retention === NEVER) return NEVER
  if (s.days_until_dormant == null) return '—'
  return s.days_until_dormant <= 0 ? 'due' : days(s.days_until_dormant)
}

/** The message for a retention the server would refuse, or '' when it is fine. */
const retentionProblem = (value: string): string => {
  const v = value.trim().toLowerCase()
  if (v === NEVER) return ''
  const n = Number(v)
  return /^\d+$/.test(v) && n >= 1 && n <= MAX_DAYS ? '' : `Enter a number of days (1 or more) or "${NEVER}"`
}

const parseRoots = (text: string) => text.split('\n').map((l) => l.trim()).filter(Boolean)

const pathCellSx = { fontFamily: 'monospace', fontSize: 12, wordBreak: 'break-all' } as const

/** A default retention: a number of days, or the "never" checkbox. */
const RetentionField = ({
  name,
  label,
  value,
  fallback,
  locked,
  onChange,
}: {
  name: RetentionKey
  label: string
  value: string
  /** The days to show again when "never" is unchecked. */
  fallback: string
  locked: boolean
  onChange: (value: string) => void
}) => {
  const never = value === NEVER
  const problem = retentionProblem(value)
  return (
    <Box>
      <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
        <TextField
          label={`${label} (days)`}
          type="number"
          size="small"
          disabled={locked || never}
          value={never ? '' : value}
          onChange={(e) => onChange(e.target.value)}
          error={!locked && !!problem}
          slotProps={{ htmlInput: { min: 1, max: MAX_DAYS, 'aria-label': name } }}
          sx={{ width: 190 }}
        />
        <FormControlLabel
          label={NEVER}
          control={
            <Checkbox
              size="small"
              disabled={locked}
              checked={never}
              onChange={(e) => onChange(e.target.checked ? NEVER : fallback)}
              slotProps={{ input: { 'aria-label': `${name} never` } }}
            />
          }
        />
      </Stack>
      <Typography variant="caption" color={!locked && problem ? 'error' : 'text.secondary'} sx={{ display: 'block', minHeight: 20 }}>
        {locked ? ENV_LOCKED_NOTE : problem}
      </Typography>
    </Box>
  )
}

/** The "would go dormant" list from one sweep. */
const SweepReport = ({ report, preview }: { report: RetentionReport; preview: boolean }) => {
  const candidates = report.candidates ?? []
  return (
    <Box>
      <Typography variant="body2" sx={{ mb: 1 }}>
        {preview ? 'Preview' : 'Last sweep'} ran {formatDateTime(report.at)} · checked {report.checked}{' '}
        {report.checked === 1 ? 'project' : 'projects'} · {report.would_go_dormant} would go dormant · {report.went_dormant} went
        dormant · {report.skipped} kept
        {preview ? '. Nothing was changed.' : report.enabled ? '.' : '. Report only: nothing was dropped.'}
      </Typography>
      {candidates.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          No project is past its retention.
        </Typography>
      ) : (
        <Box sx={{ overflowX: 'auto' }}>
          <Table size="small" aria-label="Would go dormant">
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
              {candidates.map((c) => (
                <TableRow key={c.project_path}>
                  <TableCell sx={pathCellSx}>{c.project_path}</TableCell>
                  <TableCell>{days(c.idle_days)}</TableCell>
                  <TableCell>{retentionLabel(c.retention)}</TableCell>
                  <TableCell>{sourceLabel(c)}</TableCell>
                  <TableCell>{OUTCOME_LABELS[c.outcome] ?? c.outcome}</TableCell>
                  <TableCell>{c.reason || ''}</TableCell>
                </TableRow>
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

interface DormantProjectsSectionProps {
  /** Changes whenever App reloads settings (WebSocket `settings` panel, saves), so this refetches too. */
  refreshKey?: unknown
}

/**
 * Settings card for dormant projects: the per-instance switch and default retentions, the last
 * sweep's "would go dormant" report, each indexed project's retention, and the dormant projects.
 */
export const DormantProjectsSection = ({ refreshKey }: DormantProjectsSectionProps) => {
  const { showToast } = useToast()
  const [overview, setOverview] = useState<RetentionOverview | null>(null)
  const [loadError, setLoadError] = useState('')
  const [draft, setDraft] = useState<SettingsDraftState>({})
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [preview, setPreview] = useState<RetentionReport | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [filter, setFilter] = useState('')
  const [rowDrafts, setRowDrafts] = useState<Record<string, string>>({})
  const [rowErrors, setRowErrors] = useState<Record<string, string>>({})
  const [rowBusy, setRowBusy] = useState<Record<string, boolean>>({})

  const load = useCallback(async () => {
    try {
      setOverview(await api.retention())
      setLoadError('')
    } catch (e) {
      setLoadError(errorText(e))
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load, refreshKey])

  const settings = overview?.settings
  const locked = useMemo(() => new Set(overview?.env_locked ?? []), [overview])

  /** The edits that differ from what is saved, leaving out anything an environment variable sets. */
  const changes = useMemo((): RetentionSettingsUpdate => {
    const out: RetentionSettingsUpdate = {}
    if (!settings) return out
    if (draft.enabled !== undefined && draft.enabled !== settings.enabled && !locked.has('enabled')) out.enabled = draft.enabled
    for (const { key } of RETENTION_FIELDS) {
      const v = draft[key]?.trim().toLowerCase()
      if (v !== undefined && v !== settings[key] && !locked.has(key)) out[key] = v
    }
    if (draft.roots !== undefined && !locked.has('base_clone_roots')) {
      const roots = parseRoots(draft.roots)
      if (roots.join('\n') !== (settings.base_clone_roots ?? []).join('\n')) out.base_clone_roots = roots
    }
    return out
  }, [draft, settings, locked])

  const dirty = Object.keys(changes).length > 0
  useReportDirty(DORMANT_SECTION_ID, dirty)

  const filtered = useMemo(() => {
    const all = overview?.projects ?? []
    const q = filter.trim().toLowerCase()
    return q ? all.filter((p) => p.project_path.toLowerCase().includes(q)) : all
  }, [overview, filter])
  const visible = filtered.slice(0, MAX_VISIBLE_PROJECTS)

  if (!overview || !settings) {
    return (
      <Card variant="outlined" id={`settings-${DORMANT_SECTION_ID}`} sx={settingsCardSx(false)}>
        <CardContent>
          <Typography variant="subtitle1" gutterBottom>
            Dormant projects
          </Typography>
          {loadError ? <Alert severity="error">{loadError}</Alert> : <Typography color="text.secondary">Loading…</Typography>}
        </CardContent>
      </Card>
    )
  }

  const enabled = locked.has('enabled') ? settings.enabled : (draft.enabled ?? settings.enabled)
  const retentionValue = (key: RetentionKey) => (locked.has(key) ? settings[key] : (draft[key] ?? settings[key]))
  const rootsLocked = locked.has('base_clone_roots')
  const rootsValue = rootsLocked ? settings.base_clone_roots.join('\n') : (draft.roots ?? (settings.base_clone_roots ?? []).join('\n'))
  const invalid = RETENTION_FIELDS.some(({ key }) => !locked.has(key) && retentionProblem(retentionValue(key)) !== '')

  const save = async () => {
    setSaving(true)
    setSaveError('')
    try {
      const res = await api.saveRetentionSettings(changes)
      setOverview((prev) => (prev ? { ...prev, settings: res.settings as RetentionSettings, env_locked: res.env_locked } : prev))
      setDraft({})
      showToast('Dormant projects settings saved', 'success')
      void load()
    } catch (e) {
      setSaveError(errorText(e))
    } finally {
      setSaving(false)
    }
  }

  const runPreview = async () => {
    setPreviewing(true)
    try {
      setPreview(await api.previewRetentionSweep())
    } catch (e) {
      showToast(errorText(e), 'error')
    } finally {
      setPreviewing(false)
    }
  }

  /** Sets one project's retention: days, "never", or "default" to follow the defaults again. */
  const setProjectRetention = async (path: string, value: string) => {
    setRowBusy((prev) => ({ ...prev, [path]: true }))
    setRowErrors((prev) => ({ ...prev, [path]: '' }))
    try {
      const res = await api.setRetention(path, value)
      setOverview((prev) =>
        prev
          ? { ...prev, projects: (prev.projects ?? []).map((p) => (p.project_path === path ? { ...p, ...res.project } : p)) }
          : prev,
      )
      setRowDrafts((prev) => ({ ...prev, [path]: '' }))
      showToast(value === 'default' ? 'Retention back to the default' : `Retention set to ${retentionLabel(value)}`, 'success')
      void load()
    } catch (e) {
      setRowErrors((prev) => ({ ...prev, [path]: errorText(e) }))
    } finally {
      setRowBusy((prev) => ({ ...prev, [path]: false }))
    }
  }

  const projects = overview.projects ?? []
  const report = preview ?? overview.report
  const dormant = overview.dormant ?? []
  const events = (overview.events ?? []).slice(0, MAX_EVENTS)

  return (
    <Card variant="outlined" id={`settings-${DORMANT_SECTION_ID}`} sx={settingsCardSx(dirty)}>
      <CardContent>
        <Typography variant="subtitle1" gutterBottom>
          Dormant projects
        </Typography>
        <Typography variant="caption" color="text.secondary" component="p" sx={{ mb: 1.5 }}>
          A project with no activity (a file change or a tool call) for its retention goes dormant. Going dormant drops only its
          index; its notes, memory and handoffs stay. The next tool call wakes it with a background re-index.
        </Typography>
        {loadError && (
          <Alert severity="warning" sx={{ mb: 1.5 }}>
            {loadError}
          </Alert>
        )}

        <FormControlLabel
          label="Make idle projects dormant"
          control={
            <Switch
              size="small"
              disabled={locked.has('enabled')}
              checked={enabled}
              onChange={(e) => setDraft((d) => ({ ...d, enabled: e.target.checked }))}
              slotProps={{ input: { 'aria-label': 'enabled' } }}
            />
          }
        />
        {locked.has('enabled') && (
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
            {ENV_LOCKED_NOTE}
          </Typography>
        )}
        {!enabled && (
          <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
            Report only: the daily sweep lists what would go dormant and drops nothing.
          </Typography>
        )}

        <Typography variant="subtitle2" sx={{ mt: 1.5, mb: 1 }}>
          Default retention
        </Typography>
        <Stack direction="row" spacing={3} sx={{ flexWrap: 'wrap' }} useFlexGap>
          {RETENTION_FIELDS.map(({ key, label }) => (
            <RetentionField
              key={key}
              name={key}
              label={label}
              value={retentionValue(key)}
              fallback={settings[key] === NEVER ? FALLBACK_DAYS : settings[key]}
              locked={locked.has(key)}
              onChange={(v) => setDraft((d) => ({ ...d, [key]: v }))}
            />
          ))}
        </Stack>
        <TextField
          label="Extra base-clone folders"
          multiline
          minRows={2}
          fullWidth
          size="small"
          disabled={rootsLocked}
          value={rootsValue}
          placeholder="/srv/clones"
          helperText={rootsLocked ? ENV_LOCKED_NOTE : 'One absolute path per line. Projects under these folders count as base clones.'}
          onChange={(e) => setDraft((d) => ({ ...d, roots: e.target.value }))}
          slotProps={{ htmlInput: { 'aria-label': 'base_clone_roots' } }}
          sx={{ mt: 1 }}
        />
        {saveError && (
          <Alert severity="error" sx={{ mt: 1.5 }}>
            {saveError}
          </Alert>
        )}
        <Stack direction="row" spacing={1} sx={{ mt: 2, alignItems: 'center', justifyContent: 'flex-end', flexWrap: 'wrap' }} useFlexGap>
          {dirty && <Chip label="Unsaved changes" color="warning" size="small" variant="outlined" />}
          <Button
            size="small"
            disabled={!dirty || saving}
            aria-label="Discard Dormant projects changes"
            onClick={() => {
              setDraft({})
              setSaveError('')
            }}
          >
            Discard
          </Button>
          <Button size="small" variant="contained" disabled={!dirty || saving || invalid} aria-label="Save Dormant projects" onClick={() => void save()}>
            {saving ? 'Saving…' : 'Save'}
          </Button>
        </Stack>

        <Stack direction="row" spacing={1} sx={{ mt: 3, mb: 1, alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }} useFlexGap>
          <Typography variant="subtitle2">Would go dormant</Typography>
          <Stack direction="row" spacing={1}>
            {preview && (
              <Button size="small" onClick={() => setPreview(null)}>
                Show last sweep
              </Button>
            )}
            <Button size="small" variant="outlined" disabled={previewing} onClick={() => void runPreview()}>
              {previewing ? 'Previewing…' : 'Preview sweep now'}
            </Button>
          </Stack>
        </Stack>
        {report ? (
          <SweepReport report={report} preview={!!preview} />
        ) : (
          <Typography variant="body2" color="text.secondary">
            No sweep has run yet.
          </Typography>
        )}

        <DormantRemovals />

        <Typography variant="subtitle2" sx={{ mt: 3, mb: 1 }}>
          Indexed projects
        </Typography>
        {projects.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No indexed projects.
          </Typography>
        ) : (
          <>
            <TextField
              size="small"
              fullWidth
              placeholder="Filter projects by path…"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              slotProps={{ htmlInput: { 'aria-label': 'Filter projects' } }}
              sx={{ mb: 1 }}
            />
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
              Showing {visible.length} of {filtered.length}
              {filtered.length !== projects.length ? ` (${projects.length} indexed)` : ''}
              {filtered.length > visible.length ? '. Filter to narrow the list.' : ''}
            </Typography>
            <Box sx={{ overflowX: 'auto' }}>
              <Table size="small" aria-label="Indexed projects">
                <TableHead>
                  <TableRow>
                    <TableCell>Project</TableCell>
                    <TableCell>Retention</TableCell>
                    <TableCell>Last activity</TableCell>
                    <TableCell>Dormant in</TableCell>
                    <TableCell>Change retention</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {visible.map((p) => {
                    const path = p.project_path
                    const value = rowDrafts[path] ?? ''
                    const busy = !!rowBusy[path]
                    const problem = value.trim() ? retentionProblem(value) : ''
                    return (
                      <TableRow key={path}>
                        <TableCell sx={pathCellSx}>{path}</TableCell>
                        <TableCell>
                          {retentionLabel(p.retention)}
                          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                            {sourceLabel(p)}
                          </Typography>
                        </TableCell>
                        <TableCell>{lastActivityLabel(p)}</TableCell>
                        <TableCell>{untilDormantLabel(p)}</TableCell>
                        <TableCell>
                          <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center' }}>
                            <TextField
                              size="small"
                              placeholder="days or never"
                              disabled={busy}
                              value={value}
                              error={!!problem || !!rowErrors[path]}
                              onChange={(e) => setRowDrafts((prev) => ({ ...prev, [path]: e.target.value }))}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' && value.trim() && !problem) void setProjectRetention(path, value.trim().toLowerCase())
                              }}
                              slotProps={{ htmlInput: { 'aria-label': `Retention for ${path}` } }}
                              sx={{ width: 130 }}
                            />
                            <Button
                              size="small"
                              disabled={busy || !value.trim() || !!problem}
                              aria-label={`Set retention for ${path}`}
                              onClick={() => void setProjectRetention(path, value.trim().toLowerCase())}
                            >
                              Set
                            </Button>
                            <Button
                              size="small"
                              disabled={busy || p.source !== 'explicit'}
                              aria-label={`Use default retention for ${path}`}
                              onClick={() => void setProjectRetention(path, 'default')}
                              sx={{ whiteSpace: 'nowrap' }}
                            >
                              Use default
                            </Button>
                          </Stack>
                          {(problem || rowErrors[path]) && (
                            <Typography variant="caption" color="error" sx={{ display: 'block' }}>
                              {problem || rowErrors[path]}
                            </Typography>
                          )}
                        </TableCell>
                      </TableRow>
                    )
                  })}
                </TableBody>
              </Table>
            </Box>
          </>
        )}

        <Typography variant="subtitle2" sx={{ mt: 3 }}>
          Dormant projects
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
          Wakes on its next tool call.
        </Typography>
        {dormant.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No dormant projects.
          </Typography>
        ) : (
          <Box sx={{ overflowX: 'auto' }}>
            <Table size="small" aria-label="Dormant projects">
              <TableHead>
                <TableRow>
                  <TableCell>Project</TableCell>
                  <TableCell>Dormant since</TableCell>
                  <TableCell>Retention</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {dormant.map((d) => (
                  <TableRow key={d.project_path}>
                    <TableCell sx={pathCellSx}>{d.project_path}</TableCell>
                    <TableCell>{formatDateTime(d.dormant_since)}</TableCell>
                    <TableCell>
                      {retentionLabel(d.retention)}
                      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                        {sourceLabel(d)}
                      </Typography>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </Box>
        )}

        {events.length > 0 && (
          <>
            <Typography variant="subtitle2" sx={{ mt: 3, mb: 0.5 }}>
              Recent changes
            </Typography>
            {events.map((ev) => (
              <Typography key={ev.id} variant="caption" color="text.secondary" sx={{ display: 'block', wordBreak: 'break-all' }}>
                {formatDateTime(ev.at)} · {ev.event.replace(/_/g, ' ')} · {ev.project_path}
                {ev.detail ? ` · ${ev.detail}` : ''}
                {ev.actor || ev.via ? ` · ${[ev.actor, ev.via].filter(Boolean).join(' via ')}` : ''}
              </Typography>
            ))}
          </>
        )}
      </CardContent>
    </Card>
  )
}
