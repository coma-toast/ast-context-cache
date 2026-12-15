import { useEffect, useMemo, useState } from 'react'

import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  Skeleton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  ToggleButton,
  ToggleButtonGroup,
  Tooltip,
  Typography,
} from '@mui/material'

import { api } from '../api/client'
import type { ContextNoteListItem, ContextSessionStory, ContextSessionsResponse, Stats, WeeklyDigest } from '../api/types'
import { useToast } from '../context/ToastContext'
import { chartColors } from '../lib/chartColors'
import { virtualLedger } from '../lib/ledger'
import { CLEANUP_VIEWS, cleanupQuery, fetchFunnel, noteAge, type CleanupView } from '../lib/virtualContext'
import { ConfirmDeleteButton } from './ConfirmDeleteButton'
import { formatStat } from './HealthBar'

const SESSIONS_PREVIEW = 4
/** Rows per cleanup view; the views are for picking what to delete, not for browsing every note. */
const CLEANUP_ROWS = 8
const mono = '"JetBrains Mono", ui-monospace, monospace'

/**
 * Virtual context on the Overview tab. Left: a funnel of notes stored against notes fetched back
 * at least once, which is what a low utilization figure means. Right: cleanup views (never
 * fetched, stale, largest) where notes are ticked, reviewed, then deleted.
 */
export function VirtualContextCard({
  stats,
  digest,
  sessions,
  projectPath,
  onChanged,
}: {
  stats: Stats
  digest: WeeklyDigest | null
  sessions: ContextSessionsResponse | null
  projectPath?: string
  onChanged?: () => void
}) {
  const max = stats.VirtualMaxTokensGlobal
  const capPct = max > 0 ? Math.round(Math.min(100, (stats.VirtualInventoryTokens / max) * 100)) : 0
  return (
    <Card variant="outlined" sx={{ height: '100%' }} data-testid="virtual-context-card">
      <CardContent sx={{ pb: '16px !important' }}>
        <Stack direction="row" spacing={1} sx={{ alignItems: 'baseline', mb: 1.5, flexWrap: 'wrap' }} useFlexGap>
          <Typography variant="subtitle2">Virtual context</Typography>
          <Typography variant="caption" color="text.secondary">
            {formatStat(stats.VirtualInventoryTokens)} tokens stored{max > 0 ? ` · ${capPct}% of the ${formatStat(max)} cap` : ''}
          </Typography>
        </Stack>
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'minmax(0, 5fr) minmax(0, 7fr)' }, gap: 3 }}>
          <Box>
            <FetchFunnelChart stats={stats} digest={digest} />
            <RecentSessions sessions={sessions} />
          </Box>
          <CleanupPanel stats={stats} projectPath={projectPath} onChanged={onChanged} />
        </Box>
      </CardContent>
    </Card>
  )
}

function FunnelBar({ label, value, pct, color, testId }: { label: string; value: number; pct: number; color: string; testId: string }) {
  return (
    <Tooltip title={`${formatStat(value)} ${label} (${pct}% of stored)`} placement="top" arrow>
      <Box sx={{ mb: 0.75 }} data-testid={testId}>
        <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'baseline' }}>
          <Typography variant="caption" color="text.secondary">
            {label}
          </Typography>
          <Typography sx={{ fontFamily: mono, fontSize: 13, fontWeight: 700 }}>
            {formatStat(value)}
            <Typography component="span" variant="caption" color="text.secondary" sx={{ ml: 0.75 }}>
              {pct}%
            </Typography>
          </Typography>
        </Stack>
        <Box sx={{ height: 10, borderRadius: 1, bgcolor: chartColors.track, overflow: 'hidden' }}>
          <Box sx={{ width: `${pct}%`, height: '100%', bgcolor: color, borderRadius: '0 4px 4px 0', transition: 'width 0.35s ease' }} />
        </Box>
      </Box>
    </Tooltip>
  )
}

function FetchFunnelChart({ stats, digest }: { stats: Stats; digest: WeeklyDigest | null }) {
  const funnel = fetchFunnel(stats)
  const ledger = virtualLedger(stats)
  const util = (stats.VirtualUtilPct30d ?? 0).toFixed(0)
  return (
    <Box>
      <Typography variant="overline" color="text.secondary" sx={{ display: 'block', lineHeight: 1.8 }}>
        Fetched back
      </Typography>
      <FunnelBar label={`note${funnel.stored === 1 ? '' : 's'} stored`} value={funnel.stored} pct={funnel.stored > 0 ? 100 : 0} color={chartColors.overlap} testId="funnel-stored" />
      <FunnelBar label="fetched back at least once" value={funnel.fetched} pct={funnel.fetchedPct} color={chartColors.accent} testId="funnel-fetched" />
      <FunnelBar label="never fetched back" value={funnel.neverFetched} pct={funnel.neverFetchedPct} color={chartColors.orange} testId="funnel-never" />
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
        30-day utilization is <strong>{util}%</strong>: tokens fetched back ÷ tokens stored
        {ledger ? ` (${formatStat(ledger.fetched)} of ${formatStat(ledger.stored)}; recall served ${formatStat(ledger.recalled)} more).` : '.'}
        {digest ? ` Last 7 days: ${formatStat(digest.VirtualStored)} stored, ${formatStat(digest.VirtualAccessed)} fetched.` : ''}
      </Typography>
    </Box>
  )
}

function RecentSessions({ sessions }: { sessions: ContextSessionsResponse | null }) {
  const [showAll, setShowAll] = useState(false)
  const rows = sessions?.Sessions ?? []
  const visible = showAll ? rows : rows.slice(0, SESSIONS_PREVIEW)
  return (
    <Box sx={{ mt: 2 }}>
      <Typography variant="overline" color="text.secondary" sx={{ display: 'block', lineHeight: 1.8 }}>
        Recent sessions{sessions ? ` · ${sessions.WindowDays}d` : ''}
      </Typography>
      {!sessions ? (
        <Typography variant="body2" color="text.secondary">
          Loading…
        </Typography>
      ) : rows.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          No store/access activity in this window.
        </Typography>
      ) : (
        <>
          <Stack spacing={0.5}>
            {visible.map((s) => (
              <SessionLine key={s.SessionID} s={s} />
            ))}
          </Stack>
          {rows.length > SESSIONS_PREVIEW && (
            <Button size="small" onClick={() => setShowAll((v) => !v)} sx={{ mt: 0.5, px: 0.5, minWidth: 0 }}>
              {showAll ? 'Show fewer' : `Show all ${rows.length}`}
            </Button>
          )}
        </>
      )}
    </Box>
  )
}

function SessionLine({ s }: { s: ContextSessionStory }) {
  const project = s.ProjectPath ? s.ProjectPath.split('/').filter(Boolean).pop() : ''
  return (
    <Stack direction="row" spacing={1} sx={{ alignItems: 'center', minWidth: 0 }} title={[s.SessionID, s.ProjectPath].filter(Boolean).join('\n')}>
      <Tooltip title={s.FetchedAfterStore ? 'Fetched back after storing' : 'Stored, not fetched back'}>
        <Box sx={{ width: 6, height: 6, borderRadius: '50%', flexShrink: 0, bgcolor: s.FetchedAfterStore ? chartColors.accent : chartColors.overlap }} />
      </Tooltip>
      <Typography noWrap sx={{ fontFamily: mono, fontSize: 12, flex: 1, minWidth: 0 }}>
        {s.SessionID}
        {project && (
          <Typography component="span" color="text.secondary" sx={{ fontFamily: 'inherit', fontSize: 'inherit', ml: 1 }}>
            {project}
          </Typography>
        )}
      </Typography>
      <Chip
        size="small"
        variant="outlined"
        label={`${formatStat(s.NotesCount)} note${s.NotesCount === 1 ? '' : 's'} · ${formatStat(s.VirtualTokensStored)}`}
        sx={{ height: 20, fontSize: 11, flexShrink: 0 }}
      />
    </Stack>
  )
}

function CleanupPanel({ stats, projectPath, onChanged }: { stats: Stats; projectPath?: string; onChanged?: () => void }) {
  const { showToast } = useToast()
  const [view, setView] = useState<CleanupView>('orphans')
  const [items, setItems] = useState<ContextNoteListItem[] | null>(null)
  const [total, setTotal] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [reviewing, setReviewing] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [purging, setPurging] = useState(false)
  const [nonce, setNonce] = useState(0)
  const meta = CLEANUP_VIEWS.find((v) => v.value === view)!
  // Reload when the inventory moves (a store, a delete elsewhere) as well as on our own deletes.
  const inventory = `${stats.VirtualNotesCount}:${stats.VirtualOrphanCount}:${stats.VirtualInventoryTokens}`

  useEffect(() => {
    let cancelled = false
    setError(null)
    api
      .contextNotesList({ ...cleanupQuery(view), project_id: projectPath, per_page: CLEANUP_ROWS, page: 1 })
      .then((res) => {
        if (cancelled) return
        const list = Array.isArray(res.items) ? res.items : []
        setItems(list)
        setTotal(res.total ?? list.length)
        setSelected((prev) => new Set([...prev].filter((ref) => list.some((n) => n.ref === ref))))
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      })
    return () => {
      cancelled = true
    }
  }, [view, projectPath, inventory, nonce])

  const chosen = useMemo(() => (items ?? []).filter((n) => selected.has(n.ref)), [items, selected])
  const chosenTokens = chosen.reduce((n, note) => n + (note.virtual_tokens ?? 0), 0)
  const allTicked = (items?.length ?? 0) > 0 && chosen.length === items!.length

  const toggle = (ref: string) =>
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(ref)) next.delete(ref)
      else next.add(ref)
      return next
    })

  const changeView = (next: CleanupView | null) => {
    if (!next || next === view) return
    setView(next)
    setItems(null)
    setSelected(new Set())
  }

  const deleteChosen = async () => {
    setDeleting(true)
    let done = 0
    let freed = 0
    try {
      for (const note of chosen) {
        const r = await api.contextNoteDelete(note.ref)
        done++
        freed += r.virtual_tokens_freed ?? 0
      }
      showToast(`Deleted ${done} note${done === 1 ? '' : 's'} (${formatStat(freed)} tokens)`, 'success')
    } catch (e) {
      const reason = e instanceof Error ? e.message : 'Delete failed'
      showToast(done > 0 ? `Deleted ${done} of ${chosen.length} notes, then: ${reason}` : reason, 'error')
    } finally {
      setDeleting(false)
      setReviewing(false)
      setSelected(new Set())
      setNonce((n) => n + 1)
      onChanged?.()
    }
  }

  const purgeOrphans = async () => {
    setPurging(true)
    try {
      const r = await api.flushContextOrphans(projectPath)
      const kept = r.kept_recent > 0 ? ` · kept ${r.kept_recent} stored in the last hour` : ''
      showToast(`Deleted ${r.flushed_refs} orphan${r.flushed_refs === 1 ? '' : 's'} (${formatStat(r.virtual_tokens_freed)} tokens)${kept}`, 'success')
      setNonce((n) => n + 1)
      onChanged?.()
    } catch (e) {
      showToast(e instanceof Error ? e.message : 'Orphan purge failed', 'error')
    } finally {
      setPurging(false)
    }
  }

  return (
    <Box data-testid="context-cleanup">
      <Typography variant="overline" color="text.secondary" sx={{ display: 'block', lineHeight: 1.8 }}>
        Clean up
      </Typography>
      <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap', mb: 1 }}>
        <ToggleButtonGroup size="small" exclusive value={view} onChange={(_e, v) => changeView(v as CleanupView | null)} aria-label="Cleanup view">
          {CLEANUP_VIEWS.map((v) => (
            <ToggleButton key={v.value} value={v.value} sx={{ py: 0.25, px: 1, fontSize: 12, textTransform: 'none' }} title={v.hint}>
              {v.label}
              {v.value === view && items ? ` · ${formatStat(total)}` : ''}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Box sx={{ flex: 1 }} />
        <Button size="small" variant="outlined" color="error" disabled={chosen.length === 0 || deleting} onClick={() => setReviewing(true)}>
          Review and delete{chosen.length > 0 ? ` (${chosen.length})` : ''}
        </Button>
      </Stack>
      {error && (
        <Alert severity="error" sx={{ mb: 1 }}>
          {error}
        </Alert>
      )}
      {!items && !error && Array.from({ length: 4 }, (_, i) => <Skeleton key={i} variant="rounded" height={28} sx={{ mb: 0.75 }} />)}
      {items && items.length === 0 && (
        <Typography variant="body2" color="text.secondary">
          {meta.empty}
        </Typography>
      )}
      {items && items.length > 0 && (
        <Table size="small" sx={{ tableLayout: 'fixed', '& td:not(.MuiTableCell-paddingCheckbox), & th:not(.MuiTableCell-paddingCheckbox)': { px: 1, py: 0.25 } }}>
          <TableHead>
            <TableRow>
              <TableCell sx={{ width: 44 }} padding="checkbox">
                <Checkbox
                  size="small"
                  checked={allTicked}
                  indeterminate={chosen.length > 0 && !allTicked}
                  onChange={() => setSelected(allTicked ? new Set() : new Set(items.map((n) => n.ref)))}
                  slotProps={{ input: { 'aria-label': 'Select all listed notes' } }}
                />
              </TableCell>
              <TableCell>Note</TableCell>
              <TableCell sx={{ width: '26%' }}>Session</TableCell>
              <TableCell align="right" sx={{ width: 52 }}>
                Age
              </TableCell>
              <TableCell align="right" sx={{ width: 64 }}>
                Tokens
              </TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {items.map((note) => (
              <TableRow key={note.ref} hover selected={selected.has(note.ref)} onClick={() => toggle(note.ref)} sx={{ cursor: 'pointer', '&:last-child td': { borderBottom: 0 } }} data-testid={`cleanup-note-${note.ref}`}>
                <TableCell padding="checkbox">
                  <Checkbox size="small" checked={selected.has(note.ref)} slotProps={{ input: { 'aria-label': `Select ${note.label || note.ref}` } }} />
                </TableCell>
                <TableCell>
                  <Typography noWrap sx={{ fontSize: 12.5 }} title={`${note.ref}\n${note.snippet}`}>
                    {note.label || note.snippet || note.ref}
                  </Typography>
                </TableCell>
                <TableCell>
                  <Typography noWrap sx={{ fontFamily: mono, fontSize: 11.5, color: 'text.secondary' }} title={note.session_id}>
                    {note.session_id}
                  </Typography>
                </TableCell>
                <TableCell align="right" title={note.created_at}>
                  {noteAge(note.created_at)}
                </TableCell>
                <TableCell align="right">{formatStat(note.virtual_tokens)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {items && total > items.length && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.5 }}>
          Showing {items.length} of {formatStat(total)}. Delete these to see the next ones, or browse every note under Memory → Virtual context.
        </Typography>
      )}
      {view === 'orphans' && stats.VirtualOrphanCount > 0 && (
        <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center', mt: 1 }}>
          <Typography variant="caption" color="text.secondary">
            Or delete every never-fetched note at once (ones stored in the last hour are kept)
          </Typography>
          <ConfirmDeleteButton
            label="orphaned notes"
            tooltip="Delete orphans: notes stored but never fetched back (ones stored in the last hour are kept)"
            disabled={purging}
            onConfirm={() => void purgeOrphans()}
          />
        </Stack>
      )}
      <Dialog open={reviewing} onClose={() => !deleting && setReviewing(false)} aria-labelledby="cleanup-review-title" maxWidth="sm" fullWidth>
        <DialogTitle id="cleanup-review-title">
          Delete {chosen.length} note{chosen.length === 1 ? '' : 's'}?
        </DialogTitle>
        <DialogContent>
          <DialogContentText component="div">
            This frees about {formatStat(chosenTokens)} tokens. A deleted note can't be fetched again, and this can't be undone.
            <Box component="ul" sx={{ pl: 2.5, mb: 0, maxHeight: 260, overflowY: 'auto' }} data-testid="cleanup-review-list">
              {chosen.map((note) => (
                <li key={note.ref}>
                  {note.label || note.snippet || note.ref}{' '}
                  <Box component="span" sx={{ fontFamily: mono, fontSize: 12, color: 'text.secondary' }}>
                    {note.session_id} · {noteAge(note.created_at)} old · {formatStat(note.virtual_tokens)} tokens
                  </Box>
                </li>
              ))}
            </Box>
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setReviewing(false)} disabled={deleting}>
            Cancel
          </Button>
          <Button color="error" variant="contained" disabled={deleting || chosen.length === 0} onClick={() => void deleteChosen()}>
            {deleting ? 'Deleting…' : `Delete ${chosen.length} note${chosen.length === 1 ? '' : 's'}`}
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  )
}
