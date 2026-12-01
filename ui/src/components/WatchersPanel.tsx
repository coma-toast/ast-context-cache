import {
  Box,
  Card,
  CardContent,
  IconButton,
  Pagination,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material'
import CheckIcon from '@mui/icons-material/Check'
import CloseIcon from '@mui/icons-material/Close'
import EditIcon from '@mui/icons-material/Edit'
import PauseIcon from '@mui/icons-material/Pause'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'
import PlaylistPlayIcon from '@mui/icons-material/PlaylistPlay'
import RefreshIcon from '@mui/icons-material/Refresh'
import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { WatcherInfo } from '../api/types'
import { useToast } from '../context/ToastContext'
import { refreshRemovals, useActiveRemoval } from '../hooks/useRemovals'
import { chartColors } from '../lib/chartColors'
import { ConfirmDeleteButton, FULL_DELETE_CONFIRM, FULL_DELETE_LABEL } from './ConfirmDeleteButton'
import { ProjectRemovalStatus } from './RemovalsSection'
import { flattenSpaceWatchers, groupWatchers } from '../lib/watcherGroups'

const PAGE_SIZE = 8

export function WatchersPanel({ watchers, onRefresh }: { watchers: WatcherInfo[]; onRefresh?: () => void }) {
  const active = watchers.filter((w) => w.Active).length
  const { local, spaces } = groupWatchers(watchers)
  const spaceFlat = flattenSpaceWatchers(spaces)
  const showSpaces = spaceFlat.length > 0

  return (
    <Card variant="outlined">
      <CardContent>
        <Typography variant="subtitle2" gutterBottom>
          File watchers ({active}/{watchers.length} active)
        </Typography>
        {watchers.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No active watchers
          </Typography>
        ) : (
          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: '1fr', md: showSpaces ? '1fr 1fr' : '1fr' },
              gap: 2,
              alignItems: 'start',
            }}
          >
            <WatcherSubCard title="Projects" items={local} onRefresh={onRefresh} />
            {showSpaces && <WatcherSubCard title="Spaces" entries={spaceFlat} onRefresh={onRefresh} reconcilable />}
          </Box>
        )}
      </CardContent>
    </Card>
  )
}

function WatcherSubCard({
  title,
  items,
  entries,
  onRefresh,
  reconcilable,
}: {
  title: string
  items?: WatcherInfo[]
  entries?: { watcher: WatcherInfo; groupKey: string; groupLabel: string }[]
  onRefresh?: () => void
  /** WTG spaces are ephemeral — offer a one-click reconcile against disk. */
  reconcilable?: boolean
}) {
  const { showToast } = useToast()
  const [reconciling, setReconciling] = useState(false)

  const reconcile = async () => {
    setReconciling(true)
    try {
      const result = await api.reconcileSpaces()
      const n = result.purged?.length ?? 0
      showToast(n > 0 ? `Reconciled: dropped the index of ${n} project(s) whose folder is gone; their notes and memory are kept` : 'Reconciled: nothing to drop', 'success')
      onRefresh?.()
    } catch (e) {
      showToast(e instanceof Error ? e.message : 'Reconcile failed', 'error')
    } finally {
      setReconciling(false)
    }
  }

  const rows =
    entries ??
    (items || []).map((watcher) => ({
      watcher,
      groupKey: 'local',
      groupLabel: '',
    }))
  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const [page, setPage] = useState(1)

  useEffect(() => {
    setPage((p) => Math.min(p, pageCount))
  }, [pageCount])

  const slice = rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE)
  const range =
    rows.length === 0 ? '0' : `${(page - 1) * PAGE_SIZE + 1}–${Math.min(page * PAGE_SIZE, rows.length)} of ${rows.length}`

  return (
    <Card variant="outlined" sx={{ bgcolor: 'background.default' }}>
      <CardContent sx={{ '&:last-child': { pb: 2 } }}>
        <Stack direction="row" spacing={1} sx={{ alignItems: 'center', justifyContent: 'space-between', mb: 1 }}>
          <Stack direction="row" sx={{ alignItems: 'baseline' }} spacing={0.75}>
            <Typography variant="caption" color="text.secondary" sx={{ textTransform: 'uppercase', letterSpacing: 0.6, fontWeight: 600 }}>
              {title}
            </Typography>
            {reconcilable && (
              <Tooltip title="Reconcile with disk: drops the index of space projects whose folder is gone, with no confirmation. Their notes and memory are kept.">
                <span>
                  <IconButton size="small" aria-label="Refresh spaces" disabled={reconciling} onClick={() => void reconcile()}>
                    <RefreshIcon fontSize="inherit" />
                  </IconButton>
                </span>
              </Tooltip>
            )}
          </Stack>
          <Typography variant="caption" color="text.secondary">
            {range}
          </Typography>
        </Stack>
        {rows.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            None
          </Typography>
        ) : (
          <>
            <Stack spacing={0.75}>
              {slice.map((entry, i) => {
                const showGroup = Boolean(entry.groupLabel) && (i === 0 || slice[i - 1].groupKey !== entry.groupKey)
                return (
                  <Box key={entry.watcher.ProjectPath}>
                    {showGroup && <SpaceGroupHeader space={entry.groupLabel} first={i === 0} onRefresh={onRefresh} />}
                    <WatcherRow watcher={entry.watcher} onRefresh={onRefresh} />
                  </Box>
                )
              })}
            </Stack>
            {pageCount > 1 && (
              <Stack direction="row" sx={{ justifyContent: 'center', mt: 1.5 }}>
                <Pagination
                  size="small"
                  color="primary"
                  count={pageCount}
                  page={page}
                  onChange={(_, p) => setPage(p)}
                  siblingCount={0}
                  boundaryCount={1}
                />
              </Stack>
            )}
          </>
        )}
      </CardContent>
    </Card>
  )
}

/** Space name plus a one-click "watch every repo in this space" action. */
function SpaceGroupHeader({ space, first, onRefresh }: { space: string; first: boolean; onRefresh?: () => void }) {
  const { showToast } = useToast()
  const [busy, setBusy] = useState(false)

  const startAll = async () => {
    if (busy) return
    setBusy(true)
    try {
      const res = await api.startWatcherSpace(space)
      const started = res.started?.length ?? 0
      const running = res.already_running?.length ?? 0
      const failed = res.errors?.length ?? 0
      const parts = [`Started ${started} in ${space}`]
      if (running) parts.push(`${running} already running`)
      if (failed) parts.push(`${failed} failed`)
      showToast(parts.join(' · '), failed ? 'error' : 'success')
      onRefresh?.()
    } catch (e) {
      showToast(e instanceof Error ? e.message : `Start ${space} failed`, 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center', mb: 0.5, mt: first ? 0 : 1 }}>
      <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>
        {space}
      </Typography>
      <Tooltip title={`Start watchers on every repo in ${space}`}>
        <span>
          <IconButton size="small" aria-label={`Start all watchers in ${space}`} disabled={busy} onClick={() => void startAll()}>
            <PlaylistPlayIcon fontSize="inherit" />
          </IconButton>
        </span>
      </Tooltip>
    </Stack>
  )
}

function WatcherRow({ watcher, onRefresh }: { watcher: WatcherInfo; onRefresh?: () => void }) {
  const { showToast } = useToast()
  const [busy, setBusy] = useState<string | null>(null)
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(watcher.Label || watcher.Name || '')
  const label = watcher.Label || watcher.Name || watcher.ProjectPath

  useEffect(() => {
    if (!editing) setDraft(watcher.Label || watcher.Name || '')
  }, [watcher.Label, watcher.Name, editing])

  const removing = useActiveRemoval(watcher.ProjectPath) != null

  const run = async (action: string, fn: () => Promise<unknown>, okMsg: string) => {
    if (busy) return
    setBusy(action)
    try {
      await fn()
      showToast(okMsg, 'success')
      onRefresh?.()
    } catch (e) {
      showToast(e instanceof Error ? e.message : `${action} failed`, 'error')
    } finally {
      setBusy(null)
    }
  }

  const saveLabel = async () => {
    const next = draft.trim()
    if (next === label) {
      setEditing(false)
      return
    }
    await run('rename', () => api.setProjectLabel(watcher.ProjectPath, next), next ? `Renamed to ${next}` : `Reset name for ${label}`)
    setEditing(false)
  }

  if (editing) {
    return (
      <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center', py: 0.25, px: 0.5 }}>
        <TextField
          size="small"
          fullWidth
          autoFocus
          value={draft}
          placeholder={watcher.Name || 'Display name'}
          helperText="Clear to restore auto name"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault()
              void saveLabel()
            }
            if (e.key === 'Escape') setEditing(false)
          }}
        />
        <IconButton size="small" aria-label="Save name" disabled={busy != null} onClick={() => void saveLabel()} color="primary">
          <CheckIcon fontSize="inherit" />
        </IconButton>
        <IconButton size="small" aria-label="Cancel rename" disabled={busy != null} onClick={() => setEditing(false)}>
          <CloseIcon fontSize="inherit" />
        </IconButton>
      </Stack>
    )
  }

  return (
    <Box
      sx={{
        display: 'flex',
        alignItems: 'center',
        gap: 1,
        minWidth: 0,
        py: 0.5,
        px: 0.75,
        borderRadius: 1,
        opacity: watcher.Active ? 1 : 0.72,
        '&:hover .watcher-actions, &:focus-within .watcher-actions': { opacity: 1 },
      }}
      title={watcher.ProjectPath}
    >
      <Box
        sx={{
          width: 8,
          height: 8,
          borderRadius: '50%',
          flexShrink: 0,
          bgcolor: watcher.Active ? chartColors.green : chartColors.track,
        }}
      />
      <Typography variant="body2" sx={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
        {label}
        {watcher.LinkedCount > 0 ? ` · ${watcher.LinkedCount} linked` : ''}
      </Typography>
      <ProjectRemovalStatus path={watcher.ProjectPath} compact />
      <Stack className="watcher-actions" direction="row" spacing={0} sx={{ opacity: { xs: 1, md: 0.35 }, transition: 'opacity 0.15s', flexShrink: 0 }}>
        <Tooltip title="Edit display name">
          <span>
            <IconButton
              size="small"
              aria-label={`Rename ${label}`}
              disabled={busy != null}
              onClick={() => {
                setDraft(label)
                setEditing(true)
              }}
            >
              <EditIcon fontSize="inherit" />
            </IconButton>
          </span>
        </Tooltip>
        <Tooltip title="Re-index project and queue embeddings">
          <span>
            <IconButton
              size="small"
              aria-label={`Re-index ${label}`}
              disabled={busy != null}
              onClick={() => run('index', () => api.indexProject(watcher.ProjectPath), `Indexed ${label}`)}
            >
              <RefreshIcon fontSize="inherit" />
            </IconButton>
          </span>
        </Tooltip>
        {watcher.Active ? (
          <Tooltip title="Pause watcher">
            <span>
              <IconButton
                size="small"
                aria-label={`Pause ${label}`}
                disabled={busy != null}
                onClick={() => run('stop', () => api.stopWatcher(watcher.ProjectPath), `Paused ${label}`)}
              >
                <PauseIcon fontSize="inherit" />
              </IconButton>
            </span>
          </Tooltip>
        ) : (
          <Tooltip title="Start watcher">
            <span>
              <IconButton
                size="small"
                aria-label={`Start ${label}`}
                disabled={busy != null}
                onClick={() => run('start', () => api.startWatcher(watcher.ProjectPath), `Started ${label}`)}
              >
                <PlayArrowIcon fontSize="inherit" />
              </IconButton>
            </span>
          </Tooltip>
        )}
        <ConfirmDeleteButton
          label={label}
          tooltip={FULL_DELETE_LABEL}
          confirmHint={FULL_DELETE_CONFIRM}
          disabled={busy != null || removing}
          onConfirm={() =>
            void run(
              'delete',
              async () => {
                // The delete runs in the background; the row shows its progress until it is gone.
                await api.deleteWatcher(watcher.ProjectPath)
                await refreshRemovals()
              },
              `Delete of ${label} started`,
            )
          }
        />
      </Stack>
    </Box>
  )
}
