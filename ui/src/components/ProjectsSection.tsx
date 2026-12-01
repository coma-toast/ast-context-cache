import { Fragment, useEffect, useMemo, useState, type MouseEvent } from 'react'
import {
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Collapse,
  Divider,
  FormControl,
  IconButton,
  InputLabel,
  Menu,
  MenuItem,
  Pagination,
  Select,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TableSortLabel,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material'
import ExpandLessIcon from '@mui/icons-material/ExpandLess'
import MoreHorizIcon from '@mui/icons-material/MoreHoriz'
import PushPinIcon from '@mui/icons-material/PushPin'
import StickyNote2OutlinedIcon from '@mui/icons-material/StickyNote2Outlined'

import { api, formatNum } from '../api/client'
import type { Project, RetentionStatus, SettingsData } from '../api/types'
import { useToast } from '../context/ToastContext'
import {
  buildProjectRows,
  filterProjectRows,
  formatLastActive,
  formatRetention,
  sortProjectRows,
  type ProjectRow,
  type ProjectSortKey,
  type SortDir,
} from '../lib/projectsTable'
import { refreshRemovals, useRemovals } from '../hooks/useRemovals'
import { ConfirmDeleteButton, FULL_DELETE_CONFIRM, FULL_DELETE_LABEL } from './ConfirmDeleteButton'
import { ProjectRemovalStatus } from './RemovalsSection'

/** Rows per page of the Projects table. */
export const PROJECTS_PAGE_SIZE = 25

const COLUMNS: { key: ProjectSortKey; label: string; numeric?: boolean; firstDir: SortDir }[] = [
  { key: 'name', label: 'Name', firstDir: 'asc' },
  { key: 'symbols', label: 'Symbols', numeric: true, firstDir: 'desc' },
  { key: 'files', label: 'Files', numeric: true, firstDir: 'desc' },
  { key: 'queries', label: 'Queries', numeric: true, firstDir: 'desc' },
  { key: 'retention', label: 'Retention', firstDir: 'asc' },
  { key: 'last', label: 'Last active', firstDir: 'desc' },
]

const mono = { fontFamily: 'monospace' } as const

/**
 * Settings → Projects: one line per indexed project, sortable, pinned first and empty last. The
 * row menu and the detail panel under a row hold everything else: rename, pin, pinned note,
 * excludes, subproject links, reset and delete. Delete sits apart and asks for confirmation.
 */
export function ProjectsSection({ data, onRefresh }: { data: SettingsData; onRefresh: () => void | Promise<void> }) {
  const { showToast } = useToast()
  const [search, setSearch] = useState('')
  const [page, setPage] = useState(1)
  const [sort, setSort] = useState<{ key: ProjectSortKey; dir: SortDir }>({ key: 'name', dir: 'asc' })
  const [open, setOpen] = useState<string | null>(null)
  const [menu, setMenu] = useState<{ anchor: HTMLElement; path: string } | null>(null)
  const [pending, setPending] = useState<Record<string, boolean>>({})
  const [renaming, setRenaming] = useState<Record<string, string>>({})
  const [notes, setNotes] = useState<Record<string, string>>({})
  const [excludeEdits, setExcludeEdits] = useState<Record<string, string>>({})
  const [linkChild, setLinkChild] = useState<Record<string, string>>({})
  const [retention, setRetention] = useState<RetentionStatus[]>([])
  const [now] = useState(() => Date.now())
  const removals = useRemovals()
  /** Projects whose index is being removed, or is queued to be: their Reset and Delete wait. */
  const removing = useMemo(() => new Set((removals?.active ?? []).map((r) => r.project_path)), [removals])

  // Retention and last activity come from the dormancy API; the table works without them.
  useEffect(() => {
    let cancelled = false
    api
      .retention()
      .then((r) => {
        if (!cancelled) setRetention(r?.projects ?? [])
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [data])

  const projects = useMemo(() => data.Projects || [], [data.Projects])
  const rows = useMemo(
    () => sortProjectRows(filterProjectRows(buildProjectRows(projects, data.ProjectIndexExcludes, retention), search), sort.key, sort.dir),
    [projects, data.ProjectIndexExcludes, retention, search, sort],
  )
  const pageCount = Math.max(1, Math.ceil(rows.length / PROJECTS_PAGE_SIZE))
  const current = Math.min(page, pageCount)
  const paged = rows.slice((current - 1) * PROJECTS_PAGE_SIZE, current * PROJECTS_PAGE_SIZE)
  const menuRow = menu ? rows.find((r) => r.project.Path === menu.path) : undefined

  const drop = (prev: Record<string, string>, path: string) => {
    const { [path]: _drop, ...rest } = prev
    return rest
  }

  // Disables a row's actions for the duration of its own request, so a second click (or one that
  // lands while the list is mid-refresh) can't fire against a row that just moved.
  const run = async (path: string, done: string, action: () => Promise<unknown>, after?: () => void) => {
    setPending((prev) => ({ ...prev, [path]: true }))
    try {
      await action()
      after?.()
      showToast(done, 'success')
      void onRefresh()
    } catch (e) {
      showToast(String(e), 'error')
    } finally {
      setPending((prev) => {
        const { [path]: _drop, ...rest } = prev
        return rest
      })
    }
  }

  const togglePin = (p: Project) => run(p.Path, p.Pinned ? 'Unpinned' : 'Pinned', () => api.pinProject(p.Path, !p.Pinned))
  const reset = (row: ProjectRow) => {
    if (removing.has(row.project.Path)) return
    if (!confirm(`Reset ${row.label}? This drops its index so it is rebuilt from disk. Its notes, memory and handoffs are kept.`)) return
    void run(row.project.Path, 'Reset', () => api.resetProject(row.project.Path))
  }
  const saveName = (path: string) => {
    const next = (renaming[path] ?? '').trim()
    void run(path, next ? 'Name updated' : 'Name reset to auto', () => api.setProjectLabel(path, next), () => setRenaming((prev) => drop(prev, path)))
  }
  const saveNote = (path: string) =>
    run(path, 'Pinned note saved', () => api.savePinnedNote(path, notes[path] ?? '', 'user'), () => setNotes((prev) => drop(prev, path)))
  const saveExcludes = (path: string) => {
    const patterns = (excludeEdits[path] ?? '').split('\n').map((l) => l.trim()).filter(Boolean)
    void run(
      path,
      patterns.length ? 'Excludes saved; matching indexed files are being purged' : 'Excludes cleared',
      () => api.setProjectExcludes(path, patterns),
      () => setExcludeEdits((prev) => drop(prev, path)),
    )
  }
  const linkable = (parent: Project) =>
    projects.filter((p) => p.Path !== parent.Path && p.LinkedParent === '' && !parent.LinkedChildren?.includes(p.Path))

  const openMenu = (e: MouseEvent<HTMLElement>, path: string) => setMenu({ anchor: e.currentTarget, path })
  const fromMenu = (action: (row: ProjectRow) => void) => () => {
    const row = menuRow
    setMenu(null)
    if (row) action(row)
  }
  const startRename = (row: ProjectRow) => {
    setOpen(row.project.Path)
    setRenaming((prev) => ({ ...prev, [row.project.Path]: row.project.Label || row.project.Name || '' }))
  }
  const startExcludes = (row: ProjectRow) => {
    setOpen(row.project.Path)
    setExcludeEdits((prev) => (row.project.Path in prev ? prev : { ...prev, [row.project.Path]: row.excludes.join('\n') }))
  }
  const onSort = (key: ProjectSortKey, firstDir: SortDir) =>
    setSort((prev) => (prev.key === key ? { key, dir: prev.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: firstDir }))

  const detail = (row: ProjectRow) => {
    const p = row.project
    const busy = !!pending[p.Path]
    const noteValue = notes[p.Path] ?? p.PinnedNote ?? ''
    const noteDirty = p.Path in notes && notes[p.Path] !== (p.PinnedNote ?? '')
    const editingExcludes = p.Path in excludeEdits
    const children = linkable(p)
    return (
      <Box sx={{ py: 1.5 }} data-testid="project-detail">
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'minmax(0, 1fr) minmax(0, 1fr)' }, gap: 3 }}>
          <Box>
            {p.Path in renaming && (
              <Stack direction="row" spacing={1} sx={{ mb: 2, alignItems: 'flex-start' }}>
                <TextField
                  label="Display name"
                  size="small"
                  fullWidth
                  autoFocus
                  value={renaming[p.Path]}
                  placeholder={p.Name || 'Display name'}
                  helperText="Clear to restore the automatic name"
                  onChange={(e) => setRenaming((prev) => ({ ...prev, [p.Path]: e.target.value }))}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      saveName(p.Path)
                    }
                    if (e.key === 'Escape') setRenaming((prev) => drop(prev, p.Path))
                  }}
                />
                <Button size="small" variant="contained" disabled={busy} onClick={() => saveName(p.Path)} sx={{ mt: 0.5 }}>
                  Save name
                </Button>
                <Button size="small" onClick={() => setRenaming((prev) => drop(prev, p.Path))} sx={{ mt: 0.5 }}>
                  Cancel
                </Button>
              </Stack>
            )}
            <TextField
              label="Pinned note"
              size="small"
              fullWidth
              multiline
              minRows={3}
              value={noteValue}
              helperText="Given to agents at the start of a session in this project. Max 500 tokens."
              onChange={(e) => setNotes((prev) => ({ ...prev, [p.Path]: e.target.value }))}
            />
            <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
              <Button size="small" variant="contained" disabled={busy || !noteDirty} onClick={() => void saveNote(p.Path)}>
                Save note
              </Button>
              <Button size="small" disabled={!noteDirty} onClick={() => setNotes((prev) => drop(prev, p.Path))}>
                Discard
              </Button>
            </Stack>
          </Box>
          <Box>
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
              Excludes ({row.excludes.length})
            </Typography>
            {editingExcludes ? (
              <>
                <TextField
                  label="Exclude patterns (gitignore syntax, one per line)"
                  multiline
                  minRows={2}
                  fullWidth
                  size="small"
                  value={excludeEdits[p.Path]}
                  placeholder={'llama-cpp-*/\n/restore/\n*.generated.go'}
                  helperText="Relative to the project root. The repo's .gitignore, .stignore and .astignore are honored automatically. Already-indexed files that match are purged on save."
                  onChange={(e) => setExcludeEdits((prev) => ({ ...prev, [p.Path]: e.target.value }))}
                />
                <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
                  <Button size="small" variant="contained" disabled={busy} onClick={() => saveExcludes(p.Path)}>
                    Save excludes
                  </Button>
                  <Button size="small" onClick={() => setExcludeEdits((prev) => drop(prev, p.Path))}>
                    Cancel
                  </Button>
                </Stack>
              </>
            ) : (
              <Stack direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
                <Typography variant="body2" sx={{ ...mono, fontSize: 12, whiteSpace: 'pre-wrap', flex: 1, minWidth: 0, overflowWrap: 'anywhere' }}>
                  {row.excludes.length ? row.excludes.join('\n') : 'None'}
                </Typography>
                <Button size="small" disabled={busy} onClick={() => startExcludes(row)}>
                  Edit excludes
                </Button>
              </Stack>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 2, mb: 0.5 }}>
              Subprojects
            </Typography>
            {p.LinkedParent && <Typography variant="body2">Linked under: {p.LinkedParent}</Typography>}
            {p.LinkedChildren?.map((c) => (
              <Stack key={c} direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                <Typography variant="caption" sx={{ ...mono, flex: 1, minWidth: 0, overflowWrap: 'anywhere' }}>
                  {c}
                </Typography>
                <Button size="small" disabled={busy} onClick={() => void run(p.Path, 'Unlinked', () => api.unlinkProject(p.Path, c))}>
                  Unlink
                </Button>
              </Stack>
            ))}
            {!p.LinkedParent && !p.LinkedChildren?.length && children.length === 0 && <Typography variant="body2">None</Typography>}
            {!p.LinkedParent && children.length > 0 && (
              <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mt: 1, flexWrap: 'wrap' }} useFlexGap>
                <FormControl size="small" sx={{ minWidth: 200 }}>
                  <InputLabel id={`link-${p.Path}`}>Link subproject</InputLabel>
                  <Select
                    labelId={`link-${p.Path}`}
                    label="Link subproject"
                    value={linkChild[p.Path] || ''}
                    onChange={(e) => setLinkChild((prev) => ({ ...prev, [p.Path]: e.target.value }))}
                  >
                    {children.map((c) => (
                      <MenuItem key={c.Path} value={c.Path}>
                        {c.Label || c.Name || c.Path}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
                <Button
                  size="small"
                  disabled={busy || !linkChild[p.Path]}
                  onClick={() => void run(p.Path, 'Linked', () => api.linkProject(p.Path, linkChild[p.Path]), () => setLinkChild((prev) => drop(prev, p.Path)))}
                >
                  Link
                </Button>
                <Typography variant="caption" color="text.secondary">
                  Auto-link on index; search fans out to children
                </Typography>
              </Stack>
            )}
          </Box>
        </Box>
        <Divider sx={{ my: 1.5 }} />
        <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }} useFlexGap>
          <Button size="small" disabled={busy} onClick={() => startRename(row)}>
            Rename
          </Button>
          <Button size="small" disabled={busy} onClick={() => void togglePin(p)}>
            {p.Pinned ? 'Unpin' : 'Pin'}
          </Button>
          <Button size="small" color="warning" disabled={busy || removing.has(p.Path)} onClick={() => reset(row)}>
            Reset index
          </Button>
          <Box sx={{ flex: 1 }} />
          <ConfirmDeleteButton
            variant="text"
            text={FULL_DELETE_LABEL}
            tooltip={FULL_DELETE_LABEL}
            confirmHint={FULL_DELETE_CONFIRM}
            label={row.label}
            disabled={busy || removing.has(p.Path)}
            onConfirm={() =>
              // The delete runs in the background; its progress shows under these actions.
              void run(p.Path, 'Delete started', async () => {
                await api.deleteWatcher(p.Path)
                await refreshRemovals()
              })
            }
          />
        </Stack>
        <ProjectRemovalStatus path={p.Path} />
      </Box>
    )
  }

  return (
    <Card variant="outlined" id="settings-projects" sx={{ mb: 2, scrollMarginTop: { xs: 120, md: 120 } }}>
      <CardContent>
        <Stack direction="row" spacing={2} sx={{ alignItems: 'center', mb: 1.5, flexWrap: 'wrap' }} useFlexGap>
          <Typography variant="subtitle1" sx={{ flex: 1 }}>
            Projects{' '}
            {projects.length > 0 && (
              <Typography component="span" variant="body2" color="text.secondary">
                {search.trim() ? `${rows.length} of ${projects.length}` : projects.length}
              </Typography>
            )}
          </Typography>
          {projects.length > 0 && (
            <TextField
              size="small"
              placeholder="Filter by name or path"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value)
                setPage(1)
              }}
              sx={{ minWidth: 260 }}
              slotProps={{ htmlInput: { 'aria-label': 'Filter projects' } }}
            />
          )}
        </Stack>
        {data.ProjectsLoading && <Typography color="text.secondary">Loading…</Typography>}
        {projects.length === 0 && !data.ProjectsLoading && <Typography color="text.secondary">No indexed projects — run index_files via MCP</Typography>}
        {projects.length > 0 && rows.length === 0 && <Typography color="text.secondary">No project matches the filter.</Typography>}
        {rows.length > 0 && (
          <TableContainer>
            <Table size="small" aria-label="Projects">
              <TableHead>
                <TableRow>
                  <TableCell padding="checkbox" />
                  {COLUMNS.map((c) => (
                    <TableCell key={c.key} align={c.numeric ? 'right' : 'left'} sortDirection={sort.key === c.key ? sort.dir : false}>
                      <TableSortLabel active={sort.key === c.key} direction={sort.key === c.key ? sort.dir : c.firstDir} onClick={() => onSort(c.key, c.firstDir)}>
                        {c.label}
                      </TableSortLabel>
                    </TableCell>
                  ))}
                  <TableCell padding="checkbox" />
                </TableRow>
              </TableHead>
              <TableBody>
                {paged.map((row) => {
                  const p = row.project
                  const expanded = open === p.Path
                  return (
                    <Fragment key={p.Path}>
                      <TableRow
                        hover
                        selected={expanded}
                        data-testid="project-row"
                        onClick={() => setOpen(expanded ? null : p.Path)}
                        sx={{ cursor: 'pointer', '& > td': { borderBottom: expanded ? 'none' : undefined }, opacity: row.empty ? 0.6 : 1 }}
                      >
                        <TableCell padding="checkbox">
                          <Tooltip title={p.Pinned ? 'Pinned: click to unpin' : 'Pin'}>
                            <span>
                              <IconButton
                                size="small"
                                aria-label={p.Pinned ? `Unpin ${row.label}` : `Pin ${row.label}`}
                                aria-pressed={p.Pinned}
                                disabled={!!pending[p.Path]}
                                color={p.Pinned ? 'primary' : 'default'}
                                onClick={(e) => {
                                  e.stopPropagation()
                                  void togglePin(p)
                                }}
                                sx={{ opacity: p.Pinned ? 1 : 0.35 }}
                              >
                                <PushPinIcon fontSize="inherit" />
                              </IconButton>
                            </span>
                          </Tooltip>
                        </TableCell>
                        <TableCell sx={{ maxWidth: 0, width: '45%' }}>
                          <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', minWidth: 0 }}>
                            <Typography variant="body2" noWrap sx={{ fontWeight: 600 }}>
                              {row.label}
                            </Typography>
                            {row.hasNote && (
                              <Tooltip title="Has a pinned note">
                                <StickyNote2OutlinedIcon aria-label="Has a pinned note" sx={{ fontSize: 15, color: 'text.secondary' }} />
                              </Tooltip>
                            )}
                            {row.excludes.length > 0 && <Chip label={`${row.excludes.length} excluded`} size="small" variant="outlined" sx={{ height: 18, fontSize: 11 }} />}
                            {row.empty && <Chip label="empty" size="small" sx={{ height: 18, fontSize: 11 }} />}
                            <ProjectRemovalStatus path={p.Path} compact />
                          </Stack>
                          <Typography variant="caption" color="text.secondary" noWrap title={p.Path} sx={{ ...mono, display: 'block' }}>
                            {p.Path}
                          </Typography>
                        </TableCell>
                        <TableCell align="right">{formatNum(p.SymbolCount)}</TableCell>
                        <TableCell align="right">{formatNum(p.FileCount)}</TableCell>
                        <TableCell align="right">{formatNum(p.QueryCount)}</TableCell>
                        <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatRetention(row.retention)}</TableCell>
                        <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatLastActive(row.retention, now)}</TableCell>
                        <TableCell padding="checkbox">
                          {expanded ? (
                            <IconButton size="small" aria-label={`Close details for ${row.label}`}>
                              <ExpandLessIcon fontSize="inherit" />
                            </IconButton>
                          ) : (
                            <IconButton
                              size="small"
                              aria-label={`Actions for ${row.label}`}
                              aria-haspopup="menu"
                              onClick={(e) => {
                                e.stopPropagation()
                                openMenu(e, p.Path)
                              }}
                            >
                              <MoreHorizIcon fontSize="inherit" />
                            </IconButton>
                          )}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell colSpan={COLUMNS.length + 2} sx={{ py: 0, borderBottom: expanded ? undefined : 'none' }}>
                          <Collapse in={expanded} unmountOnExit>
                            {detail(row)}
                          </Collapse>
                        </TableCell>
                      </TableRow>
                    </Fragment>
                  )
                })}
              </TableBody>
            </Table>
          </TableContainer>
        )}
        <Menu anchorEl={menu?.anchor} open={!!menu} onClose={() => setMenu(null)}>
          <MenuItem onClick={fromMenu((row) => setOpen(row.project.Path))}>Details</MenuItem>
          <MenuItem onClick={fromMenu(startRename)}>Rename</MenuItem>
          <MenuItem onClick={fromMenu((row) => void togglePin(row.project))}>{menuRow?.project.Pinned ? 'Unpin' : 'Pin'}</MenuItem>
          <MenuItem onClick={fromMenu(startExcludes)}>Excludes</MenuItem>
          <MenuItem disabled={!!menuRow && removing.has(menuRow.project.Path)} onClick={fromMenu(reset)}>
            Reset index
          </MenuItem>
          <Divider />
          <MenuItem onClick={fromMenu((row) => setOpen(row.project.Path))} sx={{ color: 'error.main' }}>
            Delete…
          </MenuItem>
        </Menu>
        {pageCount > 1 && (
          <Stack direction="row" sx={{ justifyContent: 'center', mt: 2 }}>
            <Pagination count={pageCount} page={current} onChange={(_e, next) => setPage(next)} size="small" />
          </Stack>
        )}
      </CardContent>
    </Card>
  )
}
