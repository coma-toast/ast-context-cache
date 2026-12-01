import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  FormControl,
  IconButton,
  InputLabel,
  MenuItem,
  Pagination,
  Select,
  Stack,
  Tab,
  Tabs,
  TextField,
  Typography,
} from '@mui/material'
import CheckIcon from '@mui/icons-material/Check'
import CloseIcon from '@mui/icons-material/Close'
import type {
  DataDirMoveStatus,
  IndexHealth,
  MCPTier,
  Project,
  PruneStatus,
  SettingsData,
} from '../api/types'
import { api } from '../api/client'
import { useToast } from '../context/ToastContext'
import { formatBytes, formatNum } from '../api/client'
import { RecoveryBanner } from '../components/RecoveryBanner'
import { DraftSwitch, EmbeddingSection, HostDiskSection, PerformanceSection, RetentionSection, VirtualContextSection, WatcherSection } from '../components/SettingsFormSections'
import { SettingsSaveBar } from '../components/SettingsSaveBar'
import { SettingsSaveContext, useSettingsDraft, type SettingsSaveApi } from '../hooks/useSettingsDraft'
import { settingsCardSx, storageSaved } from '../lib/settingsSections'
import { groupDirty, SETTINGS_GROUPS, settingsTargetFromUrl, settingsUrlForGroup } from '../lib/settingsTabs'
import { ConfirmDeleteButton, FULL_DELETE_CONFIRM, FULL_DELETE_LABEL } from '../components/ConfirmDeleteButton'
import { DirectoryPicker } from '../components/DirectoryPicker'
import { DormantProjectsSection } from '../components/RetentionSection'
import { EmbedQueueSettingsSection } from '../components/EmbedQueueSettingsSection'
import { FeaturesSection } from '../components/FeaturesSection'
import { HandoffSettingsSection } from '../components/HandoffSettingsSection'
import { InstallerSection } from '../components/InstallerSection'
import { InstanceSettingsSection } from '../components/InstanceSettingsSection'
import { NetworkAccessSection } from '../components/NetworkAccessSection'
import { UpdatesSection } from '../components/UpdatesSection'
import { restartNow } from '../lib/restart'

const PROJECTS_PAGE_SIZE = 8

const currentTarget = () => settingsTargetFromUrl(window.location.search, window.location.hash)

/**
 * One Settings tab's cards. A tab mounts the first time it is opened and then stays mounted while
 * hidden, so unsaved edits on it survive a switch to another tab.
 */
const GroupPanel = ({ id, active, visited, children }: { id: string; active: string; visited: Set<string>; children: ReactNode }) => (
  <Box role="tabpanel" id={`settings-panel-${id}`} aria-labelledby={`settings-tab-${id}`} sx={{ display: id === active ? 'block' : 'none' }}>
    {visited.has(id) ? children : null}
  </Box>
)

export function SettingsTab({
  data,
  onRefresh,
  mcpTier,
  indexHealth,
}: {
  data: SettingsData | null
  mcpTier: MCPTier | null
  /** Reloads settings; a section keeps showing what it saved until this settles. */
  onRefresh: () => void | Promise<void>
  /** Live index health, for the embed queue depth shown beside each limit. */
  indexHealth?: IndexHealth | null
}) {
  const { showToast } = useToast()
  const [group, setGroup] = useState(() => currentTarget().group)
  const [visited, setVisited] = useState(() => new Set([currentTarget().group]))
  // The card an old #settings-<card> link points at; scrolled to once its tab has rendered.
  const scrollTo = useRef<string | undefined>(currentTarget().section)
  const [scrollTick, setScrollTick] = useState(0)
  const [linkChild, setLinkChild] = useState<Record<string, string>>({})
  const [projectSearch, setProjectSearch] = useState('')
  const [projectPage, setProjectPage] = useState(1)
const [renaming, setRenaming] = useState<Record<string, string>>({})
	const [pendingPaths, setPendingPaths] = useState<Record<string, boolean>>({})
	const [editingExcludes, setEditingExcludes] = useState<Record<string, string>>({})
	const [editingPinned, setEditingPinned] = useState<Record<string, string>>({})
  const [dirtySections, setDirtySections] = useState<Record<string, boolean>>({})
  const markDirty = useCallback(
    (section: string, dirty: boolean) => setDirtySections((prev) => (!!prev[section] === dirty ? prev : { ...prev, [section]: dirty })),
    [],
  )
  const saveApi = useMemo<SettingsSaveApi>(
    () => ({ saveBatch: (changes) => api.saveSettings(changes), refresh: onRefresh, markDirty }),
    [onRefresh, markDirty],
  )
  const anyDirty = Object.values(dirtySections).some(Boolean)
  useEffect(() => {
    if (!anyDirty) return
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [anyDirty])

  const openGroup = useCallback((next: string) => {
    setGroup(next)
    setVisited((prev) => (prev.has(next) ? prev : new Set(prev).add(next)))
  }, [])
  // Back / forward and hash links (including ones clicked while the page is open) pick the tab.
  useEffect(() => {
    const sync = () => {
      const target = currentTarget()
      scrollTo.current = target.section
      openGroup(target.group)
      setScrollTick((n) => n + 1)
    }
    window.addEventListener('popstate', sync)
    window.addEventListener('hashchange', sync)
    return () => {
      window.removeEventListener('popstate', sync)
      window.removeEventListener('hashchange', sync)
    }
  }, [openGroup])
  // Keep the tab in the URL, so a reload or a shared link opens the same tab.
  useEffect(() => {
    const target = settingsUrlForGroup(group, window.location, true)
    if (target !== `${window.location.pathname}${window.location.search}${window.location.hash}`) window.history.replaceState(null, '', target)
  }, [group])
  // The tab parameter belongs to Settings: drop it when the dashboard moves to another page.
  useEffect(
    () => () => {
      const params = new URLSearchParams(window.location.search)
      if (params.get('tab') === 'settings') return
      window.history.replaceState(null, '', settingsUrlForGroup(SETTINGS_GROUPS[0].id, window.location, false))
    },
    [],
  )
  const loaded = !!data
  useEffect(() => {
    if (!loaded || !scrollTo.current) return
    const el = document.getElementById(`settings-${scrollTo.current}`)
    if (!el) return
    scrollTo.current = undefined
    el.scrollIntoView?.({ block: 'start' })
  }, [loaded, group, scrollTick])
  const selectGroup = (next: string) => {
    if (next === group) return
    window.history.pushState(null, '', settingsUrlForGroup(next, window.location, false))
    openGroup(next)
  }

  if (!data) return <Typography color="text.secondary">Loading settings…</Typography>

  // Disables a row's action buttons for the duration of its own request, so a
  // second click (or a click that lands while the list is mid-refresh) can't fire
  // against a project whose row just moved or is still being acted on.
  const withPending = async (path: string, action: () => Promise<void>) => {
    setPendingPaths((prev) => ({ ...prev, [path]: true }))
    try {
      await action()
    } finally {
      setPendingPaths((prev) => {
        const { [path]: _drop, ...rest } = prev
        return rest
      })
    }
  }

  const projects = data.Projects || []
  const projectExcludes = (path: string) => data.ProjectIndexExcludes?.[path] ?? []
  const closeExcludes = (path: string) =>
    setEditingExcludes((prev) => {
      const { [path]: _drop, ...rest } = prev
      return rest
    })
  const saveExcludes = (path: string) =>
    withPending(path, async () => {
      const patterns = (editingExcludes[path] ?? '').split('\n').map((l) => l.trim()).filter(Boolean)
      try {
        await api.setProjectExcludes(path, patterns)
        closeExcludes(path)
        showToast(patterns.length ? 'Excludes saved; matching indexed files are being purged' : 'Excludes cleared', 'success')
        onRefresh()
      } catch (e) {
        showToast(String(e), 'error')
      }
    })
  const savePinnedNote = (path: string) =>
    withPending(path, async () => {
      try {
        await api.savePinnedNote(path, editingPinned[path] || '', 'user')
        setEditingPinned((prev) => {
          const { [path]: _drop, ...rest } = prev
          return rest
        })
        showToast('Pinned note saved', 'success')
        onRefresh()
      } catch (e) {
        showToast(String(e), 'error')
      }
    })
  const linkable = (parent: Project) =>
    projects.filter((p) => p.Path !== parent.Path && p.LinkedParent === '' && !parent.LinkedChildren?.includes(p.Path))

  const filteredProjects = projects.filter((p) => {
    const q = projectSearch.trim().toLowerCase()
    if (!q) return true
    return (p.Label || p.Name || '').toLowerCase().includes(q) || p.Path.toLowerCase().includes(q)
  })
  const projectPageCount = Math.max(1, Math.ceil(filteredProjects.length / PROJECTS_PAGE_SIZE))
  const clampedProjectPage = Math.min(projectPage, projectPageCount)
  const pagedProjects = filteredProjects.slice(
    (clampedProjectPage - 1) * PROJECTS_PAGE_SIZE,
    clampedProjectPage * PROJECTS_PAGE_SIZE,
  )

  return (
    <SettingsSaveContext.Provider value={saveApi}>
    <Box>
      <Tabs
        value={group}
        onChange={(_e, next: string) => selectGroup(next)}
        variant="scrollable"
        scrollButtons="auto"
        allowScrollButtonsMobile
        aria-label="Settings sections"
        sx={{
          mb: 3,
          position: 'sticky',
          top: { xs: 56, md: 56 },
          zIndex: 10,
          bgcolor: 'rgba(13,17,23,0.85)',
          backdropFilter: 'blur(10px)',
          borderBottom: '1px solid',
          borderColor: 'divider',
        }}
      >
        {SETTINGS_GROUPS.map((g) => {
          const dirty = groupDirty(g, dirtySections)
          return (
            <Tab
              key={g.id}
              value={g.id}
              id={`settings-tab-${g.id}`}
              aria-controls={`settings-panel-${g.id}`}
              label={dirty ? `${g.label} •` : g.label}
              title={dirty ? 'Unsaved changes' : undefined}
              sx={dirty ? { color: 'warning.main', '&.Mui-selected': { color: 'warning.main' } } : undefined}
            />
          )
        })}
      </Tabs>

      <RecoveryBanner />

      <GroupPanel id="general" active={group} visited={visited}>
        <InstanceSettingsSection data={data} />
        <UpdatesSection />
        <FeaturesSection refreshKey={data} />
        {mcpTier && (
          <Card variant="outlined" id="settings-mcp" sx={{ mb: 2, scrollMarginTop: { xs: 120, md: 120 } }}>
            <CardContent>
              <Typography variant="subtitle1" gutterBottom>
                MCP tool tier
              </Typography>
              <Typography variant="body2">Effective tier: {mcpTier.tier}</Typography>
              <Typography variant="body2">Code mode (execute_code): {mcpTier.code_mode ? 'enabled' : 'disabled'}</Typography>
              <Typography variant="caption" sx={{ fontFamily: 'monospace', display: 'block' }}>
                {mcpTier.tools_json_path} {mcpTier.tools_json_exists ? '(exists)' : '(missing)'}
              </Typography>
              {Object.keys(mcpTier.tool_overrides ?? {}).length > 0 && (
                <Typography variant="caption" sx={{ display: 'block', mt: 0.5 }}>
                  Per-tool overrides:{' '}
                  {Object.entries(mcpTier.tool_overrides)
                    .map(([name, o]) => `${name} (${o.enabled ? o.tier : 'disabled'})`)
                    .join(', ')}
                </Typography>
              )}
            </CardContent>
          </Card>
        )}
      </GroupPanel>

      <GroupPanel id="storage" active={group} visited={visited}>
        <StorageSection data={data} />
        <RetentionSection data={data} />
        <HostDiskSection data={data} />
      </GroupPanel>

      <GroupPanel id="embedding" active={group} visited={visited}>
        <EmbeddingSection data={data} onRefresh={onRefresh} />
        <PerformanceSection data={data} />
        <EmbedQueueSettingsSection data={data} indexHealth={indexHealth} />
      </GroupPanel>

      <GroupPanel id="context" active={group} visited={visited}>
        <VirtualContextSection data={data} />
        <HandoffSettingsSection data={data} />
      </GroupPanel>

      <GroupPanel id="access" active={group} visited={visited}>
        <InstallerSection refreshKey={data} />
        <NetworkAccessSection refreshKey={data} />
      </GroupPanel>

      <GroupPanel id="projects" active={group} visited={visited}>
      <Card variant="outlined" id="settings-projects" sx={{ mb: 2 }}>
        <CardContent>
          <Typography variant="subtitle1" gutterBottom>
            Projects
          </Typography>
          {data.ProjectsLoading && <Typography color="text.secondary">Loading…</Typography>}
          {projects.length === 0 && !data.ProjectsLoading && (
            <Typography color="text.secondary">No indexed projects — run index_files via MCP</Typography>
          )}
          {projects.length > 0 && (
            <TextField
              size="small"
              fullWidth
              placeholder="Filter projects by name or path…"
              value={projectSearch}
              onChange={(e) => {
                setProjectSearch(e.target.value)
                setProjectPage(1)
              }}
              sx={{ mb: 2 }}
            />
          )}
          <Stack spacing={2}>
            {pagedProjects.map((p) => (
              <Box key={p.Path} sx={{ p: 2, border: '1px solid', borderColor: 'divider', borderRadius: 1, minWidth: 0 }}>
                <Stack direction={{ xs: 'column', md: 'row' }} sx={{ justifyContent: 'space-between', alignItems: { xs: 'stretch', md: 'flex-start' }, gap: 2 }}>
                  <Box sx={{ minWidth: 0, flex: 1 }}>
                    <Typography sx={{ fontWeight: 600 }}>{p.Label}</Typography>
                    <Typography
                      variant="caption"
                      sx={{ fontFamily: 'monospace', display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                      title={p.Path}
                    >
                      {p.Path}
                    </Typography>
                    {(p.SymbolCount > 0 || p.QueryCount > 0) && (
                      <Typography variant="caption" color="text.secondary">
                        {formatNum(p.SymbolCount)} symbols · {formatNum(p.FileCount)} files · {formatNum(p.QueryCount)} queries
                      </Typography>
                    )}
                    {p.LinkedParent && (
                      <Typography variant="caption" sx={{ display: 'block' }}>
                        Linked under: {p.LinkedParent}
                      </Typography>
                    )}
                    {p.LinkedChildren?.map((c) => (
                      <Stack key={c} direction="row" spacing={1} sx={{ alignItems: 'center' }}>
                        <Typography variant="caption" sx={{ fontFamily: 'monospace' }}>
                          {c}
                        </Typography>
                        <Button size="small" onClick={async () => {
                          try {
                            await api.unlinkProject(p.Path, c)
                            showToast('Unlinked', 'success')
                            onRefresh()
                          } catch (e) {
                            showToast(String(e), 'error')
                          }
                        }}>
                          Unlink
                        </Button>
                      </Stack>
                    ))}
                  </Box>
                  <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: 'wrap', alignItems: 'center', flexShrink: 0 }}>
                    {p.Path in renaming ? (
                      <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center' }}>
                        <TextField
                          size="small"
                          autoFocus
                          value={renaming[p.Path]}
                          placeholder={p.Name || 'Display name'}
                          helperText="Clear to restore auto name"
                          onChange={(e) => setRenaming({ ...renaming, [p.Path]: e.target.value })}
                          onKeyDown={async (e) => {
                            if (e.key === 'Enter') {
                              e.preventDefault()
                              const next = renaming[p.Path].trim()
                              const { [p.Path]: _drop, ...rest } = renaming
                              setRenaming(rest)
                              try {
                                await api.setProjectLabel(p.Path, next)
                                showToast(next ? 'Name updated' : 'Name reset to auto', 'success')
                                onRefresh()
                              } catch (err) {
                                showToast(String(err), 'error')
                              }
                            }
                            if (e.key === 'Escape') {
                              const { [p.Path]: _drop, ...rest } = renaming
                              setRenaming(rest)
                            }
                          }}
                        />
                        <IconButton
                          size="small"
                          aria-label="Save name"
                          color="primary"
                          onClick={async () => {
                            const next = renaming[p.Path].trim()
                            const { [p.Path]: _drop, ...rest } = renaming
                            setRenaming(rest)
                            try {
                              await api.setProjectLabel(p.Path, next)
                              showToast(next ? 'Name updated' : 'Name reset to auto', 'success')
                              onRefresh()
                            } catch (err) {
                              showToast(String(err), 'error')
                            }
                          }}
                        >
                          <CheckIcon fontSize="inherit" />
                        </IconButton>
                        <IconButton
                          size="small"
                          aria-label="Cancel rename"
                          onClick={() => {
                            const { [p.Path]: _drop, ...rest } = renaming
                            setRenaming(rest)
                          }}
                        >
                          <CloseIcon fontSize="inherit" />
                        </IconButton>
                      </Stack>
                    ) : (
                      <Button
                        size="small"
                        disabled={!!pendingPaths[p.Path]}
                        onClick={() => setRenaming({ ...renaming, [p.Path]: p.Label || p.Name || '' })}
                      >
                        Rename
                      </Button>
                    )}
                    <Button size="small" disabled={!!pendingPaths[p.Path]} onClick={() => withPending(p.Path, async () => {
                      try {
                        await api.pinProject(p.Path, !p.Pinned)
                        showToast(p.Pinned ? 'Unpinned' : 'Pinned', 'success')
                        onRefresh()
                      } catch (e) {
                        showToast(String(e), 'error')
                      }
                    })}>
                      {p.Pinned ? 'Unpin' : 'Pin'}
                    </Button>

                    <Box sx={{ mt: 1.5 }}>
                        <TextField
                          label="Pinned note"
                          value={editingPinned[p.Path] ?? p.PinnedNote ?? ''}
                          onChange={(e) => setEditingPinned({ ...editingPinned, [p.Path]: e.target.value })}
                          multiline
                          rows={2}
                          sx={{ mt: 1 }}
                          helperText="Max 500 tokens"
                        />
                        <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
                          <Button size="small" variant="contained" disabled={!!pendingPaths[p.Path]} onClick={() => savePinnedNote(p.Path)}>
                            Save
                          </Button>
                          <Button size="small" variant="outlined" onClick={() => setEditingPinned((prev) => {
                            const { [p.Path]: _drop, ...rest } = prev
                            return rest
                          })}>
                            Cancel
                          </Button>
                        </Stack>
                      </Box>

                    <Button
                      size="small"
                      disabled={!!pendingPaths[p.Path]}
                      onClick={() =>
                        p.Path in editingExcludes
                          ? closeExcludes(p.Path)
                          : setEditingExcludes({ ...editingExcludes, [p.Path]: projectExcludes(p.Path).join('\n') })
                      }
                    >
                      Excludes{projectExcludes(p.Path).length > 0 ? ` (${projectExcludes(p.Path).length})` : ''}
                    </Button>
                    <Button size="small" color="warning" disabled={!!pendingPaths[p.Path]} onClick={() => {
                      if (!confirm(`Reset ${p.Label}? This drops its index so it is rebuilt from disk. Its notes, memory and handoffs are kept.`)) return
                      void withPending(p.Path, async () => {
                        try {
                          await api.resetProject(p.Path)
                          showToast('Reset', 'success')
                          onRefresh()
                        } catch (e) {
                          showToast(String(e), 'error')
                        }
                      })
                    }}>
                      Reset
                    </Button>
                    <ConfirmDeleteButton
                      variant="text"
                      text={FULL_DELETE_LABEL}
                      tooltip={FULL_DELETE_LABEL}
                      confirmHint={FULL_DELETE_CONFIRM}
                      label={p.Label || p.Name || p.Path}
                      disabled={!!pendingPaths[p.Path]}
                      onConfirm={() =>
                        void withPending(p.Path, async () => {
                          try {
                            await api.deleteWatcher(p.Path)
                            showToast('Deleted', 'success')
                            onRefresh()
                          } catch (e) {
                            showToast(String(e), 'error')
                          }
                        })
                      }
                    />
                  </Stack>
                </Stack>
                {p.Path in editingExcludes && (
                  <Box sx={{ mt: 1.5 }}>
                    <TextField
                      label="Exclude patterns (gitignore syntax, one per line)"
                      multiline
                      minRows={2}
                      fullWidth
                      size="small"
                      value={editingExcludes[p.Path]}
                      placeholder={'llama-cpp-*/\n/restore/\n*.generated.go'}
                      helperText="Relative to the project root. The repo's .gitignore, .stignore and .astignore are honored automatically. Already-indexed files that match are purged on save."
                      onChange={(e) => setEditingExcludes({ ...editingExcludes, [p.Path]: e.target.value })}
                    />
                    <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
                      <Button size="small" variant="contained" disabled={!!pendingPaths[p.Path]} onClick={() => void saveExcludes(p.Path)}>
                        Save excludes
                      </Button>
                      <Button size="small" onClick={() => closeExcludes(p.Path)}>
                        Cancel
                      </Button>
                    </Stack>
                  </Box>
                )}
                {!p.LinkedParent && linkable(p).length > 0 && (
                  <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mt: 1 }}>
                    <FormControl size="small" sx={{ minWidth: 200 }}>
                      <InputLabel>Link subproject</InputLabel>
                      <Select
                        label="Link subproject"
                        value={linkChild[p.Path] || ''}
                        onChange={(e) => setLinkChild({ ...linkChild, [p.Path]: e.target.value })}
                      >
                        {linkable(p).map((c) => (
                          <MenuItem key={c.Path} value={c.Path}>
                            {c.Label}
                          </MenuItem>
                        ))}
                      </Select>
                    </FormControl>
                    <Button
                      size="small"
                      disabled={!linkChild[p.Path]}
                      onClick={async () => {
                        try {
                          await api.linkProject(p.Path, linkChild[p.Path])
                          showToast('Linked', 'success')
                          setLinkChild({ ...linkChild, [p.Path]: '' })
                          onRefresh()
                        } catch (e) {
                          showToast(String(e), 'error')
                        }
                      }}
                    >
                      Link
                    </Button>
                    <Typography variant="caption" color="text.secondary">
                      Auto-link on index; search fans out to children
                    </Typography>
                  </Stack>
                )}
              </Box>
            ))}
          </Stack>
          {projectPageCount > 1 && (
            <Stack direction="row" sx={{ justifyContent: 'center', mt: 2 }}>
              <Pagination
                count={projectPageCount}
                page={clampedProjectPage}
                onChange={(_e, page) => setProjectPage(page)}
                size="small"
              />
            </Stack>
          )}
        </CardContent>
      </Card>

        <DormantProjectsSection refreshKey={data} />
        <WatcherSection data={data} />
      </GroupPanel>
    </Box>
    </SettingsSaveContext.Provider>
  )
}

function StorageSection({ data }: { data: SettingsData }) {
  const { showToast } = useToast()
  const draft = useSettingsDraft('storage', 'Storage', storageSaved(data))
  const [target, setTarget] = useState('')
  const [status, setStatus] = useState<DataDirMoveStatus | null>(null)
  const [starting, setStarting] = useState(false)
  const [pruneStatus, setPruneStatus] = useState<PruneStatus | null>(null)
  const [pruneStarting, setPruneStarting] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [restarting, setRestarting] = useState(false)

  useEffect(() => {
    let cancelled = false
    const poll = async () => {
      try {
        const s = await api.dataDirMoveStatus()
        if (!cancelled) setStatus(s)
      } catch {
        // transient poll failure — try again next tick
      }
    }
    poll()
    const id = setInterval(poll, 1500)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    const poll = async () => {
      try {
        const s = await api.pruneStatus()
        if (!cancelled) setPruneStatus(s)
      } catch {
        // transient poll failure — try again next tick
      }
    }
    poll()
    const id = setInterval(poll, 1500)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [])

  const active = status?.active ?? false
  const pruneActive = pruneStatus?.active ?? false

  const move = async () => {
    setStarting(true)
    try {
      await api.moveDataDir(target)
      showToast('Move started', 'success')
    } catch (e) {
      showToast(String(e), 'error')
    } finally {
      setStarting(false)
    }
  }

  // The move stopped to ask about databases already at the target. Replace sends the
  // same move again with the choice; cancel drops it. Nothing was copied either way.
  const decide = async (choice: 'replace' | 'cancel') => {
    setStarting(true)
    try {
      await api.moveDataDir(status?.target_dir ?? target, choice)
      showToast(choice === 'replace' ? 'Backing up and replacing' : 'Move cancelled, nothing was changed', 'success')
      setStatus(await api.dataDirMoveStatus())
    } catch (e) {
      showToast(String(e), 'error')
    } finally {
      setStarting(false)
    }
  }

  const runPrune = async () => {
    setPruneStarting(true)
    try {
      await api.prune()
      showToast('Prune started', 'success')
    } catch (e) {
      showToast(String(e), 'error')
    } finally {
      setPruneStarting(false)
    }
  }

  return (
    <Card variant="outlined" id="settings-storage" sx={settingsCardSx(draft.dirty)}>
      <CardContent>
        <Typography variant="subtitle1" gutterBottom>
          Storage
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Current data directory: <code>{data.DataDir || '—'}</code> ({data.DataDirSize || '—'})
        </Typography>
        <Box sx={{ mt: 2 }}>
          <DraftSwitch draft={draft} k="transcript_usage_ingest" label="Transcript usage ingest" />
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
            Hourly, reads token usage counts from ~/.claude/projects transcripts for the Overview host usage card. Only
            per-day token totals are stored, never transcript text.
          </Typography>
          <SettingsSaveBar draft={draft} label="Storage" />
        </Box>
        <Box sx={{ mt: 2, p: 2, border: '1px solid', borderColor: 'warning.dark', borderRadius: 1 }}>
          <Typography variant="subtitle2" color="warning.main">
            Move data directory
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
            Copies index.db, context.db, and usage.db to a new location (e.g. a USB drive) while the
            app keeps running normally. Old files are left untouched — restart ast-mcp afterward to
            actually switch to the new location. If the new location already holds an older copy
            of this data, it is refreshed. If it holds anything else, you are asked before it is
            touched.
          </Typography>
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }} useFlexGap>
            <TextField
              label="Target directory"
              size="small"
              placeholder="/Volumes/USB/astcache"
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              disabled={active}
              sx={{ minWidth: 280 }}
            />
            <Button variant="outlined" size="small" disabled={active} onClick={() => setPickerOpen(true)}>
              Browse…
            </Button>
            <Button
              color="warning"
              variant="outlined"
              size="small"
              disabled={active || starting || !target.trim()}
              onClick={move}
            >
              {active ? 'Moving…' : 'Move data directory'}
            </Button>
          </Stack>
          <DirectoryPicker
            open={pickerOpen}
            initialPath={target || data.DataDir}
            onClose={() => setPickerOpen(false)}
            onSelect={(p) => {
              setTarget(p)
              setPickerOpen(false)
            }}
          />
          {active && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
              {status?.phase || 'working'}…
            </Typography>
          )}
          {!active && status?.done && (
            <Alert
              severity="success"
              sx={{ mt: 1.5 }}
              action={
                <Button color="inherit" size="small" disabled={restarting} onClick={() => restartNow(showToast, setRestarting)}>
                  {restarting ? 'Restarting…' : 'Restart now'}
                </Button>
              }
            >
Move complete. Restart ast-mcp to use the new location at <code>{status.target_dir}</code>.
<Typography variant="note" sx={{ mt: 1, display: 'block' }}>
  Restart soon: anything saved between now and the restart stays at the old location. If you
  cannot restart yet, run this move again right before you do; it refreshes the copy.
</Typography>
{status.source_dir !== undefined && status.source_dir !== null ? (
  <Typography variant="note" sx={{ mt: 1, color: 'text.secondary', display: 'block' }}>
    Old files are still at <code>{status.source_dir}</code> — safe to delete once you've confirmed
    everything works after restart.
  </Typography>
) : (
  <Typography variant="note" sx={{ mt: 1, color: 'text.secondary', display: 'block' }}>
    Old files are still at <code>{data.DataDir}</code> — safe to delete once you've confirmed
    everything works after restart.
  </Typography>
)}
            </Alert>
          )}
          {!active && status?.done && status.recreated && status.recreated.length > 0 && (
            <Alert severity="warning" sx={{ mt: 1.5 }}>
              {status.recreated.join(', ')} {status.recreated.length > 1 ? 'were' : 'was'} missing at the
              current location (likely a drive that disconnected and came back empty) and{' '}
              {status.recreated.length > 1 ? 'were' : 'was'} started fresh and empty at the new location
              instead of copied. {status.recreated.includes('index.db')
                ? 'Your projects will need to be re-indexed after restart (per-project Re-index button, or re-add the watcher).'
                : ''}
            </Alert>
          )}
          {!active && status?.done && status.refreshed && status.refreshed.length > 0 && (
            <Alert severity="info" sx={{ mt: 1.5 }}>
              {status.refreshed.join(', ')} at <code>{status.target_dir}</code>{' '}
              {status.refreshed.length > 1 ? 'were older copies' : 'was an older copy'} of this data and{' '}
              {status.refreshed.length > 1 ? 'were' : 'was'} refreshed with the current data.
            </Alert>
          )}
          {!active && status?.done && status.replaced && status.replaced.length > 0 && (
            <Alert severity="warning" sx={{ mt: 1.5 }}>
              Replaced at your request. The previous {status.replaced.length > 1 ? 'files were' : 'file was'} kept as:
              {status.replaced.map((b) => (
                <Box key={b.path} sx={{ mt: 0.5 }}>
                  {b.file} → <code>{b.path}</code>
                </Box>
              ))}
            </Alert>
          )}
          {!active && status?.done && status.kept && status.kept.length > 0 && (
            <Alert severity="info" sx={{ mt: 1.5 }}>
              {status.kept.join(', ')} already existed at <code>{status.target_dir}</code> and{' '}
              {status.kept.length > 1 ? 'were' : 'was'} missing at the current location, so there was
              nothing to copy — {status.kept.length > 1 ? 'they were' : 'it was'} left as-is and switched to.
            </Alert>
          )}
          {!active && status?.needs_decision && status.conflicts && status.conflicts.length > 0 && (
            <Alert severity="warning" sx={{ mt: 1.5 }} data-testid="data-dir-move-decision">
              <Typography variant="body2" sx={{ fontWeight: 600 }}>
                Nothing was copied yet. <code>{status.target_dir}</code> already holds data that may not be in
                the current database:
              </Typography>
              {status.conflicts.map((c) => (
                <Box key={c.file} sx={{ mt: 1 }}>
                  <Typography variant="body2">
                    <strong>{c.file}</strong> ({formatBytes(c.target_bytes)}
                    {c.target_modified ? `, last changed ${new Date(c.target_modified).toLocaleString()}` : ''}).{' '}
                    {c.reason}
                    {c.rebuildable ? ' This file is the code index, which re-indexing can recreate.' : ''}
                  </Typography>
                  {c.details?.map((d) => (
                    <Typography key={d} variant="caption" color="text.secondary" sx={{ display: 'block', ml: 2 }}>
                      {d}
                    </Typography>
                  ))}
                </Box>
              ))}
              <Typography variant="body2" sx={{ mt: 1 }}>
                Back up and replace renames each file listed above to{' '}
                <code>&lt;name&gt;.replaced-&lt;date-time&gt;</code> in the same folder, then copies the current
                data in. Nothing is deleted, and the backup path is shown when it finishes. Cancel leaves the
                folder exactly as it is.
              </Typography>
              <Stack direction="row" spacing={1} sx={{ mt: 1 }}>
                <Button variant="outlined" size="small" color="inherit" disabled={starting} onClick={() => decide('cancel')}>
                  Cancel move
                </Button>
                <Button variant="contained" size="small" color="warning" disabled={starting} onClick={() => decide('replace')}>
                  Back up and replace
                </Button>
              </Stack>
            </Alert>
          )}
          {!active && status?.error && (
            <Alert severity="error" sx={{ mt: 1.5 }}>
              {status.error}
            </Alert>
          )}
        </Box>

        <Box sx={{ mt: 2, p: 2, border: '1px solid', borderColor: 'divider', borderRadius: 1 }}>
          <Typography variant="subtitle2">Prune database</Typography>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
            Drops the index of projects whose folder is gone and keeps their notes and memory, removes
            orphaned vectors, prunes query history past retention, then runs VACUUM so the freed space actually shrinks the files on
            disk. VACUUM needs roughly as much free space as the current database size to compact —
            if the volume is nearly full, this can fail with a disk-full error instead of helping.
          </Typography>
          <Button color="inherit" variant="outlined" size="small" disabled={pruneActive || pruneStarting} onClick={runPrune}>
            {pruneActive ? 'Pruning…' : 'Prune now'}
          </Button>
          {pruneActive && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
              {pruneStatus?.phase || 'working'}…
            </Typography>
          )}
          {!pruneActive && pruneStatus?.done && (
            <Alert severity="success" sx={{ mt: 1.5 }}>
              {pruneStatus.size_before_bytes - pruneStatus.size_after_bytes > 0
                ? `Reclaimed ${formatBytes(pruneStatus.size_before_bytes - pruneStatus.size_after_bytes)} (${formatBytes(pruneStatus.size_before_bytes)} → ${formatBytes(pruneStatus.size_after_bytes)}).`
                : 'Nothing to reclaim right now.'}{' '}
              {pruneStatus.projects_purged} project(s) with a missing folder had their index dropped, {pruneStatus.orphan_vectors} orphan
              vector(s) removed, {pruneStatus.queries_pruned} old quer
              {pruneStatus.queries_pruned === 1 ? 'y' : 'ies'} pruned, {pruneStatus.memory_pruned} superseded
              memory row(s) pruned.
            </Alert>
          )}
          {!pruneActive && pruneStatus?.error && (
            <Alert severity="error" sx={{ mt: 1.5 }}>
              {pruneStatus.error}
            </Alert>
          )}
        </Box>
      </CardContent>
    </Card>
  )
}
