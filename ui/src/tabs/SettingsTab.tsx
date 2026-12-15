import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Stack,
  Tab,
  Tabs,
  TextField,
  Typography,
} from '@mui/material'
import type {
  DataDirMoveStatus,
  IndexHealth,
  MCPTier,
  PruneStatus,
  SettingsData,
} from '../api/types'
import { api } from '../api/client'
import { useToast } from '../context/ToastContext'
import { formatBytes } from '../api/client'
import { RecoveryBanner } from '../components/RecoveryBanner'
import { DraftSwitch, EmbeddingSection, HostDiskSection, PerformanceSection, RetentionSection, SecondEmbedderSection, VirtualContextSection, WatcherSection } from '../components/SettingsFormSections'
import { SettingsSaveBar } from '../components/SettingsSaveBar'
import { SettingsSaveContext, useSettingsDraft, type SettingsSaveApi } from '../hooks/useSettingsDraft'
import { settingsCardSx, storageSaved } from '../lib/settingsSections'
import { groupDirty, SETTINGS_GROUPS, settingsTargetFromUrl, settingsUrlForGroup } from '../lib/settingsTabs'
import { DirectoryPicker } from '../components/DirectoryPicker'
import { IndexRemovalsSection } from '../components/RemovalsSection'
import { DormantProjectsSection } from '../components/RetentionSection'
import { DormancySweepSection } from '../components/SweepSection'
import { EmbedQueueSettingsSection } from '../components/EmbedQueueSettingsSection'
import { DragonflyEngineSettingsSection } from '../components/DragonflyEngineSettingsSection'
import { FeaturesSection } from '../components/FeaturesSection'
import { HandoffSettingsSection } from '../components/HandoffSettingsSection'
import { InstallerSection } from '../components/InstallerSection'
import { InstanceSettingsSection } from '../components/InstanceSettingsSection'
import { NetworkAccessSection } from '../components/NetworkAccessSection'
import { ProjectsSection } from '../components/ProjectsSection'
import { UpdatesSection } from '../components/UpdatesSection'
import { restartNow } from '../lib/restart'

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
  const [group, setGroup] = useState(() => currentTarget().group)
  const [visited, setVisited] = useState(() => new Set([currentTarget().group]))
  // The card an old #settings-<card> link points at; scrolled to once its tab has rendered.
  const scrollTo = useRef<string | undefined>(currentTarget().section)
  const [scrollTick, setScrollTick] = useState(0)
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
        <DragonflyEngineSettingsSection data={data} />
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
        <SecondEmbedderSection data={data} />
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
        <DormancySweepSection refreshKey={data} />
        <ProjectsSection data={data} onRefresh={onRefresh} />
        <DormantProjectsSection refreshKey={data} />
        <IndexRemovalsSection />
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
