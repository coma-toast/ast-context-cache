import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Alert,
  Autocomplete,
  Box,
  Button,
  Drawer,
  IconButton,
  List,
  ListItemButton,
  ListItemText,
  TextField,
  Toolbar,
  Typography,
} from '@mui/material'
import MenuIcon from '@mui/icons-material/Menu'
import { api } from './api/client'
import type { ContextSessionsResponse, FeatureCoverage, HandoffTreesResponse, Health, HostUsageResponse, IndexHealth, MCPTier, MemoryData, MemorySubTab, SettingsData, Stats, TimeseriesPoint, ToolStat, WeeklyDigest } from './api/types'
import { HealthBar } from './components/HealthBar'
import { ErrorBoundary } from './components/ErrorBoundary'
import { ToastProvider, useToast } from './context/ToastContext'
import { panelsToKeys, useWebSocket } from './hooks/useWebSocket'
import { shouldHoldIndexToast } from './lib/toastStack'
import { setInstanceScope } from './lib/scopedStorage'
import { setFavicon } from './lib/favicon'
import { ALL_DATA_KEYS, keysForTab, minRefreshMs, PROJECT_SCOPED_KEYS, type DataKey } from './lib/dashboardData'
import { cacheInstanceName, readCachedInstanceName, titleFor } from './lib/instanceName'
import { createRefreshScheduler, type RefreshScheduler } from './lib/refreshScheduler'
import { useResizableSidebar } from './hooks/useResizableSidebar'
import { OverviewTab } from './tabs/OverviewTab'
import { IndexHealthSection } from './tabs/IndexHealthSection'
import { CorpusChart } from './components/CorpusChart'
import { WatchersPanel } from './components/WatchersPanel'
import { MemoryTab } from './tabs/MemoryTab'
import { ActivityTab } from './tabs/ActivityTab'
import { AnalyticsTab } from './tabs/AnalyticsTab'
import { RecentTab } from './tabs/RecentTab'
import { SettingsTab } from './tabs/SettingsTab'

// How long an indexing toast held open for its queue lingers after the queue drains.
const INDEX_DRAIN_CLOSE_MS = 1000

const NAV = [
  { id: 'overview', label: 'Overview' },
  { id: 'memory', label: 'Memory' },
  { id: 'activity', label: 'Activity' },
  { id: 'analytics', label: 'Analytics' },
  { id: 'recent', label: 'Recent' },
  { id: 'settings', label: 'Settings' },
] as const

type TabId = (typeof NAV)[number]['id']

const MEMORY_SUB_TABS: readonly MemorySubTab[] = [
  'explorer',
  'timeline',
  'preferences',
  'virtual-context',
  'doc-sources',
]

function parseUrlState(): { tab: TabId; sub: MemorySubTab; ref: string } {
  if (typeof window === 'undefined') {
    return { tab: 'overview', sub: 'explorer', ref: '' }
  }
  const params = new URLSearchParams(window.location.search)
  const rawTab = params.get('tab')
  const tab: TabId = NAV.some((n) => n.id === rawTab) ? (rawTab as TabId) : 'overview'
  const rawSub = params.get('sub')
  const sub: MemorySubTab = MEMORY_SUB_TABS.includes(rawSub as MemorySubTab)
    ? (rawSub as MemorySubTab)
    : 'explorer'
  const ref = params.get('ref')?.trim() || ''
  return { tab, sub, ref }
}

function buildUrlForState(nextTab: TabId, nextSub: MemorySubTab, nextRef: string): string {
  const params = new URLSearchParams(window.location.search)
  if (nextTab === 'overview') {
    params.delete('tab')
    params.delete('sub')
    params.delete('ref')
  } else if (nextTab === 'memory') {
    params.set('tab', 'memory')
    params.set('sub', nextSub)
    if (nextRef) {
      params.set('ref', nextRef)
    } else {
      params.delete('ref')
    }
  } else {
    params.set('tab', nextTab)
    params.delete('sub')
    params.delete('ref')
  }
  const qsStr = params.toString()
  return `${window.location.pathname}${qsStr ? `?${qsStr}` : ''}${window.location.hash}`
}

const TAB_HINTS: Record<TabId, string> = {
  overview: 'Server and embedder health, activity, the last 7 days, virtual context, and file watchers',
  memory: 'Knowledge base explorer, timeline, preferences, virtual context, and cached docs',
  activity: 'Query volume and token savings over time',
  analytics: 'Tool performance, symbol mix, and import graph',
  recent: 'MCP calls, indexing events, and server logs',
  settings: 'Embedding, watchers, retention, projects, and agent integration',
}

function DashboardInner() {
  const { showToast, releaseToastGroup } = useToast()
  const indexDrainGens = useRef(new Map<string, number>())
  const { width: sidebarWidth, onPointerDown: onSidebarResize } = useResizableSidebar()
  const initialUrl = useMemo(() => parseUrlState(), [])
  const [tab, setTab] = useState<TabId>(initialUrl.tab)
  const [memorySubTab, setMemorySubTab] = useState<MemorySubTab>(initialUrl.sub)
  const [selectedKBRef, setSelectedKBRef] = useState<string>(initialUrl.ref)
  const [kbRefreshNonce, setKbRefreshNonce] = useState(0)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [projectId, setProjectId] = useState('')
  const [projects, setProjects] = useState<{ path: string; name: string }[]>([])
  const [health, setHealth] = useState<Health | null>(null)
  const [stats, setStats] = useState<Stats | null>(null)
  const [weeklyDigest, setWeeklyDigest] = useState<WeeklyDigest | null>(null)
  const [featureCoverage, setFeatureCoverage] = useState<FeatureCoverage | null>(null)
  const [contextSessions, setContextSessions] = useState<ContextSessionsResponse | null>(null)
  const [handoffTrees, setHandoffTrees] = useState<HandoffTreesResponse | null>(null)
  const [hostUsage, setHostUsage] = useState<HostUsageResponse | null>(null)
  const [indexHealth, setIndexHealth] = useState<IndexHealth | null>(null)
  const [memory, setMemory] = useState<MemoryData | null>(null)
  const [settings, setSettings] = useState<SettingsData | null>(null)
  const [mcpTier, setMcpTier] = useState<MCPTier | null>(null)
  const [timeseries, setTimeseries] = useState<TimeseriesPoint[] | null>(null)
  const [timeseriesInterval, setTimeseriesInterval] = useState<'daily' | 'hourly'>('daily')
  const [tools, setTools] = useState<ToolStat[] | null>(null)
  const [symbols, setSymbols] = useState<{ kind: string; count: number }[] | null>(null)
  const [languages, setLanguages] = useState<{ language: string; count: number }[] | null>(null)
  const [imports, setImports] = useState<{ target: string; count: number }[] | null>(null)
  const [recentMcp, setRecentMcp] = useState<import('./api/types').RecentQuery[] | null>(null)
  const [recentIdx, setRecentIdx] = useState<import('./api/types').RecentQuery[] | null>(null)
  const [docSourcesPage, setDocSourcesPage] = useState(1)
  const [loadErrors, setLoadErrors] = useState<string[]>([])
  const [abnormalDismissed, setAbnormalDismissed] = useState(false)

  const pid = projectId || undefined

  // The fetchers read the current filters from here, so one scheduler serves every change.
  const params = useRef({ pid, timeseriesInterval, docSourcesPage })
  params.current = { pid, timeseriesInterval, docSourcesPage }
  const scheduler = useRef<RefreshScheduler<DataKey> | null>(null)
  const failing = useRef(new Map<DataKey, string>())

  const fetchKey = useCallback(
    (key: DataKey): Promise<void> => {
      const at = params.current
      // Drops a response that was requested for a filter the user has since changed.
      const current = () => params.current.pid === at.pid && params.current.timeseriesInterval === at.timeseriesInterval && params.current.docSourcesPage === at.docSourcesPage
      const run = <T,>(task: Promise<T>, apply: (v: T) => void) =>
        task.then(
          (v) => {
            if (current()) apply(v)
            if (failing.current.delete(key)) setLoadErrors([...failing.current.values()])
          },
          (e) => {
            const message = `${key}: ${e instanceof Error ? e.message : String(e)}`
            // The banner lists what is failing; toast only when a key starts failing or its error changes.
            if (failing.current.get(key) !== message) showToast(message, 'error')
            failing.current.set(key, message)
            setLoadErrors([...failing.current.values()])
          },
        )
      switch (key) {
        case 'health':
          return run(api.health(), setHealth)
        case 'stats':
          return run(api.stats(at.pid), setStats)
        case 'weeklyDigest':
          return run(api.weeklyDigest(at.pid), setWeeklyDigest)
        case 'featureCoverage':
          return run(api.featureCoverage(at.pid), setFeatureCoverage)
        case 'contextSessions':
          return run(api.contextSessions(at.pid), setContextSessions)
        case 'handoffTrees':
          return run(api.handoffTrees(), setHandoffTrees)
        case 'hostUsage':
          return run(api.hostUsage(), setHostUsage)
        case 'indexHealth':
          return run(api.indexHealth(at.pid), setIndexHealth)
        case 'memory':
          return run(api.memory(at.pid, at.docSourcesPage), setMemory)
        case 'settings':
          return run(api.settings(), setSettings)
        case 'mcpTier':
          return run(api.mcpTier(), setMcpTier)
        case 'timeseries':
          return run(api.timeseries(at.pid, at.timeseriesInterval), setTimeseries)
        case 'tools':
          return run(api.tools(at.pid), setTools)
        case 'symbolKinds':
          return run(api.symbolKinds(at.pid), setSymbols)
        case 'languageStats':
          return run(api.languageStats(at.pid), setLanguages)
        case 'topImports':
          return run(api.topImports(at.pid), setImports)
        case 'recent':
          return run(api.recentSplit(at.pid), (r) => {
            setRecentMcp(r.mcp)
            setRecentIdx(r.indexing)
          })
        case 'projects':
          return run(api.projects(), (list) => {
            const rows = Array.isArray(list) ? list : []
            setProjects(
              rows.map((p) => ({
                path: p.path ?? p.Path ?? '',
                name: p.name ?? p.Name ?? p.path ?? p.Path ?? '',
              })),
            )
          })
      }
    },
    [showToast],
  )

  /** Refreshes after something the user did: skips the pacing that server pushes get. */
  const load = useCallback((keys: readonly DataKey[]) => scheduler.current?.request(keys, { force: true }), [])
  /** Refreshes because the server said data changed: paced, one request per endpoint. */
  const refresh = useCallback((keys: readonly DataKey[]) => scheduler.current?.request(keys), [])

  const loadAll = useCallback(() => load(ALL_DATA_KEYS), [load])

  const [rememberedName] = useState(readCachedInstanceName)
  const loadedName = settings?.InstanceNameEffective || health?.InstanceName
  const instanceName = loadedName ?? rememberedName

  useEffect(() => {
    if (loadedName !== undefined) cacheInstanceName(loadedName)
  }, [loadedName])

  useEffect(() => {
    document.title = titleFor(instanceName)
  }, [instanceName])

  const faviconURL = settings?.InstanceFaviconURL
  useEffect(() => {
    if (faviconURL) setFavicon(faviconURL)
  }, [faviconURL])

  useEffect(() => {
    if (settings?.InstanceScope) setInstanceScope(settings.InstanceScope)
  }, [settings?.InstanceScope])

  useEffect(() => {
    const s = createRefreshScheduler<DataKey>({ fetch: fetchKey, minIntervalMs: minRefreshMs })
    scheduler.current = s
    const onVisibility = () => s.setHidden(document.hidden)
    onVisibility()
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      document.removeEventListener('visibilitychange', onVisibility)
      s.dispose()
      scheduler.current = null
    }
  }, [fetchKey])

  // Each tab fetches only what it shows; data for other tabs loads when they are opened.
  useEffect(() => {
    scheduler.current?.setActive(keysForTab(tab))
  }, [tab, fetchKey])

  useEffect(() => {
    const starting = health?.EmbedderState === 'loading' || health?.EmbedderState === 'starting'
    if (!starting) return
    const id = window.setInterval(() => refresh(['health', 'stats', 'indexHealth', 'memory', 'settings']), 2500)
    return () => window.clearInterval(id)
  }, [health?.EmbedderState, refresh])

  // A changed filter reloads what depends on it; keys the tab doesn't show wait until it does.
  const applied = useRef(params.current)
  useEffect(() => {
    const prev = applied.current
    applied.current = { pid, timeseriesInterval, docSourcesPage }
    if (prev.pid !== pid) load(PROJECT_SCOPED_KEYS)
    else if (prev.timeseriesInterval !== timeseriesInterval) load(['timeseries'])
    else if (prev.docSourcesPage !== docSourcesPage) load(['memory'])
  }, [pid, timeseriesInterval, docSourcesPage, load])

  useEffect(() => {
    setDocSourcesPage(1)
  }, [pid])

  const syncHistory = useCallback((nextTab: TabId, nextSub: MemorySubTab, nextRef: string, replace = false) => {
    if (typeof window === 'undefined') return
    const target = buildUrlForState(nextTab, nextSub, nextRef)
    const current = `${window.location.pathname}${window.location.search}${window.location.hash}`
    if (target === current) return
    if (replace) {
      window.history.replaceState(null, '', target)
    } else {
      window.history.pushState(null, '', target)
    }
  }, [])

  useEffect(() => {
    const onPopState = () => {
      const next = parseUrlState()
      setTab(next.tab)
      setMemorySubTab(next.sub)
      setSelectedKBRef(next.ref)
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [])

  const handleTabChange = useCallback(
    (nextTab: TabId) => {
      setTab(nextTab)
      setMobileOpen(false)
      syncHistory(nextTab, memorySubTab, selectedKBRef)
    },
    [memorySubTab, selectedKBRef, syncHistory],
  )

  const handleSubTabChange = useCallback(
    (nextSub: MemorySubTab) => {
      setMemorySubTab(nextSub)
      syncHistory('memory', nextSub, selectedKBRef)
    },
    [selectedKBRef, syncHistory],
  )

  const handleSelectRef = useCallback(
    (nextRef?: string | null) => {
      const normalized = nextRef?.trim() || ''
      setSelectedKBRef(normalized)
      syncHistory('memory', memorySubTab, normalized)
    },
    [memorySubTab, syncHistory],
  )

  useWebSocket(
    (panels) => {
      const keys = panelsToKeys(panels)
      if (keys.includes('kb')) {
        setKbRefreshNonce((n) => n + 1)
      }
      const loadKeys = keys.filter((k): k is DataKey => k !== 'kb')
      if (loadKeys.length) refresh(loadKeys)
    },
    (data) => {
      const message = `${data.toolName}: ${data.query?.slice(0, 40)}`
      const project = data.project
      if (!project) return showToast(message, 'info')
      const pending = Number(data.pending) || 0
      const hold = shouldHoldIndexToast(pending, Number(data.drainGen) || 0, indexDrainGens.current.get(project))
      showToast(hold && pending > 1 ? `${message} · ${pending} pending` : message, 'info', { group: project, hold })
    },
    (data) => {
      indexDrainGens.current.set(data.project, Number(data.drainGen) || 0)
      releaseToastGroup(data.project, INDEX_DRAIN_CLOSE_MS)
    },
  )

  const drawer = (
    <Box sx={{ width: '100%', p: 2, boxSizing: 'border-box', height: '100%' }}>
      <Typography variant="h6" sx={{ fontWeight: 700 }} gutterBottom>
        AST Context Cache
      </Typography>
      {instanceName && (
        <Typography variant="subtitle2" color="primary.main" sx={{ fontWeight: 600, mt: -1, mb: 0.5 }}>
          {instanceName}
        </Typography>
      )}
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 2 }}>
        Operator dashboard
      </Typography>
      <List dense>
        {NAV.map((item) => (
          <ListItemButton key={item.id} selected={tab === item.id} onClick={() => handleTabChange(item.id)} aria-current={tab === item.id ? 'page' : undefined}>
            <ListItemText primary={item.label} />
          </ListItemButton>
        ))}
      </List>
    </Box>
  )

  const title = useMemo(() => NAV.find((n) => n.id === tab)?.label ?? 'Dashboard', [tab])

  return (
    <Box sx={{ display: 'flex', minHeight: '100vh', width: '100%' }}>
      <Drawer variant="temporary" open={mobileOpen} onClose={() => setMobileOpen(false)} ModalProps={{ keepMounted: true }} sx={{ display: { xs: 'block', md: 'none' } }}>
        {drawer}
      </Drawer>
      <Drawer
        variant="permanent"
        open
        sx={{
          display: { xs: 'none', md: 'block' },
          width: sidebarWidth,
          flexShrink: 0,
          '& .MuiDrawer-paper': {
            width: sidebarWidth,
            boxSizing: 'border-box',
            position: 'relative',
            height: '100vh',
            borderRight: '1px solid',
            borderColor: 'divider',
            overflowY: 'auto',
            overflowX: 'hidden',
          },
        }}
      >
        {drawer}
        <Box
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize sidebar"
          onPointerDown={onSidebarResize}
          sx={{
            position: 'absolute',
            top: 0,
            right: 0,
            width: 6,
            height: '100%',
            cursor: 'col-resize',
            zIndex: 1200,
            touchAction: 'none',
            '&:hover, &:active': {
              bgcolor: 'primary.main',
              opacity: 0.35,
            },
          }}
        />
      </Drawer>
      <Box
        component="main"
        sx={{
          flex: '1 1 auto',
          minWidth: 0,
          overflowX: 'hidden',
        }}
      >
        <Toolbar
          sx={{
            gap: 2,
            flexWrap: 'nowrap',
            borderBottom: '1px solid',
            borderColor: 'divider',
            minHeight: 56,
            position: 'sticky',
            top: 0,
            zIndex: 200,
            bgcolor: 'rgba(13,17,23,0.92)',
            backdropFilter: 'blur(10px)',
          }}
        >
          <IconButton edge="start" sx={{ display: { md: 'none' }, flexShrink: 0 }} onClick={() => setMobileOpen(true)} aria-label="Open navigation">
            <MenuIcon />
          </IconButton>
          <Box sx={{ flex: 1, minWidth: 0, maxWidth: '100%' }}>
            <HealthBar health={health} />
          </Box>
          <Autocomplete
            size="small"
            sx={{ minWidth: { xs: 160, md: 220 }, maxWidth: { md: 280 }, flexShrink: 0 }}
            options={projects}
            getOptionLabel={(p) => p.name}
            isOptionEqualToValue={(a, b) => a.path === b.path}
            value={projects.find((p) => p.path === projectId) || null}
            onChange={(_e, v) => setProjectId(v?.path || '')}
            renderInput={(params) => <TextField {...params} placeholder="All projects" />}
          />
        </Toolbar>
        <Box sx={{ p: 3, maxWidth: 1200, mx: 'auto' }}>
          {loadErrors.length > 0 && (
            <Alert
              severity="warning"
              sx={{ mb: 2 }}
              action={
                <Button color="inherit" size="small" onClick={() => loadAll()}>
                  Retry
                </Button>
              }
            >
              Some dashboard APIs failed. Ensure ast-mcp is running on port 7830 ({window.location.origin}).
              {loadErrors.slice(0, 2).map((e) => (
                <Box component="div" key={e} sx={{ fontFamily: 'ui-monospace, monospace', fontSize: 11, mt: 0.5 }}>
                  {e}
                </Box>
              ))}
            </Alert>
          )}
          <Box sx={{ mb: 2 }}>
            <Typography variant="h5" sx={{ fontWeight: 600 }}>
              {title}
            </Typography>
            <Typography variant="body2" color="text.secondary">
              {TAB_HINTS[tab]}
            </Typography>
          </Box>
          {tab === 'overview' && (
            <ErrorBoundary
              label="Overview"
              onRetry={() => load(['indexHealth', 'health', 'projects', 'settings', 'stats', 'weeklyDigest', 'featureCoverage', 'contextSessions', 'handoffTrees'])}
            >
              {!!health?.AbnormalPreviousRun && !abnormalDismissed && (
                <Alert severity="warning" sx={{ mb: 2 }} onClose={() => setAbnormalDismissed(true)}>
                  Restarted after abnormal exit
                </Alert>
              )}
              <IndexHealthSection data={indexHealth} onRefresh={() => load(['indexHealth', 'health', 'projects', 'settings'])} />
              <OverviewTab
                stats={stats}
                weeklyDigest={weeklyDigest}
                featureCoverage={featureCoverage}
                contextSessions={contextSessions}
                handoffTrees={handoffTrees}
                hostUsage={hostUsage}
                projectPath={pid}
                onChanged={() => load(['stats', 'weeklyDigest', 'featureCoverage', 'contextSessions', 'indexHealth'])}
                onHandoffsChanged={() => load(['handoffTrees', 'stats'])}
              />
              {indexHealth && (
                <WatchersPanel
                  watchers={indexHealth.Watchers || []}
                  onRefresh={() => load(['indexHealth', 'health', 'projects', 'settings'])}
                />
              )}
              {indexHealth && (
                <Box sx={{ mt: 2 }}>
                  <CorpusChart data={indexHealth} />
                </Box>
              )}
            </ErrorBoundary>
          )}
          {tab === 'memory' && (() => {
            const memoryKbProps: {
              projectId?: string
              kbRefreshNonce: number
              subTab: MemorySubTab
              selectedRef: string
              onSubTabChange: (sub: MemorySubTab) => void
              onSelectRef: (ref?: string | null) => void
            } = {
              projectId: pid,
              kbRefreshNonce,
              subTab: memorySubTab,
              selectedRef: selectedKBRef,
              onSubTabChange: handleSubTabChange,
              onSelectRef: handleSelectRef,
            }
            return (
              <ErrorBoundary label="Memory" onRetry={() => load(['memory'])}>
                <MemoryTab
                  data={memory}
                  onRefresh={() => load(['memory'])}
                  docSourcesPage={docSourcesPage}
                  onDocSourcesPageChange={setDocSourcesPage}
                  {...memoryKbProps}
                />
              </ErrorBoundary>
            )
          })()}
          {tab === 'activity' && (
            <ErrorBoundary label="Activity" onRetry={() => load(['timeseries'])}>
              <ActivityTab data={timeseries} interval={timeseriesInterval} onIntervalChange={setTimeseriesInterval} />
            </ErrorBoundary>
          )}
          {tab === 'analytics' && (
            <ErrorBoundary label="Analytics" onRetry={() => load(['tools', 'symbolKinds', 'languageStats', 'topImports'])}>
              <AnalyticsTab tools={tools} symbols={symbols} languages={languages} imports={imports} />
            </ErrorBoundary>
          )}
          {tab === 'recent' && (
            <ErrorBoundary label="Recent" onRetry={() => load(['recent'])}>
              <RecentTab mcp={recentMcp} indexing={recentIdx} />
            </ErrorBoundary>
          )}
          {tab === 'settings' && (
            <ErrorBoundary label="Settings" onRetry={() => load(['settings', 'indexHealth', 'projects', 'mcpTier'])}>
              <SettingsTab data={settings} mcpTier={mcpTier} indexHealth={indexHealth} onRefresh={() => load(['settings', 'indexHealth', 'projects'])} />
            </ErrorBoundary>
          )}
        </Box>
      </Box>
    </Box>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <DashboardInner />
    </ToastProvider>
  )
}
