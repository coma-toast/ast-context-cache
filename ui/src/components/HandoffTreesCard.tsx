import { useEffect, useMemo, useState } from 'react'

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
  DialogContentText,
  DialogTitle,
  Drawer,
  IconButton,
  List,
  ListItem,
  Skeleton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TableSortLabel,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material'

import CloseIcon from '@mui/icons-material/Close'
import DeleteSweepIcon from '@mui/icons-material/DeleteSweep'

import type { HandoffTreeDetail, HandoffTreeView, HandoffTreesResponse } from '../api/types'

import { useToast } from '../context/ToastContext'

import { api } from '../api/client'
import { chartColors } from '../lib/chartColors'
import {
  buildHandoffNodes,
  childCount,
  claimsLabel,
  DEFAULT_TREE_SORT,
  filterTrees,
  formatAge,
  formatRepeatRate,
  HANDOFF_STATUSES,
  projectName,
  sessionLabel,
  sortTreesBy,
  STATUS_COLOR,
  statusCounts,
  treeName,
  type ChildNode,
  type HandoffNode,
  type TreeSort,
  type TreeSortKey,
} from '../lib/handoffTree'
import { formatStat } from './HealthBar'

const MONO = '"JetBrains Mono", ui-monospace, monospace'
const INDENT = 2
/** Scratchpad entries shown before "Show all". */
const ENTRIES_PREVIEW = 8

interface HandoffTreesCardProps {
  data: HandoffTreesResponse | null
  /** Called after a flush so the parent reloads the trees. */
  onChanged?: () => void
}

const COLUMNS: { key: TreeSortKey; label: string; align?: 'right'; hint?: string }[] = [
  { key: 'name', label: 'Tree' },
  { key: 'project', label: 'Project' },
  { key: 'children', label: 'Children' },
  { key: 'tokens', label: 'Tokens', align: 'right', hint: 'Scratchpad and snapshot tokens used, against the per-tree cap' },
  { key: 'saved', label: 'Saved', align: 'right', hint: 'Tokens children did not have to re-read because the handoff carried them' },
  { key: 'active', label: 'Last active', align: 'right' },
]

/**
 * Handoff trees (OB-4) as a sortable, filterable table: one line per tree, named after its first
 * handoff rather than a raw session id. Clicking a row opens a drawer with the tree's briefs,
 * each child's result, the scratchpad, and who holds which file claim. Expired trees can be
 * flushed together.
 */
export const HandoffTreesCard = ({ data, onChanged }: HandoffTreesCardProps) => {
  const { showToast } = useToast()
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<TreeSort>(DEFAULT_TREE_SORT)
  const [openId, setOpenId] = useState<string | null>(null)
  const [flushTargets, setFlushTargets] = useState<HandoffTreeView[] | null>(null)
  const [flushing, setFlushing] = useState(false)

  const all = useMemo(() => data?.trees ?? [], [data])
  const rows = useMemo(() => sortTreesBy(filterTrees(all, query), sort), [all, query, sort])
  const expired = useMemo(() => all.filter((t) => t.expired), [all])
  const openTree = all.find((t) => t.tree_id === openId) ?? null

  const flush = async (targets: HandoffTreeView[]) => {
    setFlushing(true)
    let done = 0
    try {
      for (const tree of targets) {
        await api.flushHandoffTree(tree.tree_id)
        done++
      }
      showToast(`Flushed ${done} handoff tree${done === 1 ? '' : 's'}`, 'success')
    } catch (e) {
      const reason = e instanceof Error ? e.message : 'Flush failed'
      showToast(done > 0 ? `Flushed ${done} of ${targets.length} trees, then: ${reason}` : reason, 'error')
    } finally {
      setFlushing(false)
      setFlushTargets(null)
      if (targets.some((t) => t.tree_id === openId)) setOpenId(null)
      onChanged?.()
    }
  }

  const onSort = (key: TreeSortKey) =>
    setSort((prev) => (prev.key === key ? { key, direction: prev.direction === 'asc' ? 'desc' : 'asc' } : { key, direction: key === 'name' || key === 'project' ? 'asc' : 'desc' }))

  return (
    <Card variant="outlined" data-testid="handoff-trees-card">
      <CardContent sx={{ pb: '16px !important' }}>
        <Stack direction="row" spacing={1} sx={{ alignItems: 'center', mb: 1, flexWrap: 'wrap' }} useFlexGap>
          <Typography variant="subtitle2">Handoff trees</Typography>
          {data && (
            <Typography variant="caption" color="text.secondary">
              {all.length} tree{all.length === 1 ? '' : 's'} · 24h child repeat-search rate {Math.round(data.repeat_search_ratio_24h * 100)}%
            </Typography>
          )}
          <Box sx={{ flex: 1 }} />
          {all.length > 0 && (
            <TextField
              size="small"
              placeholder="Filter by name, project or session"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              slotProps={{ htmlInput: { 'aria-label': 'Filter handoff trees' } }}
              sx={{ width: { xs: '100%', sm: 260 } }}
            />
          )}
          {expired.length > 0 && (
            <Button size="small" variant="outlined" color="inherit" startIcon={<DeleteSweepIcon fontSize="small" />} disabled={flushing} onClick={() => setFlushTargets(expired)}>
              Flush all expired ({expired.length})
            </Button>
          )}
        </Stack>
        {!data && (
          <Typography variant="body2" color="text.secondary">
            Loading handoff trees…
          </Typography>
        )}
        {data && all.length === 0 && (
          <Typography variant="body2" color="text.secondary">
            No handoff trees. A tree appears when an agent hands work to a subagent with the handoff tool.
          </Typography>
        )}
        {all.length > 0 && rows.length === 0 && (
          <Typography variant="body2" color="text.secondary">
            No trees match “{query}”.
          </Typography>
        )}
        {rows.length > 0 && (
          <Box sx={{ overflowX: 'auto' }}>
            <Table size="small" sx={{ '& td, & th': { px: 1 } }}>
              <TableHead>
                <TableRow>
                  {COLUMNS.map((col) => (
                    <TableCell key={col.key} align={col.align} sortDirection={sort.key === col.key ? sort.direction : false}>
                      <Tooltip title={col.hint ?? ''} placement="top">
                        <TableSortLabel active={sort.key === col.key} direction={sort.key === col.key ? sort.direction : 'asc'} onClick={() => onSort(col.key)}>
                          {col.label}
                        </TableSortLabel>
                      </Tooltip>
                    </TableCell>
                  ))}
                </TableRow>
              </TableHead>
              <TableBody>
                {rows.map((tree) => (
                  <TreeRow key={tree.tree_id} tree={tree} selected={tree.tree_id === openId} onOpen={() => setOpenId(tree.tree_id)} />
                ))}
              </TableBody>
            </Table>
          </Box>
        )}
      </CardContent>
      <TreeDrawer tree={openTree} onClose={() => setOpenId(null)} onFlush={(t) => setFlushTargets([t])} flushDisabled={flushing} />
      <Dialog open={flushTargets !== null} onClose={() => !flushing && setFlushTargets(null)} aria-labelledby="flush-tree-title">
        <DialogTitle id="flush-tree-title">{flushTargets && flushTargets.length > 1 ? `Flush ${flushTargets.length} expired trees?` : 'Flush handoff tree?'}</DialogTitle>
        <DialogContent>
          <DialogContentText component="div">
            This deletes {flushTargets && flushTargets.length > 1 ? 'these trees' : 'this tree'}: every handoff, each child session's notes and results, the scratchpad, and claims. Memory promoted to the
            parent session stays. This can't be undone.
            <Box component="ul" sx={{ pl: 2.5, mb: 0, maxHeight: 200, overflowY: 'auto' }}>
              {(flushTargets ?? []).map((t) => (
                <li key={t.tree_id}>
                  {treeName(t)}{' '}
                  <Box component="span" sx={{ fontFamily: MONO, fontSize: 12, color: 'text.secondary' }}>
                    {t.root_session_id}
                  </Box>
                </li>
              ))}
            </Box>
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setFlushTargets(null)} disabled={flushing}>
            Cancel
          </Button>
          <Button color="error" variant="contained" disabled={flushing} onClick={() => flushTargets && void flush(flushTargets)}>
            {flushing ? 'Flushing…' : flushTargets && flushTargets.length > 1 ? `Flush ${flushTargets.length} trees` : 'Flush tree'}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  )
}

const StatusChips = ({ tree }: { tree: HandoffTreeView }) => {
  const counts = statusCounts(tree)
  const claims = claimsLabel(tree.active_claims, tree.queued_claims)
  return (
    <Stack direction="row" spacing={0.5} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
      {HANDOFF_STATUSES.filter((s) => counts[s] > 0).map((s) => (
        <Chip key={s} size="small" color={STATUS_COLOR[s]} variant="outlined" label={`${counts[s]} ${s}`} sx={{ height: 20, fontSize: 11 }} />
      ))}
      {childCount(tree) === 0 && (
        <Typography variant="caption" color="text.secondary">
          not opened
        </Typography>
      )}
      {claims && <Chip size="small" variant="outlined" label={claims} sx={{ height: 20, fontSize: 11, borderColor: chartColors.orange, color: chartColors.orange }} />}
    </Stack>
  )
}

const TreeRow = ({ tree, selected, onOpen }: { tree: HandoffTreeView; selected: boolean; onOpen: () => void }) => {
  const name = treeName(tree)
  const usagePct = tree.tokens_max > 0 ? Math.round((tree.tokens_used / tree.tokens_max) * 100) : 0
  return (
    <TableRow
      hover
      selected={selected}
      onClick={onOpen}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          onOpen()
        }
      }}
      tabIndex={0}
      aria-label={`Open handoff tree ${name}`}
      sx={{ cursor: 'pointer', opacity: tree.expired ? 0.65 : 1, '&:last-child td': { borderBottom: 0 } }}
      data-testid={`handoff-tree-${tree.tree_id}`}
    >
      <TableCell sx={{ maxWidth: 320 }}>
        <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', minWidth: 0 }}>
          <Typography noWrap sx={{ fontSize: 13, fontWeight: 600, minWidth: 0 }} title={name}>
            {name}
          </Typography>
          {tree.expired && <Chip size="small" label="expired" sx={{ height: 18, fontSize: 10.5, flexShrink: 0 }} />}
        </Stack>
        {name !== tree.root_session_id && (
          <Typography noWrap sx={{ fontFamily: MONO, fontSize: 11, color: 'text.secondary', display: 'block' }} title={`${tree.root_session_id}\n${tree.tree_id}`}>
            {tree.root_session_id}
          </Typography>
        )}
      </TableCell>
      <TableCell sx={{ maxWidth: 160 }}>
        <Typography noWrap sx={{ fontSize: 12.5 }} title={tree.project_path}>
          {projectName(tree.project_path) || '—'}
        </Typography>
      </TableCell>
      <TableCell>
        <StatusChips tree={tree} />
      </TableCell>
      <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
        {formatStat(tree.tokens_used)}
        <Typography component="span" variant="caption" color="text.secondary">
          {' '}
          · {usagePct}%
        </Typography>
      </TableCell>
      <TableCell align="right">{formatStat(tree.tokens_saved)}</TableCell>
      <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
        {formatAge(tree.last_access_at)} ago
      </TableCell>
    </TableRow>
  )
}

const Section = ({ title, count, children }: { title: string; count?: number; children: React.ReactNode }) => (
  <Box sx={{ mt: 2 }}>
    <Typography variant="overline" color="text.secondary" sx={{ display: 'block', lineHeight: 1.8 }}>
      {title}
      {count !== undefined ? ` (${count})` : ''}
    </Typography>
    {children}
  </Box>
)

const TreeDrawer = ({ tree, onClose, onFlush, flushDisabled }: { tree: HandoffTreeView | null; onClose: () => void; onFlush: (tree: HandoffTreeView) => void; flushDisabled: boolean }) => {
  const treeId = tree?.tree_id ?? null
  const [detail, setDetail] = useState<HandoffTreeDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showAllEntries, setShowAllEntries] = useState(false)
  // Reloads when the tree's last activity moves, so an open drawer follows live work.
  const stamp = tree?.last_access_at

  useEffect(() => {
    if (!treeId) return
    let cancelled = false
    setError(null)
    api
      .handoffTreeDetail(treeId)
      .then((d) => {
        if (!cancelled) setDetail(d)
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      })
    return () => {
      cancelled = true
    }
  }, [treeId, stamp])

  useEffect(() => {
    setDetail(null)
    setShowAllEntries(false)
  }, [treeId])

  const loaded = detail && detail.tree_id === treeId ? detail : null
  const entries = loaded ? (showAllEntries ? loaded.entries : loaded.entries.slice(0, ENTRIES_PREVIEW)) : []
  return (
    <Drawer
      anchor="right"
      open={tree !== null}
      onClose={onClose}
      slotProps={{ paper: { sx: { width: { xs: '100%', md: 560 }, maxWidth: '100vw', p: 2.5, backgroundImage: 'none', bgcolor: 'background.default' } } }}
    >
      {tree && (
        <Box data-testid="handoff-tree-drawer">
          <Stack direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
            <Box sx={{ minWidth: 0, flex: 1 }}>
              <Typography variant="h6" sx={{ fontWeight: 600, lineHeight: 1.3 }}>
                {treeName(tree)}
              </Typography>
              <Typography sx={{ fontFamily: MONO, fontSize: 11.5, color: 'text.secondary' }} noWrap title={tree.tree_id}>
                {tree.root_session_id}
                {tree.project_path ? ` · ${projectName(tree.project_path)}` : ''}
              </Typography>
            </Box>
            <Tooltip title="Flush this tree">
              <span>
                <IconButton size="small" color="error" aria-label={`Flush handoff tree ${treeName(tree)}`} disabled={flushDisabled} onClick={() => onFlush(tree)}>
                  <DeleteSweepIcon fontSize="small" />
                </IconButton>
              </span>
            </Tooltip>
            <IconButton size="small" aria-label="Close handoff tree" onClick={onClose}>
              <CloseIcon fontSize="small" />
            </IconButton>
          </Stack>
          <Stack direction="row" spacing={0.75} useFlexGap sx={{ mt: 1, flexWrap: 'wrap', alignItems: 'center' }}>
            <StatusChips tree={tree} />
            {tree.expired && <Chip size="small" label="expired" sx={{ height: 20, fontSize: 11 }} />}
          </Stack>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
            {formatStat(tree.tokens_used)} / {formatStat(tree.tokens_max)} tokens · {tree.entries_used} / {tree.entries_max} entries · delivered {formatStat(tree.tokens_delivered)} · saved{' '}
            {formatStat(tree.tokens_saved)} · repeat searches {formatRepeatRate(tree.repeat_rate, tree.search_calls)} · active {formatAge(tree.last_access_at)} ago
            {tree.expired ? '' : ` · expires ${tree.expires_at} UTC`}
          </Typography>

          {error && (
            <Alert severity="error" sx={{ mt: 2 }}>
              {error}
            </Alert>
          )}

          <Section title="Brief" count={loaded && loaded.briefs.length > 1 ? loaded.briefs.length : undefined}>
            {!loaded && !error && <Skeleton variant="rounded" height={64} />}
            {loaded?.briefs.length === 0 && (
              <Typography variant="body2" color="text.secondary">
                No brief stored.
              </Typography>
            )}
            {loaded?.briefs.map((b) => (
              <Box key={b.handoff} sx={{ mb: 1 }}>
                {loaded.briefs.length > 1 && (
                  <Typography sx={{ fontSize: 12.5, fontWeight: 600 }}>
                    {b.label || b.handoff}
                  </Typography>
                )}
                <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word', maxHeight: 220, overflowY: 'auto', p: 1, borderRadius: 1, bgcolor: 'background.paper', border: '1px solid', borderColor: 'divider' }}>
                  {b.brief}
                </Typography>
              </Box>
            ))}
          </Section>

          <Section title="Children" count={childCount(tree)}>
            <List dense disablePadding>
              {buildHandoffNodes(tree).map((node) => (
                <HandoffNodeView key={node.handoff.handoff} node={node} level={0} />
              ))}
            </List>
          </Section>

          <Section title="File claims" count={loaded?.claims.length}>
            {!loaded && !error && <Skeleton variant="rounded" height={32} />}
            {loaded?.claims.length === 0 && (
              <Typography variant="body2" color="text.secondary">
                No file is claimed.
              </Typography>
            )}
            {loaded?.claims.map((c) => (
              <Box key={c.key} sx={{ mb: 0.75 }} data-testid={`handoff-claim-${c.key}`}>
                <Typography sx={{ fontFamily: MONO, fontSize: 12 }} noWrap title={c.key}>
                  {c.key}
                </Typography>
                <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                  Held by {c.holder_label || sessionLabel(tree, c.holder)}
                  {c.reason ? ` — ${c.reason}` : ''}
                </Typography>
                {(c.queue ?? []).map((q) => (
                  <Typography key={q.session_id} variant="caption" sx={{ display: 'block', color: chartColors.orange }}>
                    Waiting #{q.position}: {sessionLabel(tree, q.session_id)}
                    {q.reason ? ` — ${q.reason}` : ''}
                  </Typography>
                ))}
              </Box>
            ))}
          </Section>

          <Section title="Scratchpad" count={loaded?.entries_total}>
            {!loaded && !error && <Skeleton variant="rounded" height={64} />}
            {loaded?.entries.length === 0 && (
              <Typography variant="body2" color="text.secondary">
                Nothing posted yet.
              </Typography>
            )}
            <Stack spacing={0.75}>
              {entries.map((e) => (
                <Box key={e.id} sx={{ opacity: e.retracted ? 0.55 : 1 }}>
                  <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
                    <Chip size="small" variant="outlined" label={e.type.replace('_', ' ')} sx={{ height: 18, fontSize: 10.5 }} />
                    <Typography variant="caption" color="text.secondary" noWrap>
                      {sessionLabel(tree, e.author)} · {formatAge(e.created_at)} ago{e.retracted ? ' · retracted' : ''}
                    </Typography>
                  </Stack>
                  <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word', textDecoration: e.retracted ? 'line-through' : 'none' }}>
                    {e.text}
                  </Typography>
                </Box>
              ))}
            </Stack>
            {loaded && loaded.entries.length > ENTRIES_PREVIEW && (
              <Button size="small" onClick={() => setShowAllEntries((v) => !v)} sx={{ mt: 0.5, px: 0.5, minWidth: 0 }}>
                {showAllEntries ? 'Show fewer' : `Show ${loaded.entries.length === loaded.entries_total ? `all ${loaded.entries_total}` : `newest ${loaded.entries.length} of ${loaded.entries_total}`}`}
              </Button>
            )}
          </Section>
        </Box>
      )}
    </Drawer>
  )
}

const HandoffNodeView = ({ node, level }: { node: HandoffNode; level: number }) => {
  const { handoff } = node
  return (
    <>
      <ListItem disableGutters sx={{ pl: level * INDENT, py: 0.25, gap: 1 }}>
        <Typography noWrap sx={{ fontSize: 12.5, fontWeight: 600, minWidth: 0, flex: 1 }} title={handoff.handoff}>
          {handoff.label || handoff.handoff}
        </Typography>
        <Chip size="small" variant="outlined" label={handoff.mode} sx={{ height: 18, fontSize: 10.5 }} />
        <Chip size="small" variant="outlined" label={`depth ${handoff.depth}`} sx={{ height: 18, fontSize: 10.5 }} />
      </ListItem>
      {node.children.length === 0 && (
        <ListItem disableGutters sx={{ pl: (level + 1) * INDENT, py: 0 }}>
          <Typography variant="caption" color="text.secondary">
            Not opened yet
          </Typography>
        </ListItem>
      )}
      {node.children.map((c) => (
        <ChildNodeView key={c.child.session_id} node={c} level={level + 1} />
      ))}
    </>
  )
}

/** Why a child's outcome needs a look, in words. */
const OUTCOME_PREFIX: Partial<Record<ChildNode['child']['status'], string>> = {
  partial: 'Ended partial',
  failed: 'Failed',
  abandoned: 'Abandoned',
}

const ChildNodeView = ({ node, level }: { node: ChildNode; level: number }) => {
  const { child } = node
  const claims = claimsLabel(child.active_claims, child.queued_claims)
  const prefix = OUTCOME_PREFIX[child.status]
  return (
    <>
      <ListItem disableGutters sx={{ pl: level * INDENT, py: 0.5, alignItems: 'flex-start', gap: 1 }} data-testid={`handoff-child-${child.session_id}`}>
        <Chip size="small" color={STATUS_COLOR[child.status]} label={child.status} sx={{ height: 18, fontSize: 10.5, mt: 0.25, width: 80, flexShrink: 0 }} />
        <Box sx={{ minWidth: 0, flex: 1 }}>
          <Typography noWrap sx={{ fontSize: 12.5 }} title={child.session_id}>
            {child.label || child.session_id}
          </Typography>
          {(child.summary || prefix) && (
            <Typography variant="body2" sx={{ fontSize: 12.5, wordBreak: 'break-word', color: prefix ? chartColors.orange : 'text.primary' }} title={child.result_ref}>
              {prefix ? `${prefix}${child.summary ? ': ' : ' — no summary given'}` : ''}
              <Box component="span" sx={{ color: 'text.primary' }}>
                {child.summary}
              </Box>
            </Typography>
          )}
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
            delivered {formatStat(child.tokens_delivered)} / {formatStat(child.tokens_available)} · saved {formatStat(child.tokens_saved)} · repeat searches{' '}
            {formatRepeatRate(child.repeat_rate, child.search_calls)} · active {formatAge(child.last_activity_at)} ago
            {child.result_ref ? ` · result ${child.result_ref}` : ''}
          </Typography>
        </Box>
        {claims && <Chip size="small" variant="outlined" label={claims} sx={{ height: 18, fontSize: 10.5, mt: 0.25, borderColor: chartColors.orange, color: chartColors.orange }} />}
      </ListItem>
      {node.handoffs.map((h) => (
        <HandoffNodeView key={h.handoff.handoff} node={h} level={level + 1} />
      ))}
    </>
  )
}
