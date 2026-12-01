import type { HandoffChildView, HandoffStatus, HandoffTreeView, HandoffView } from '../api/types'

/** A handoff with its children, each carrying the handoffs it created in turn. */
export interface HandoffNode {
  handoff: HandoffView
  children: ChildNode[]
}

/** A child session and the nested handoffs it created (HO-8). */
export interface ChildNode {
  child: HandoffChildView
  handoffs: HandoffNode[]
}

/** Status order for children: live work first, then outcomes that need a look, then the rest. */
const STATUS_ORDER: Record<HandoffStatus, number> = {
  open: 0,
  failed: 1,
  partial: 2,
  done: 3,
  abandoned: 4,
}

export const HANDOFF_STATUSES: HandoffStatus[] = ['open', 'failed', 'partial', 'done', 'abandoned']

/** Chip color per child status. */
export const STATUS_COLOR: Record<HandoffStatus, 'info' | 'error' | 'warning' | 'success' | 'default'> = {
  open: 'info',
  failed: 'error',
  partial: 'warning',
  done: 'success',
  abandoned: 'default',
}

const compareChildren = (a: HandoffChildView, b: HandoffChildView): number =>
  STATUS_ORDER[a.status] - STATUS_ORDER[b.status] ||
  b.last_activity_at.localeCompare(a.last_activity_at) ||
  a.session_id.localeCompare(b.session_id)

const compareHandoffs = (a: HandoffView, b: HandoffView): number =>
  a.created_at.localeCompare(b.created_at) || a.handoff.localeCompare(b.handoff)

/**
 * Nests a tree's flat handoff list: handoffs the root created are the top level, and a nested
 * handoff hangs under the child session that created it. A handoff that can't be reached that
 * way (its creating child isn't in the tree, or malformed data loops) is kept at the top level
 * rather than dropped. Handoffs are in creation order; children are sorted by status (open
 * first), then most recent activity.
 */
export const buildHandoffNodes = (tree: HandoffTreeView): HandoffNode[] => {
  const handoffs = [...tree.handoffs].sort(compareHandoffs)
  const childIds = new Set(handoffs.flatMap((h) => h.children.map((c) => c.session_id)))
  const byCreator = new Map<string, HandoffView[]>()
  const top: HandoffView[] = []
  for (const h of handoffs) {
    const creator = h.parent_child_session_id ?? ''
    if (creator === '' || !childIds.has(creator)) {
      top.push(h)
      continue
    }
    byCreator.set(creator, [...(byCreator.get(creator) ?? []), h])
  }
  const placed = new Set<string>()
  const build = (h: HandoffView): HandoffNode => {
    placed.add(h.handoff)
    return {
      handoff: h,
      children: [...h.children].sort(compareChildren).map((child) => ({
        child,
        handoffs: (byCreator.get(child.session_id) ?? []).filter((n) => !placed.has(n.handoff)).map(build),
      })),
    }
  }
  const nodes = top.map(build)
  for (const h of handoffs) {
    if (!placed.has(h.handoff)) nodes.push(build(h))
  }
  return nodes
}

/** Sorts trees for display: live trees before expired ones, then newest first. */
export const sortTrees = (trees: HandoffTreeView[]): HandoffTreeView[] =>
  [...trees].sort(
    (a, b) =>
      Number(a.expired) - Number(b.expired) || b.created_at.localeCompare(a.created_at) || a.tree_id.localeCompare(b.tree_id),
  )

/** Counts a tree's children by status, across every handoff. */
export const statusCounts = (tree: HandoffTreeView): Record<HandoffStatus, number> => {
  const counts: Record<HandoffStatus, number> = { open: 0, failed: 0, partial: 0, done: 0, abandoned: 0 }
  for (const h of tree.handoffs) {
    for (const c of h.children) counts[c.status] = (counts[c.status] ?? 0) + 1
  }
  return counts
}

/** Formats a repeat rate (0–1) as a whole percentage, or "—" when there were no searches. */
export const formatRepeatRate = (rate: number, searches: number): string =>
  searches > 0 ? `${Math.round(rate * 100)}%` : '—'

/** Claims badge text: "2 held · 1 queued", or "" when there are none. */
export const claimsLabel = (active: number, queued: number): string =>
  [active > 0 ? `${active} held` : '', queued > 0 ? `${queued} queued` : ''].filter(Boolean).join(' · ')

/** Parses a handoff time ("YYYY-MM-DD HH:MM:SS", UTC) to epoch ms; NaN when malformed. */
export const parseHandoffTime = (s: string): number => Date.parse(`${s.replace(' ', 'T')}Z`)

/** Short relative age ("45s", "12m", "3h", "2d") of a handoff time; "" when malformed. */
export const formatAge = (s: string, now: number = Date.now()): string => {
  const at = parseHandoffTime(s)
  if (Number.isNaN(at)) return ''
  const sec = Math.max(0, Math.round((now - at) / 1000))
  if (sec < 60) return `${sec}s`
  if (sec < 3600) return `${Math.floor(sec / 60)}m`
  if (sec < 86400) return `${Math.floor(sec / 3600)}h`
  return `${Math.floor(sec / 86400)}d`
}

/** The top-level handoffs of a tree, oldest first. */
const rootHandoffs = (tree: HandoffTreeView): HandoffView[] =>
  [...tree.handoffs].filter((h) => !h.parent_child_session_id).sort(compareHandoffs)

/**
 * A readable name for a tree: the label of the first handoff its root created (the first words
 * of that brief when none was given), falling back to the root session id.
 */
export const treeName = (tree: HandoffTreeView): string => {
  const first = rootHandoffs(tree)[0] ?? [...tree.handoffs].sort(compareHandoffs)[0]
  return first?.label?.trim() || tree.root_session_id
}

export const projectName = (path?: string): string => path?.split('/').filter(Boolean).pop() ?? ''

/** How many child sessions a tree has, across every handoff. */
export const childCount = (tree: HandoffTreeView): number => tree.handoffs.reduce((n, h) => n + h.children.length, 0)

export type TreeSortKey = 'name' | 'project' | 'children' | 'tokens' | 'saved' | 'active'
export interface TreeSort {
  key: TreeSortKey
  direction: 'asc' | 'desc'
}

/** Default order: live trees first, most recently active on top. */
export const DEFAULT_TREE_SORT: TreeSort = { key: 'active', direction: 'desc' }

const sortValue = (tree: HandoffTreeView, key: TreeSortKey): string | number => {
  switch (key) {
    case 'name':
      return treeName(tree).toLowerCase()
    case 'project':
      return projectName(tree.project_path).toLowerCase()
    case 'children':
      return childCount(tree)
    case 'tokens':
      return tree.tokens_used
    case 'saved':
      return tree.tokens_saved
    case 'active':
      return tree.last_access_at
  }
}

/** Sorts a copy of the trees. Sorting by last activity keeps expired trees below live ones. */
export const sortTreesBy = (trees: HandoffTreeView[], sort: TreeSort): HandoffTreeView[] => {
  const dir = sort.direction === 'asc' ? 1 : -1
  return [...trees].sort((a, b) => {
    if (sort.key === 'active' && a.expired !== b.expired) return Number(a.expired) - Number(b.expired)
    const va = sortValue(a, sort.key)
    const vb = sortValue(b, sort.key)
    const cmp = typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))
    return dir * cmp || a.tree_id.localeCompare(b.tree_id)
  })
}

/** Keeps trees whose name, project, session id, or a child's label contains every word typed. */
export const filterTrees = (trees: HandoffTreeView[], query: string): HandoffTreeView[] => {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (words.length === 0) return trees
  return trees.filter((tree) => {
    const hay = [
      treeName(tree),
      tree.root_session_id,
      tree.tree_id,
      tree.project_path ?? '',
      ...tree.handoffs.flatMap((h) => [h.label ?? '', ...h.children.map((c) => c.label ?? '')]),
    ]
      .join('\n')
      .toLowerCase()
    return words.every((w) => hay.includes(w))
  })
}

/** Label for a session id inside a tree: the child's label, "parent" for the root, else the id. */
export const sessionLabel = (tree: HandoffTreeView, sessionId: string): string => {
  if (sessionId === tree.root_session_id) return 'parent session'
  for (const h of tree.handoffs) {
    const child = h.children.find((c) => c.session_id === sessionId)
    if (child) return child.label?.trim() || h.label?.trim() || sessionId
  }
  return sessionId
}
