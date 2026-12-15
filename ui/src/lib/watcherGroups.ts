import type { WatcherInfo } from '../api/types'

export type WatcherSpaceGroup = { space: string; watchers: WatcherInfo[] }

export type WatcherDisplayEntry = {
  watcher: WatcherInfo
  groupKey: string
  groupLabel: string
}

/** How a File watchers list is ordered below its pinned and active rows. */
export type WatcherOrder = 'name' | 'name-desc' | 'recent' | 'linked'

export const WATCHER_ORDERS: { value: WatcherOrder; label: string }[] = [
  { value: 'name', label: 'Name A–Z' },
  { value: 'name-desc', label: 'Name Z–A' },
  { value: 'recent', label: 'Last activity' },
  { value: 'linked', label: 'Most linked' },
]

export const isWatcherOrder = (v: unknown): v is WatcherOrder => WATCHER_ORDERS.some((o) => o.value === v)

const labelOf = (w: WatcherInfo) => (w.Label || w.Name || '').toLowerCase()
const activityOf = (w: WatcherInfo) => (w.LastActivity ? Date.parse(w.LastActivity) || 0 : 0)

const byName = (a: WatcherInfo, b: WatcherInfo) => {
  const la = labelOf(a)
  const lb = labelOf(b)
  if (la !== lb) return la < lb ? -1 : 1
  return a.ProjectPath < b.ProjectPath ? -1 : a.ProjectPath > b.ProjectPath ? 1 : 0
}

const byOrder = (order: WatcherOrder) => (a: WatcherInfo, b: WatcherInfo) => {
  if (order === 'name-desc') return byName(b, a)
  if (order === 'recent') return activityOf(b) - activityOf(a) || byName(a, b)
  if (order === 'linked') return (b.LinkedCount ?? 0) - (a.LinkedCount ?? 0) || byName(a, b)
  return byName(a, b)
}

/** 0 = pinned and active, 1 = pinned, 2 = active, 3 = the rest. */
const rank = (w: WatcherInfo) => (w.Pinned ? 0 : 2) + (w.Active ? 0 : 1)

/** Pinned rows first, then active ones, each band in the chosen order. */
export function sortWatchers(ws: WatcherInfo[], order: WatcherOrder = 'name'): WatcherInfo[] {
  const cmp = byOrder(order)
  return [...ws].sort((a, b) => rank(a) - rank(b) || cmp(a, b))
}

const groupRank = (g: WatcherSpaceGroup) => Math.min(...g.watchers.map(rank))

/** Spaces holding a pinned or active checkout first, then spaces in the chosen order. */
function sortSpaces(spaces: WatcherSpaceGroup[], order: WatcherOrder): WatcherSpaceGroup[] {
  const name = (a: WatcherSpaceGroup, b: WatcherSpaceGroup) => a.space.localeCompare(b.space)
  const newest = (g: WatcherSpaceGroup) => Math.max(0, ...g.watchers.map(activityOf))
  const linked = (g: WatcherSpaceGroup) => g.watchers.reduce((n, w) => n + (w.LinkedCount ?? 0), 0)
  const cmp = (a: WatcherSpaceGroup, b: WatcherSpaceGroup) => {
    if (order === 'name-desc') return name(b, a)
    if (order === 'recent') return newest(b) - newest(a) || name(a, b)
    if (order === 'linked') return linked(b) - linked(a) || name(a, b)
    return name(a, b)
  }
  return [...spaces].sort((a, b) => groupRank(a) - groupRank(b) || cmp(a, b))
}

export function groupWatchers(
  watchers: WatcherInfo[],
  order: { local?: WatcherOrder; spaces?: WatcherOrder } = {},
): { local: WatcherInfo[]; spaces: WatcherSpaceGroup[] } {
  const local: WatcherInfo[] = []
  const bySpace = new Map<string, WatcherInfo[]>()
  for (const w of watchers) {
    const space = (w.Workspace || '').trim()
    if (!space) {
      local.push(w)
      continue
    }
    const list = bySpace.get(space) || []
    list.push(w)
    bySpace.set(space, list)
  }
  const spaceOrder = order.spaces ?? 'name'
  const spaces = sortSpaces(
    [...bySpace.entries()].map(([space, items]) => ({ space, watchers: sortWatchers(items, spaceOrder) })),
    spaceOrder,
  )
  return { local: sortWatchers(local, order.local ?? 'name'), spaces }
}

/** Flat space watchers with per-workspace group labels for paginated Spaces column. */
export function flattenSpaceWatchers(spaces: WatcherSpaceGroup[]): WatcherDisplayEntry[] {
  const out: WatcherDisplayEntry[] = []
  for (const g of spaces) {
    for (const w of g.watchers) {
      out.push({ watcher: w, groupKey: `space:${g.space}`, groupLabel: g.space })
    }
  }
  return out
}
