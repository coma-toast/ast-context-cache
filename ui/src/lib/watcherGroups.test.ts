import { describe, expect, it } from 'vitest'

import type { WatcherInfo } from '../api/types'
import { flattenSpaceWatchers, groupWatchers, sortWatchers } from './watcherGroups'

const w = (name: string, extra: Partial<WatcherInfo> = {}): WatcherInfo => ({
  ProjectPath: `/p/${extra.Workspace ? `${extra.Workspace}/` : ''}${name}`,
  Name: name,
  Label: name,
  Workspace: '',
  Active: false,
  LinkedCount: 0,
  ...extra,
})

const names = (ws: WatcherInfo[]) => ws.map((x) => x.Name)

describe('sortWatchers', () => {
  const list = [
    w('zeta', { Active: true }),
    w('alpha'),
    w('mid', { Pinned: true }),
    w('beta', { Active: true, Pinned: true }),
    w('gamma', { Active: true }),
  ]

  it('puts pinned first, then active, then the rest, by name', () => {
    expect(names(sortWatchers(list))).toEqual(['beta', 'mid', 'gamma', 'zeta', 'alpha'])
  })

  it('keeps pinned and active on top under every order', () => {
    expect(names(sortWatchers(list, 'name-desc'))).toEqual(['beta', 'mid', 'zeta', 'gamma', 'alpha'])
  })

  it('orders by last activity, newest first, within each band', () => {
    const recent = [
      w('old', { Active: true, LastActivity: '2026-11-01T00:00:00Z' }),
      w('new', { Active: true, LastActivity: '2026-12-01T00:00:00Z' }),
      w('never', { Active: true }),
      w('idle-new', { LastActivity: '2026-12-01T10:00:00Z' }),
    ]
    expect(names(sortWatchers(recent, 'recent'))).toEqual(['new', 'old', 'never', 'idle-new'])
  })

  it('orders by linked count', () => {
    expect(names(sortWatchers([w('a', { LinkedCount: 1 }), w('b', { LinkedCount: 4 }), w('c')], 'linked'))).toEqual(['b', 'a', 'c'])
  })

  it('does not change the list it was given', () => {
    const before = names(list)
    sortWatchers(list, 'name-desc')
    expect(names(list)).toEqual(before)
  })
})

describe('groupWatchers', () => {
  const all = [
    w('local-b'),
    w('local-a', { Active: true }),
    w('repo', { Workspace: 'aaa-idle' }),
    w('repo', { Workspace: 'mmm-active', Active: true }),
    w('repo', { Workspace: 'zzz-pinned', Pinned: true }),
    w('other', { Workspace: 'zzz-pinned', Active: true }),
  ]

  it('splits projects from space checkouts', () => {
    const { local, spaces } = groupWatchers(all)
    expect(names(local)).toEqual(['local-a', 'local-b'])
    expect(spaces).toHaveLength(3)
  })

  it('lists spaces with a pinned checkout first, then active ones, then the rest', () => {
    expect(groupWatchers(all).spaces.map((s) => s.space)).toEqual(['zzz-pinned', 'mmm-active', 'aaa-idle'])
  })

  it('orders the two lists independently', () => {
    const more = [...all, w('repo', { Workspace: 'bbb-idle' }), w('local-c')]
    const { local, spaces } = groupWatchers(more, { local: 'name-desc', spaces: 'name-desc' })
    expect(names(local)).toEqual(['local-a', 'local-c', 'local-b'])
    expect(spaces.map((s) => s.space)).toEqual(['zzz-pinned', 'mmm-active', 'bbb-idle', 'aaa-idle'])
  })

  it('flattens spaces in order with their group labels', () => {
    const flat = flattenSpaceWatchers(groupWatchers(all).spaces)
    expect(flat.map((e) => `${e.groupLabel}/${e.watcher.Name}`)).toEqual(['zzz-pinned/repo', 'zzz-pinned/other', 'mmm-active/repo', 'aaa-idle/repo'])
  })
})
