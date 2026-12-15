import { describe, expect, it } from 'vitest'

import { DORMANT_SECTION_ID } from '../components/RetentionSection'
import { groupDirty, groupForSection, SETTINGS_GROUPS, settingsTargetFromUrl, settingsUrlForGroup } from './settingsTabs'

describe('settings tabs', () => {
  it('puts every card on exactly one tab', () => {
    const ids = SETTINGS_GROUPS.flatMap((g) => g.sections.map((s) => s.id))
    expect(new Set(ids).size).toBe(ids.length)
    expect(ids).toContain(DORMANT_SECTION_ID)
    for (const id of ['general', 'updates', 'storage', 'host-disks', 'features', 'engine', 'performance', 'embed-queue', 'virtual', 'handoff', 'embedding', 'embedder-2', 'watcher', 'retention', 'projects', 'agents', 'network', 'mcp'])
      expect(groupForSection(id), id).toBeTruthy()
  })

  it('reads the tab from the URL and falls back to the first tab', () => {
    expect(settingsTargetFromUrl('?tab=settings&group=embedding', '')).toEqual({ group: 'embedding' })
    expect(settingsTargetFromUrl('?tab=settings', '')).toEqual({ group: 'general' })
    expect(settingsTargetFromUrl('?tab=settings&group=nope', '')).toEqual({ group: 'general' })
  })

  it('opens the tab of an old #settings-<card> link, over the tab parameter', () => {
    expect(settingsTargetFromUrl('?tab=settings', '#settings-embed-queue')).toEqual({ group: 'embedding', section: 'embed-queue' })
    expect(settingsTargetFromUrl('?tab=settings&group=general', '#settings-dormant')).toEqual({ group: 'projects', section: 'dormant' })
    expect(settingsTargetFromUrl('?tab=settings&group=access', '#settings-unknown')).toEqual({ group: 'access' })
  })

  it('builds the tab URL, keeping other parameters and leaving the default tab bare', () => {
    const loc = { pathname: '/dashboard/', search: '?tab=settings&group=storage', hash: '#settings-storage' }
    expect(settingsUrlForGroup('embedding', loc, false)).toBe('/dashboard/?tab=settings&group=embedding')
    expect(settingsUrlForGroup('storage', loc, true)).toBe('/dashboard/?tab=settings&group=storage#settings-storage')
    expect(settingsUrlForGroup('general', loc, false)).toBe('/dashboard/?tab=settings')
  })

  it('marks a tab unsaved when any of its cards is', () => {
    const embedding = SETTINGS_GROUPS.find((g) => g.id === 'embedding')!
    expect(groupDirty(embedding, { performance: true })).toBe(true)
    expect(groupDirty(embedding, { storage: true, performance: false })).toBe(false)
  })
})
