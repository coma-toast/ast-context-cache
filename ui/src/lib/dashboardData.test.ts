import { describe, expect, it } from 'vitest'

import { ALL_DATA_KEYS, keysForTab, minRefreshMs, SHELL_KEYS, TAB_KEYS } from './dashboardData'

describe('keysForTab', () => {
  it('gives the memory tab only its own data plus the shell', () => {
    expect(keysForTab('memory').sort()).toEqual(['health', 'memory', 'projects', 'settings'])
  })

  it('never includes another tab\'s charts on the memory tab', () => {
    for (const key of ['symbolKinds', 'languageStats', 'topImports', 'tools', 'timeseries', 'indexHealth', 'contextSessions']) {
      expect(keysForTab('memory')).not.toContain(key)
    }
  })

  it('falls back to the shell for an unknown tab', () => {
    expect(keysForTab('nope')).toEqual([...SHELL_KEYS])
  })

  it('covers every key in some tab or the shell', () => {
    const used = new Set([...SHELL_KEYS, ...Object.values(TAB_KEYS).flat()])
    expect([...used].sort()).toEqual([...ALL_DATA_KEYS].sort())
  })
})

describe('minRefreshMs', () => {
  it('never refreshes faster than every 5 seconds', () => {
    for (const key of ALL_DATA_KEYS) expect(minRefreshMs(key)).toBeGreaterThanOrEqual(5000)
  })
})
