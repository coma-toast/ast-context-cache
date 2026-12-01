import { describe, expect, it } from 'vitest'

import { isLegacyTab, resolveLegacyTab } from './legacyTabs'

describe('legacy tabs', () => {
  it.each<[string | null, string | null, boolean]>([
    ['activity', 'analytics', true],
    ['analytics', 'analytics', false],
    ['memory', 'memory', false],
    ['toString', 'toString', false],
    [null, null, false],
  ])('%s -> %s', (raw, want, legacy) => {
    expect(resolveLegacyTab(raw)).toBe(want)
    expect(isLegacyTab(raw)).toBe(legacy)
  })
})
