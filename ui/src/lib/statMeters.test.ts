import { describe, expect, it } from 'vitest'

import { fmtDailyAvg, meterBar, meterComparison, meterFillSegments } from './statMeters'

describe('fmtDailyAvg', () => {
  it.each([
    [0, '0'],
    [45, '1.5'],
    [300, '10'],
    [3_000, '100'],
    [1_820_000, '60.7k'],
    [360_000, '12k'],
    [45_000_000, '1.5M'],
  ])('averages %d over 30 days as %s', (total, want) => {
    expect(fmtDailyAvg(total)).toBe(want)
  })
})

describe('meterBar', () => {
  it('fills from the left against a full-width reference when under it', () => {
    const bar = meterBar(meterFillSegments(40, 100))
    expect(bar.fillPct).toBe(40)
    expect(bar.markerPct).toBeNull()
    expect(meterComparison(bar, '30-day daily average')).toBe('40% of the 30-day daily average')
  })

  it('fills the whole track and marks the reference when over it', () => {
    const bar = meterBar(meterFillSegments(1000, 100))
    expect(bar.fillPct).toBe(100)
    expect(bar.markerPct).toBe(10)
    expect(meterComparison(bar, '30-day daily average')).toBe('10× the 30-day daily average')
  })

  it('is empty with no reference', () => {
    const bar = meterBar(meterFillSegments(5, 0))
    expect(bar).toEqual({ fillPct: 0, markerPct: null, ratioPct: 0 })
    expect(meterComparison(bar, 'average')).toBe('')
  })
})
