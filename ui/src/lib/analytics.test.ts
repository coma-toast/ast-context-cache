import { describe, expect, it } from 'vitest'

import { bucketLabel, bucketTitle, describeChange, formatDuration, formatDurationTick, histogramLabels, logAxis, parseAnalyticsRange, pickTicks, projectName } from './analytics'

describe('formatDuration', () => {
  it.each<[number | null, string]>([
    [null, '–'],
    [0, '0 ms'],
    [0.4, '0.4 ms'],
    [12.4, '12 ms'],
    [999, '999 ms'],
    [1_200, '1.2 s'],
    [238_902, '4.0 min'],
    [4_700_000, '1.3 h'],
  ])('%s -> %s', (ms, want) => {
    expect(formatDuration(ms)).toBe(want)
  })
})

describe('formatDurationTick', () => {
  it.each<[number, string]>([
    [10, '10 ms'],
    [1_000, '1 s'],
    [100_000, '100 s'],
    [1_000_000, '17 min'],
    [10_000_000, '3 h'],
  ])('%s -> %s', (ms, want) => {
    expect(formatDurationTick(ms)).toBe(want)
  })
})

describe('describeChange', () => {
  it.each<[number | null, number | null, string, string]>([
    [0, 0, '', 'none'],
    [null, null, '', 'none'],
    [5, 0, 'new', 'new'],
    [112, 100, '▲ 12%', 'up'],
    [92, 100, '▼ 8%', 'down'],
    [1002, 1000, 'no change', 'flat'],
    [0, 40, '▼ 100%', 'down'],
    [5000, 100, '▲ 49×', 'up'],
  ])('%s vs %s -> %s', (cur, prev, text, direction) => {
    expect(describeChange(cur, prev)).toEqual({ text, direction })
  })
})

describe('pickTicks', () => {
  it('keeps every bucket when there are few', () => {
    expect(pickTicks(7)).toEqual([0, 1, 2, 3, 4, 5, 6])
  })
  it('spaces ticks evenly and always ends on the newest bucket', () => {
    expect(pickTicks(30)).toEqual([4, 9, 14, 19, 24, 29])
    expect(pickTicks(24)).toEqual([3, 7, 11, 15, 19, 23])
  })
  it('handles an empty series', () => {
    expect(pickTicks(0)).toEqual([])
  })
})

describe('bucket labels', () => {
  const noon = new Date(2026, 10, 4, 14, 5).toISOString()
  it('labels days by date and shorter buckets by time', () => {
    expect(bucketLabel(noon, 'day')).toBe('Nov 4')
    expect(bucketLabel(noon, 'hour')).toBe('14:05')
    expect(bucketTitle(noon, 'day')).toBe('Wed, Nov 4')
    expect(bucketTitle(noon, '5min')).toBe('Nov 4, 14:05')
  })
  it('passes through text that is not a date', () => {
    expect(bucketLabel('not a date', 'day')).toBe('not a date')
  })
})

describe('histogramLabels', () => {
  it('names every bin including the open-ended last one', () => {
    expect(histogramLabels([10, 100, 1_000, 10_000, 60_000])).toEqual(['under 10 ms', '10 ms to 100 ms', '100 ms to 1 s', '1 s to 10 s', '10 s to 1 min', '1 min or more'])
  })
})

describe('logAxis', () => {
  it('spans the data in powers of ten', () => {
    expect(logAxis([12, 240_000])).toEqual({ domain: [10, 1_000_000], ticks: [10, 100, 1_000, 10_000, 100_000, 1_000_000] })
  })
  it('never collapses to a single value, and survives no data or sub-millisecond values', () => {
    expect(logAxis([100]).domain).toEqual([100, 1_000])
    expect(logAxis([]).domain).toEqual([1, 10])
    expect(logAxis([0.2, 0.4]).domain).toEqual([1, 10])
  })
})

describe('parseAnalyticsRange', () => {
  it('falls back to 30 days for anything unknown', () => {
    expect(parseAnalyticsRange('7d')).toBe('7d')
    expect(parseAnalyticsRange('daily')).toBe('30d')
    expect(parseAnalyticsRange(null)).toBe('30d')
  })
})

describe('projectName', () => {
  it('is the last path segment', () => {
    expect(projectName('/Users/x/spaces/alpha/slapi')).toBe('slapi')
    expect(projectName('')).toBe('')
  })
})
