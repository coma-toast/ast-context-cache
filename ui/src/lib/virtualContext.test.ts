import { describe, expect, it } from 'vitest'

import { cleanupQuery, fetchFunnel, noteAge, parseNoteTime } from './virtualContext'

describe('fetchFunnel', () => {
  it('splits stored notes into fetched and never fetched', () => {
    expect(fetchFunnel({ VirtualNotesCount: 123, VirtualOrphanCount: 107 })).toEqual({ stored: 123, fetched: 16, neverFetched: 107, fetchedPct: 13, neverFetchedPct: 87 })
  })

  it('is all zeroes with nothing stored', () => {
    expect(fetchFunnel({ VirtualNotesCount: 0, VirtualOrphanCount: 0 })).toEqual({ stored: 0, fetched: 0, neverFetched: 0, fetchedPct: 0, neverFetchedPct: 0 })
  })

  it('never reports more unfetched notes than are stored', () => {
    expect(fetchFunnel({ VirtualNotesCount: 5, VirtualOrphanCount: 9 }).neverFetched).toBe(5)
  })
})

describe('cleanupQuery', () => {
  it('maps each view to its list query', () => {
    expect(cleanupQuery('orphans')).toEqual({ filter: 'orphans', sort: 'oldest' })
    expect(cleanupQuery('stale')).toEqual({ filter: 'stale', sort: 'oldest' })
    expect(cleanupQuery('largest')).toEqual({ sort: 'largest' })
  })
})

describe('noteAge', () => {
  const now = Date.parse('2026-12-01T12:00:00Z')

  it('reads SQLite UTC times and ISO times', () => {
    expect(parseNoteTime('2026-12-01 11:00:00')).toBe(Date.parse('2026-12-01T11:00:00Z'))
    expect(noteAge('2026-12-01 11:00:00', now)).toBe('1h')
    expect(noteAge('2026-11-19T12:00:00Z', now)).toBe('12d')
    expect(noteAge('2026-12-01 11:59:30', now)).toBe('30s')
  })

  it('is empty for a missing or malformed time', () => {
    expect(noteAge(undefined, now)).toBe('')
    expect(noteAge('not a time', now)).toBe('')
  })
})
