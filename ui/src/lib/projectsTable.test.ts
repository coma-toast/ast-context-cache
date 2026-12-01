import { describe, expect, it } from 'vitest'

import type { Project, RetentionStatus } from '../api/types'
import { buildProjectRows, filterProjectRows, formatLastActive, formatRetention, sortProjectRows } from './projectsTable'

const project = (Path: string, extra: Partial<Project> = {}): Project => ({
  Path,
  Name: Path.split('/').pop() || Path,
  Label: Path.split('/').pop() || Path,
  QueryCount: 1,
  SymbolCount: 1,
  FileCount: 1,
  Pinned: false,
  LinkedChildren: [],
  LinkedParent: '',
  ...extra,
})

const status = (project_path: string, retention: string, last_activity?: string, extra: Partial<RetentionStatus> = {}): RetentionStatus => ({
  project_path,
  retention,
  source: 'default',
  dormant: false,
  last_activity,
  ...extra,
})

const projects = [
  project('/', { Name: '', Label: '/', QueryCount: 0, SymbolCount: 0, FileCount: 0 }),
  project('/w/zeta', { SymbolCount: 50, QueryCount: 9 }),
  project('/w/alpha', { SymbolCount: 900, PinnedNote: 'read me' }),
  project('/w/Beta', { SymbolCount: 10, Pinned: true }),
]
const retention = [status('/w/zeta', '14', '2026-11-30T10:00:00Z'), status('/w/alpha', 'never', '2026-11-01T10:00:00Z'), status('/w/Beta', '90')]
const rows = buildProjectRows(projects, { '/w/zeta': ['dist/'] }, retention)
const paths = (key: Parameters<typeof sortProjectRows>[1], dir: Parameters<typeof sortProjectRows>[2]) => sortProjectRows(rows, key, dir).map((r) => r.project.Path)

describe('projects table', () => {
  it('builds rows with the note, excludes, retention and empty markers', () => {
    const byPath = Object.fromEntries(rows.map((r) => [r.project.Path, r]))
    expect(byPath['/'].empty).toBe(true)
    expect(byPath['/w/alpha'].hasNote).toBe(true)
    expect(byPath['/w/zeta'].excludes).toEqual(['dist/'])
    expect(byPath['/w/zeta'].retention?.retention).toBe('14')
    expect(byPath['/'].retention).toBeUndefined()
  })

  it('keeps pinned first and empty last whatever the sort', () => {
    expect(paths('name', 'asc')).toEqual(['/w/Beta', '/w/alpha', '/w/zeta', '/'])
    expect(paths('name', 'desc')).toEqual(['/w/Beta', '/w/zeta', '/w/alpha', '/'])
    expect(paths('symbols', 'desc')).toEqual(['/w/Beta', '/w/alpha', '/w/zeta', '/'])
    expect(paths('queries', 'desc')).toEqual(['/w/Beta', '/w/zeta', '/w/alpha', '/'])
    expect(paths('last', 'desc')).toEqual(['/w/Beta', '/w/zeta', '/w/alpha', '/'])
    expect(paths('retention', 'asc')).toEqual(['/w/Beta', '/w/zeta', '/w/alpha', '/'])
    expect(paths('retention', 'desc')).toEqual(['/w/Beta', '/w/alpha', '/w/zeta', '/'])
  })

  it('filters by name or path, ignoring case', () => {
    expect(filterProjectRows(rows, ' BETA ').map((r) => r.project.Path)).toEqual(['/w/Beta'])
    expect(filterProjectRows(rows, '/w/').length).toBe(3)
    expect(filterProjectRows(rows, '').length).toBe(4)
  })

  it('formats retention and last activity', () => {
    const now = Date.parse('2026-12-01T12:00:00Z')
    expect(formatRetention(undefined)).toBe('—')
    expect(formatRetention(status('/a', 'never'))).toBe('never')
    expect(formatRetention(status('/a', '1'))).toBe('1 day')
    expect(formatRetention(status('/a', '14'))).toBe('14 days')
    expect(formatLastActive(undefined, now)).toBe('—')
    expect(formatLastActive(status('/a', '14', '2026-12-01T09:00:00Z'), now)).toBe('today')
    expect(formatLastActive(status('/a', '14', '2026-11-30T09:00:00Z'), now)).toBe('yesterday')
    expect(formatLastActive(status('/a', '14', '2026-11-20T12:00:00Z'), now)).toBe('11 days ago')
    expect(formatLastActive(status('/a', '14', '2026-11-20T12:00:00Z', { last_activity_estimated: true }), now)).toBe('~11 days ago')
  })
})
