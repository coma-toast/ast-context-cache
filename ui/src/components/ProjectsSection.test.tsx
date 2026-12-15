import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Project, SettingsData } from '../api/types'
import { buttonByText, clickAndSettle, typeInto } from '../test/settingsHarness'

const calls = vi.hoisted(() => ({
  retention: vi.fn(async () => ({
    projects: [
      { project_path: '/w/alpha', retention: '14', source: 'default', dormant: false, last_activity: new Date().toISOString(), files: 1, symbols: 1 },
      { project_path: '/w/beta', retention: 'never', source: 'pinned', dormant: false, files: 1, symbols: 1 },
    ],
  })),
  pinProject: vi.fn(async () => ({})),
  resetProject: vi.fn(async () => ({})),
  deleteWatcher: vi.fn(async () => ({})),
  removals: vi.fn(async (): Promise<unknown> => ({ active: [], recent: [] })),
  setProjectLabel: vi.fn(async () => ({})),
  setProjectExcludes: vi.fn(async () => ({})),
  savePinnedNote: vi.fn(async () => ({})),
  linkProject: vi.fn(async () => ({})),
  unlinkProject: vi.fn(async () => ({})),
}))

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return { ...actual, api: calls }
})

const { ProjectsSection, PROJECTS_PAGE_SIZE } = await import('./ProjectsSection')

const project = (Path: string, extra: Partial<Project> = {}): Project => ({
  Path,
  Name: Path.split('/').pop() || Path,
  Label: Path.split('/').pop() || Path,
  QueryCount: 5,
  SymbolCount: 100,
  FileCount: 10,
  Pinned: false,
  LinkedChildren: [],
  LinkedParent: '',
  ...extra,
})

const data = (projects: Project[], excludes: Record<string, string[]> = {}) =>
  ({ Projects: projects, ProjectsLoading: false, ProjectIndexExcludes: excludes }) as unknown as SettingsData

const base = [
  project('/', { Name: '', Label: '/', QueryCount: 0, SymbolCount: 0, FileCount: 0 }),
  project('/w/alpha', { SymbolCount: 900, PinnedNote: 'read me' }),
  project('/w/beta', { Pinned: true, SymbolCount: 20 }),
  project('/w/gamma', { SymbolCount: 5000 }),
]

let container: HTMLDivElement
let root: Root
const onRefresh = vi.fn()

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  for (const fn of Object.values(calls)) fn.mockClear()
  onRefresh.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.restoreAllMocks()
})

const render = async (d: SettingsData) => {
  await act(async () => root.render(<ProjectsSection data={d} onRefresh={onRefresh} />))
}
const rowNames = () => [...container.querySelectorAll('[data-testid="project-row"]')].map((r) => r.querySelector('p')!.textContent)
const row = (name: string) => [...container.querySelectorAll<HTMLElement>('[data-testid="project-row"]')].find((r) => r.querySelector('p')!.textContent === name)!
const byLabel = (label: string) => document.querySelector<HTMLElement>(`[aria-label="${label}"]`)!
const menuItem = (text: string) => [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((m) => m.textContent === text)!
const detail = () => container.querySelector<HTMLElement>('[data-testid="project-detail"]')
const field = (label: string) =>
  [...container.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input, textarea')].find((el) => el.closest('.MuiFormControl-root')?.querySelector('label')?.textContent?.startsWith(label))!

describe('ProjectsSection', () => {
  it('lists pinned first and empty last, with retention and last activity', async () => {
    await render(data(base))
    expect(rowNames()).toEqual(['beta', 'alpha', 'gamma', '/'])
    expect(row('alpha').textContent).toContain('14 days')
    expect(row('alpha').textContent).toContain('today')
    expect(row('beta').textContent).toContain('never')
    expect(row('/').textContent).toContain('empty')
    expect(row('alpha').querySelector('[aria-label="Has a pinned note"]')).not.toBeNull()
    expect(container.querySelector('textarea')).toBeNull()
  })

  it('sorts by a column and filters by name', async () => {
    await render(data(base))
    act(() => [...container.querySelectorAll<HTMLElement>('th [role="button"], th .MuiTableSortLabel-root')].find((b) => b.textContent === 'Symbols')!.click())
    expect(rowNames()).toEqual(['beta', 'gamma', 'alpha', '/'])
    typeInto(byLabel('Filter projects') as HTMLInputElement, 'gam')
    expect(rowNames()).toEqual(['gamma'])
  })

  it('pages a long list', async () => {
    await render(data(Array.from({ length: PROJECTS_PAGE_SIZE + 3 }, (_v, i) => project(`/w/p${String(i).padStart(2, '0')}`))))
    expect(rowNames().length).toBe(PROJECTS_PAGE_SIZE)
  })

  it('opens the detail panel from a row and saves the pinned note', async () => {
    await render(data(base))
    act(() => row('alpha').click())
    expect(field('Pinned note').value).toBe('read me')
    expect(buttonByText(detail()!, 'Save note').disabled).toBe(true)
    typeInto(field('Pinned note'), 'new note')
    await clickAndSettle(buttonByText(detail()!, 'Save note'))
    expect(calls.savePinnedNote).toHaveBeenCalledWith('/w/alpha', 'new note', 'user')
    expect(onRefresh).toHaveBeenCalled()
  })

  it('renames and edits excludes from the row menu', async () => {
    await render(data(base, { '/w/gamma': ['dist/'] }))
    act(() => byLabel('Actions for gamma').click())
    act(() => menuItem('Rename').click())
    typeInto(field('Display name'), 'Gamma!')
    await clickAndSettle(buttonByText(detail()!, 'Save name'))
    expect(calls.setProjectLabel).toHaveBeenCalledWith('/w/gamma', 'Gamma!')
    act(() => buttonByText(detail()!, 'Edit excludes').click())
    typeInto(field('Exclude patterns'), 'dist/\n\n build/ ')
    await clickAndSettle(buttonByText(detail()!, 'Save excludes'))
    expect(calls.setProjectExcludes).toHaveBeenCalledWith('/w/gamma', ['dist/', 'build/'])
  })

  it('pins from the row and from the menu', async () => {
    await render(data(base))
    await clickAndSettle(byLabel('Pin alpha') as HTMLButtonElement)
    expect(calls.pinProject).toHaveBeenCalledWith('/w/alpha', true)
    act(() => byLabel('Actions for beta').click())
    await act(async () => menuItem('Unpin').click())
    expect(calls.pinProject).toHaveBeenCalledWith('/w/beta', false)
    expect(detail()).toBeNull()
  })

  it('resets only after the confirm dialog, with the same warning as before', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    await render(data(base))
    act(() => byLabel('Actions for gamma').click())
    await act(async () => menuItem('Reset index').click())
    expect(confirm).toHaveBeenCalledWith('Reset gamma? This drops its index so it is rebuilt from disk. Its notes, memory and handoffs are kept.')
    expect(calls.resetProject).not.toHaveBeenCalled()
    confirm.mockReturnValue(true)
    act(() => byLabel('Actions for gamma').click())
    await act(async () => menuItem('Reset index').click())
    expect(calls.resetProject).toHaveBeenCalledWith('/w/gamma')
  })

  it('never deletes from the menu: Delete opens the panel and needs a second, confirming click', async () => {
    await render(data(base))
    act(() => byLabel('Actions for gamma').click())
    await act(async () => menuItem('Delete…').click())
    expect(calls.deleteWatcher).not.toHaveBeenCalled()
    act(() => byLabel('Delete gamma').click())
    expect(calls.deleteWatcher).not.toHaveBeenCalled()
    await clickAndSettle(byLabel('Confirm delete gamma') as HTMLButtonElement)
    expect(calls.deleteWatcher).toHaveBeenCalledTimes(1)
    expect(calls.deleteWatcher).toHaveBeenCalledWith('/w/gamma')
  })

  it('shows a delete that is still running and holds Reset and Delete until it ends', async () => {
    const removal = { id: 'rm_1', project_path: '/w/gamma', reason: 'deleted', scope: 'everything', state: 'running', phase: 'removing_vectors', rows_total: 100, rows_removed: 40, queued_at: '2026-12-01T03:00:00Z', started_at: '2026-12-01T03:00:01Z', elapsed_ms: 2000 }
    calls.removals.mockResolvedValue({ active: [removal], recent: [] })
    await render(data(base))
    expect(row('gamma').textContent).toContain('Deleting')
    await act(async () => row('gamma').click())
    expect(detail()!.querySelector('[role="status"]')!.textContent).toContain('Deleting')
    expect((buttonByText(detail()!, 'Reset index') as HTMLButtonElement).disabled).toBe(true)
    expect((byLabel('Delete gamma') as HTMLButtonElement).disabled).toBe(true)
    await act(async () => row('alpha').click())
    expect((buttonByText(detail()!, 'Reset index') as HTMLButtonElement).disabled).toBe(false)
    calls.removals.mockResolvedValue({ active: [], recent: [] })
  })

  it('still lists projects when retention cannot be loaded', async () => {
    calls.retention.mockRejectedValueOnce(new Error('offline'))
    await render(data(base))
    expect(rowNames()).toEqual(['beta', 'alpha', 'gamma', '/'])
    expect(row('alpha').textContent).toContain('—')
  })
})
