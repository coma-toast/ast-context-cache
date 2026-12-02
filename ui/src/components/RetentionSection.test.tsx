import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RetentionOverview, RetentionProject } from '../api/types'
import { buttonByText, clickAndSettle, mountHarness, typeInto, type Harness } from '../test/settingsHarness'

const retention = vi.fn()
const setRetention = vi.fn()
const saveRetentionSettings = vi.fn()

vi.mock('../api/client', () => ({
  api: {
    retention: () => retention(),
    setRetention: (path: string, value: string) => setRetention(path, value),
    saveRetentionSettings: (update: unknown) => saveRetentionSettings(update),
  },
}))

const { DormantProjectsSection, MAX_VISIBLE_PROJECTS } = await import('./RetentionSection')

const project = (path: string, extra: Partial<RetentionProject> = {}): RetentionProject => ({
  project_path: path,
  retention: '30',
  source: 'default',
  dormant: false,
  last_activity: '2026-11-01T12:00:00Z',
  days_until_dormant: 12,
  files: 10,
  symbols: 100,
  ...extra,
})

const overview = (extra: Partial<RetentionOverview> = {}): RetentionOverview => ({
  settings: { enabled: false, retention_default: '30', retention_pinned: '90', retention_base_clone: 'never', base_clone_roots: [] },
  env_locked: [],
  projects: [project('/spaces/ai-task/api')],
  dormant: [],
  events: [],
  ...extra,
})

let h: Harness

beforeEach(() => {
  h = mountHarness()
  for (const fn of [retention, setRetention, saveRetentionSettings]) fn.mockReset()
})

afterEach(() => h.unmount())

/** Renders the section and lets the initial GET settle. */
const render = async (data: RetentionOverview) => {
  retention.mockResolvedValue(data)
  await act(async () => h.render(<DormantProjectsSection />))
}

const input = (label: string) => h.container.querySelector<HTMLInputElement | HTMLTextAreaElement>(`[aria-label="${label}"]`)!
const text = () => h.container.textContent ?? ''

describe('DormantProjectsSection', () => {
  it('says it only reports while the switch is off', async () => {
    await render(overview())
    expect(text()).toContain('Report only: the daily sweep lists what would go dormant and drops nothing.')
    expect((input('enabled') as HTMLInputElement).checked).toBe(false)
  })

  it('hides the report-only text when dormancy is on', async () => {
    await render(overview({ settings: { ...overview().settings, enabled: true } }))
    expect(text()).not.toContain('Report only: the daily sweep')
  })

  it('disables a setting an environment variable sets', async () => {
    await render(overview({ env_locked: ['retention_pinned'] }))
    expect(input('retention_pinned').disabled).toBe(true)
    expect(input('retention_pinned never').disabled).toBe(true)
    expect(input('retention_default').disabled).toBe(false)
    expect(text()).toContain('set by environment variable')
  })

  it('saves only the changed settings and shows the server error', async () => {
    saveRetentionSettings.mockRejectedValueOnce(new Error('base_clone_roots: not an absolute path: clones'))
    await render(overview())
    expect(buttonByText(h.container, 'Save').disabled).toBe(true)
    typeInto(input('retention_default'), '14')
    typeInto(input('base_clone_roots'), 'clones')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(saveRetentionSettings).toHaveBeenCalledWith({ retention_default: '14', base_clone_roots: ['clones'] })
    expect(text()).toContain('base_clone_roots: not an absolute path: clones')
    expect(input('retention_default').value).toBe('14')
  })

  it("posts a project's new retention and its return to the default", async () => {
    const path = '/spaces/ai-task/api'
    const updated = project(path, { retention: '7', source: 'explicit', set_by: 'dashboard', set_via: 'dashboard', set_at: '2026-11-30T10:00:00Z' })
    setRetention.mockResolvedValue({ status: 'ok', project: updated })
    await render(overview())
    retention.mockResolvedValue(overview({ projects: [updated] }))
    expect(h.container.querySelector<HTMLButtonElement>(`button[aria-label="Use default retention for ${path}"]`)!.disabled).toBe(true)
    typeInto(input(`Retention for ${path}`), '7')
    await clickAndSettle(h.container.querySelector<HTMLButtonElement>(`button[aria-label="Set retention for ${path}"]`)!)
    expect(setRetention).toHaveBeenCalledWith(path, '7')
    expect(text()).toContain('set by dashboard via dashboard on')
    await clickAndSettle(h.container.querySelector<HTMLButtonElement>(`button[aria-label="Use default retention for ${path}"]`)!)
    expect(setRetention).toHaveBeenLastCalledWith(path, 'default')
  })

  it('caps the rendered rows and filters by path', async () => {
    const many = Array.from({ length: 400 }, (_, i) => project(`/spaces/ai-${i}/repo`))
    await render(overview({ projects: many }))
    const rows = () => h.container.querySelectorAll('table[aria-label="Indexed projects"] tbody tr').length
    expect(rows()).toBe(MAX_VISIBLE_PROJECTS)
    expect(text()).toContain(`Showing ${MAX_VISIBLE_PROJECTS} of 400`)
    typeInto(input('Filter projects'), 'ai-399/')
    expect(rows()).toBe(1)
    expect(text()).toContain('Showing 1 of 1 (400 indexed)')
  })

  it('lists dormant projects with the wake note and marks estimated activity', async () => {
    await render(
      overview({
        projects: [project('/spaces/ai-task/api', { last_activity_estimated: true })],
        dormant: [{ project_path: '/spaces/ai-gone/api', retention: '14', source: 'space', source_path: '/spaces/ai-gone', dormant: true, dormant_since: '2026-11-20T03:00:00Z' }],
      }),
    )
    expect(text()).toContain('(estimated)')
    expect(text()).toContain('Wakes on its next tool call.')
    expect(text()).toContain('/spaces/ai-gone/api')
    expect(text()).toContain('from space /spaces/ai-gone')
  })
})
