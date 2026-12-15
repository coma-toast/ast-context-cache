import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RetentionCandidate, RetentionReport, RetentionSweepStatus } from '../api/types'
import { groupCandidates, RETENTION_CHANGED_EVENT, SWEEP_POLL_MS, sweepScope } from '../lib/sweep'
import { buttonByText, clickAndSettle, mountHarness, type Harness } from '../test/settingsHarness'

const retentionSweepStatus = vi.fn()
const previewRetentionSweep = vi.fn()
const runRetentionSweep = vi.fn()
const removals = vi.fn()
const showToast = vi.fn()

vi.mock('../api/client', () => ({
  api: {
    retentionSweepStatus: () => retentionSweepStatus(),
    previewRetentionSweep: (scope: string) => previewRetentionSweep(scope),
    runRetentionSweep: (scope: string) => runRetentionSweep(scope),
    removals: () => removals(),
  },
}))
vi.mock('../context/ToastContext', () => ({ useToast: () => ({ showToast }) }))

const { DormancySweepSection } = await import('./SweepSection')

const candidate = (path: string, extra: Partial<RetentionCandidate> = {}): RetentionCandidate => ({
  project_path: path,
  retention: '30',
  source: 'default',
  dormant: false,
  idle_days: 45,
  outcome: 'would_go_dormant',
  ...extra,
})

const preview: RetentionReport = {
  at: '2026-12-02T09:00:00Z',
  enabled: true,
  dry_run: true,
  scope: 'all',
  checked: 9,
  would_go_dormant: 3,
  went_dormant: 0,
  skipped: 1,
  candidates: [
    candidate('/work/billing'),
    candidate('/spaces/ai-old/api', { space: '/spaces/ai-old' }),
    candidate('/spaces/ai-old/web', { space: '/spaces/ai-old' }),
    candidate('/git/api', { outcome: 'kept_as_copy_source', reason: 'a space copies from it' }),
  ],
}

const finished: RetentionReport = {
  ...preview,
  dry_run: false,
  would_go_dormant: 0,
  went_dormant: 3,
  candidates: preview.candidates!.map((c) => (c.outcome === 'would_go_dormant' ? { ...c, outcome: 'went_dormant' } : c)),
}

const status = (extra: Partial<RetentionSweepStatus> = {}): RetentionSweepStatus => ({ enabled: true, ...extra })

let h: Harness

beforeEach(() => {
  h = mountHarness()
  for (const fn of [retentionSweepStatus, previewRetentionSweep, runRetentionSweep, removals, showToast]) fn.mockReset()
  removals.mockResolvedValue({ active: [], recent: [] })
})

afterEach(() => {
  h.unmount()
  vi.useRealTimers()
})

const render = async (data: RetentionSweepStatus) => {
  retentionSweepStatus.mockResolvedValue(data)
  await act(async () => h.render(<DormancySweepSection />))
}

const button = (label: string) => buttonByText(h.container, label)
const checkbox = (label: string) => h.container.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)!
const text = () => h.container.textContent ?? ''

describe('sweepScope and groupCandidates', () => {
  it('maps the two checkboxes to a scope', () => {
    expect(sweepScope(true, true)).toBe('all')
    expect(sweepScope(true, false)).toBe('projects')
    expect(sweepScope(false, true)).toBe('spaces')
    expect(sweepScope(false, false)).toBeNull()
  })

  it('puts standalone projects first, then one group per space', () => {
    const groups = groupCandidates(preview.candidates!)
    expect(groups.map((g) => [g.label, g.candidates.length])).toEqual([
      ['Projects', 2],
      ['Space /spaces/ai-old', 2],
    ])
  })
})

describe('DormancySweepSection', () => {
  it('shows the last sweep grouped by space', async () => {
    await render(status({ report: finished }))
    expect(text()).toContain('Last sweep (projects and spaces) ran')
    expect(text()).toContain('3 went dormant')
    expect(text()).toContain('Projects · 2')
    expect(text()).toContain('Space /spaces/ai-old · 2')
    expect(text()).toContain('kept: copy source')
  })

  it('says no sweep has run yet', async () => {
    await render(status())
    expect(text()).toContain('No sweep has run yet.')
  })

  it('disables the real run and says why while dormancy is off', async () => {
    await render(status({ enabled: false }))
    expect(button('Run sweep now').disabled).toBe(true)
    expect(button('Preview sweep').disabled).toBe(false)
    expect(text()).toContain('Dormancy is off on this instance, so a sweep only reports.')
  })

  it('needs projects, spaces or both ticked', async () => {
    await render(status())
    await clickAndSettle(checkbox('Sweep projects') as unknown as HTMLButtonElement)
    await clickAndSettle(checkbox('Sweep spaces') as unknown as HTMLButtonElement)
    expect(button('Run sweep now').disabled).toBe(true)
    expect(button('Preview sweep').disabled).toBe(true)
    expect(text()).toContain('Tick Projects, Spaces or both.')
  })

  it('previews the ticked scope and can go back to the last sweep', async () => {
    previewRetentionSweep.mockResolvedValue({ ...preview, scope: 'spaces' })
    await render(status({ report: finished }))
    await clickAndSettle(checkbox('Sweep projects') as unknown as HTMLButtonElement)
    await clickAndSettle(button('Preview sweep'))
    expect(previewRetentionSweep).toHaveBeenCalledWith('spaces')
    expect(text()).toContain('Preview (spaces only) ran')
    expect(text()).toContain('Nothing was changed.')
    expect(runRetentionSweep).not.toHaveBeenCalled()
    await clickAndSettle(button('Show last sweep'))
    expect(text()).toContain('Last sweep (projects and spaces) ran')
  })

  it('asks before a real run, stating how many indexes are dropped, and can be cancelled', async () => {
    previewRetentionSweep.mockResolvedValue(preview)
    await render(status())
    await clickAndSettle(button('Run sweep now'))
    expect(previewRetentionSweep).toHaveBeenCalledWith('all')
    expect(runRetentionSweep).not.toHaveBeenCalled()
    expect(text()).toContain('This drops the index of 3 projects now: 1 standalone and 2 in spaces.')
    expect(text()).toContain('1 past retention is kept')
    await clickAndSettle(button('Cancel'))
    expect(text()).not.toContain('This drops the index')
    expect(runRetentionSweep).not.toHaveBeenCalled()
  })

  it('does not offer a run when nothing is past its retention', async () => {
    previewRetentionSweep.mockResolvedValue({ ...preview, would_go_dormant: 0, candidates: [] })
    await render(status())
    await clickAndSettle(button('Run sweep now'))
    expect(text()).not.toContain('This drops the index')
    expect(showToast).toHaveBeenCalledWith('Nothing is past its retention: there is nothing to run', 'info')
  })

  it('starts the real sweep on confirm, shows it running, then the result', async () => {
    vi.useFakeTimers()
    previewRetentionSweep.mockResolvedValue(preview)
    const running = { started_at: '2026-12-02T09:01:00Z', dry_run: false, scope: 'all' as const }
    runRetentionSweep.mockResolvedValue(status({ running }))
    await render(status())
    await clickAndSettle(button('Run sweep now'))
    await clickAndSettle(button('Drop 3 indexes'))
    expect(runRetentionSweep).toHaveBeenCalledWith('all')
    expect(text()).toContain('A sweep (projects and spaces) has been running since')
    expect(button('Sweep running…').disabled).toBe(true)
    expect(button('Preview sweep').disabled).toBe(true)

    retentionSweepStatus.mockResolvedValue(status({ report: finished }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(SWEEP_POLL_MS)
    })
    expect(text()).not.toContain('has been running since')
    expect(text()).toContain('3 went dormant')
    expect(text()).toContain('went dormant')
    expect(showToast).toHaveBeenCalledWith('Sweep finished: 3 went dormant, 1 kept', 'success')
    expect(button('Run sweep now').disabled).toBe(false)
  })

  it('reloads when dormancy settings are saved elsewhere on the page', async () => {
    await render(status({ enabled: false }))
    expect(button('Run sweep now').disabled).toBe(true)
    retentionSweepStatus.mockResolvedValue(status())
    await act(async () => {
      window.dispatchEvent(new Event(RETENTION_CHANGED_EVENT))
    })
    expect(button('Run sweep now').disabled).toBe(false)
    expect(text()).not.toContain('Dormancy is off')
  })

  it('reports a refused start', async () => {
    previewRetentionSweep.mockResolvedValue(preview)
    runRetentionSweep.mockRejectedValue(new Error('a dormancy sweep is already running'))
    await render(status())
    await clickAndSettle(button('Run sweep now'))
    await clickAndSettle(button('Drop 3 indexes'))
    expect(showToast).toHaveBeenCalledWith('a dormancy sweep is already running', 'error')
    expect(text()).not.toContain('This drops the index')
  })
})
