import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Removal, RemovalsStatus } from '../api/types'
import { mountHarness, type Harness } from '../test/settingsHarness'

const removals = vi.fn()

vi.mock('../api/client', () => ({
  api: { removals: () => removals() },
}))

const { DormantRemovals, IndexRemovalsSection, ProjectRemovalStatus } = await import('./RemovalsSection')
const { REMOVALS_POLL_MS } = await import('../hooks/useRemovals')

const removal = (extra: Partial<Removal> = {}): Removal => ({
  id: 'rm_1',
  project_path: '/spaces/ai-old/api',
  reason: 'went_dormant',
  scope: 'index',
  state: 'running',
  phase: 'removing_vectors',
  rows_total: 40000,
  rows_removed: 12000,
  queued_at: '2026-12-01T03:00:00Z',
  started_at: '2026-12-01T03:00:01Z',
  elapsed_ms: 65000,
  ...extra,
})

const finished = (extra: Partial<Removal> = {}): Removal =>
  removal({
    state: 'done',
    phase: undefined,
    rows_removed: 40000,
    bytes_freed: 88 * 1024 * 1024,
    bytes_kind: 'reusable',
    finished_at: '2026-12-01T03:02:09Z',
    elapsed_ms: undefined,
    duration_ms: 128000,
    ...extra,
  })

const status = (active: Removal[] = [], recent: Removal[] = [], extra: Partial<RemovalsStatus> = {}): RemovalsStatus => ({
  active,
  recent,
  ...extra,
})

let h: Harness

beforeEach(() => {
  h = mountHarness()
  removals.mockReset()
})

afterEach(() => {
  h.unmount()
  vi.useRealTimers()
})

/** Renders and lets the first poll settle. */
const render = async (data: RemovalsStatus, ui = <IndexRemovalsSection />) => {
  removals.mockResolvedValue(data)
  await act(async () => h.render(ui))
}

const text = () => h.container.textContent ?? ''
const bar = () => h.container.querySelector<HTMLElement>('[role="progressbar"]')

describe('IndexRemovalsSection', () => {
  it('says so when nothing is being removed and nothing has been', async () => {
    await render(status())
    expect(text()).toContain('Nothing is being removed.')
    expect(text()).toContain('No index has been removed yet.')
    expect(bar()).toBeNull()
  })

  it('shows the project, reason, phase, rows of the total and elapsed time while a removal runs', async () => {
    await render(status([removal({ batch_index: 2, batch_size: 5 })]))
    expect(text()).toContain('/spaces/ai-old/api')
    expect(text()).toContain('went dormant')
    expect(h.container.querySelector('[aria-label="Removals in progress"]')?.textContent).not.toContain('prune')
    expect(text()).toContain('project 2 of 5')
    expect(text()).toContain('Removing vectors · 12,000 of 40,000 rows · 1m 05s')
    expect(bar()?.getAttribute('aria-valuenow')).toBe('30')
  })

  it('shows the queue position of a removal waiting behind another', async () => {
    await render(
      status([
        removal(),
        removal({ id: 'rm_2', project_path: '/spaces/ai-next/api', state: 'queued', phase: undefined, queue_position: 1, rows_total: 0, rows_removed: 0 }),
        removal({ id: 'rm_3', project_path: '/spaces/ai-last/api', state: 'queued', phase: undefined, queue_position: 2, rows_total: 0, rows_removed: 0 }),
      ]),
    )
    expect(text()).toContain('Queued · next')
    expect(text()).toContain('Queued · 1 ahead of it')
    expect(h.container.querySelectorAll('[role="progressbar"]')).toHaveLength(1)
  })

  it('shows compaction as reclaiming disk space, with counts and time but no bar', async () => {
    await render(status([removal({ reason: 'deleted', scope: 'everything', phase: 'compacting', rows_removed: 40000, elapsed_ms: 134000 })]))
    expect(text()).toContain('deleted by a person')
    expect(text()).toContain('Reclaiming disk space · 40,000 rows removed · 2m 14s')
    expect(bar()).toBeNull()
  })

  it('says when a removal is waiting for database maintenance or for the removals queued behind it', async () => {
    await render(
      status([
        removal({ phase: 'waiting_for_maintenance', rows_total: 0, rows_removed: 0, elapsed_ms: 45000 }),
        removal({ id: 'rm_2', reason: 'deleted', scope: 'everything', phase: 'waiting_to_compact', rows_removed: 40000, elapsed_ms: 70000 }),
      ]),
    )
    expect(text()).toContain('Waiting for database maintenance to finish · 45s')
    expect(text()).toContain('Waiting for queued removals before reclaiming disk space · 40,000 rows removed · 1m 10s')
    expect(bar()).toBeNull()
  })

  it('shows no bar before the rows are counted', async () => {
    await render(status([removal({ phase: 'stopping_watcher', rows_total: 0, rows_removed: 0, elapsed_ms: 2000 })]))
    expect(text()).toContain('Stopping watcher · 2s')
    expect(bar()).toBeNull()
  })

  it('lists recent removals with reason, rows, space freed and duration', async () => {
    await render(
      status(
        [],
        [
          finished(),
          finished({ id: 'rm_b', project_path: '/git/scratch', reason: 'deleted', scope: 'everything', bytes_freed: 1536, bytes_kind: 'disk', duration_ms: 4000 }),
          finished({ id: 'rm_c', project_path: '/spaces/gone/web', reason: 'folder_missing', bytes_freed: undefined, bytes_kind: undefined }),
          finished({ id: 'rm_d', project_path: '/spaces/x/y', reason: 'prune' }),
        ],
      ),
    )
    const rows = [...h.container.querySelectorAll('[aria-label="Recent removals"] tbody tr')].map((r) => r.textContent ?? '')
    expect(rows).toHaveLength(4)
    expect(rows[0]).toContain('/spaces/ai-old/api')
    expect(rows[0]).toContain('went dormant')
    expect(rows[0]).toContain('index only')
    expect(rows[0]).toContain('40,000')
    expect(rows[0]).toContain('88.0 MB for reuse')
    expect(rows[0]).toContain('2m 08s')
    expect(rows[1]).toContain('deleted by a person')
    expect(rows[1]).toContain('index, notes, memory and handoffs')
    expect(rows[1]).toContain('1.5 KB on disk')
    expect(rows[2]).toContain('folder missing')
    expect(rows[2]).toContain('—')
    expect(rows[3]).toContain('prune')
  })

  it('shows a failed removal with its error and no row count', async () => {
    await render(status([], [finished({ state: 'error', rows_removed: 0, bytes_freed: undefined, error: 'failed to drop index data: database is locked' })]))
    expect(text()).toContain('Failed, the index was left in place: failed to drop index data: database is locked')
  })

  it('shows what a removal\'s compaction did: the files before and after', async () => {
    await render(
      status([], [finished({ bytes_kind: 'disk', compaction: { at: '2026-12-01T03:03:00Z', before_bytes: 6 * 1024 ** 3, after_bytes: 4.5 * 1024 ** 3 } })]),
    )
    expect(text()).toContain('88.0 MB on disk')
    expect(text()).toContain('Database files 6.0 GB → 4.5 GB')
  })

  it('shows a failed compaction with its error and when it will be retried', async () => {
    const failed = { at: '2026-12-01T03:03:00Z', before_bytes: 1024 ** 3, after_bytes: 1024 ** 3, error: 'index: database is locked', retry_at: '2026-12-01T03:04:00Z' }
    await render(status([], [finished({ compaction: failed })], { reclaimable_bytes: 1.5 * 1024 ** 3, index_bytes: 6 * 1024 ** 3, last_compaction: failed }))
    expect(text()).toContain('88.0 MB for reuse')
    expect(text()).toContain('Compaction failed (index: database is locked); retrying at')
    expect(text()).toContain('1.5 GB of the 6.0 GB index file is free space left by removals')
    expect(text()).toContain('Last compaction')
  })

  it('says when a compaction worked but the file is still waiting on a checkpoint', async () => {
    const pending = { at: '2026-12-01T03:03:00Z', before_bytes: 1024 ** 3, after_bytes: 1024 ** 3, checkpoint_pending: true }
    await render(status([], [finished({ compaction: pending })]))
    expect(text()).toContain('Compacted; the file on disk shrinks once the WAL checkpoint gets through (readers were busy)')
    expect(text()).toContain('88.0 MB for reuse')
  })

  it('says the daily compaction will try again once the retries are used up', async () => {
    const failed = { at: '2026-12-01T03:03:00Z', before_bytes: 1024 ** 3, after_bytes: 1024 ** 3, error: 'index: database is locked' }
    await render(status([], [], { reclaimable_bytes: 0, index_bytes: 1024 ** 3, last_compaction: failed }))
    expect(text()).toContain('Compaction failed (index: database is locked); the daily compaction will try again')
  })

  it('keeps polling, so progress moves and a finished removal moves to the recent list', async () => {
    vi.useFakeTimers()
    await render(status([removal()]))
    expect(text()).toContain('12,000 of 40,000 rows')

    removals.mockResolvedValue(status([removal({ rows_removed: 30000, elapsed_ms: 80000 })]))
    await act(async () => vi.advanceTimersByTime(REMOVALS_POLL_MS))
    expect(text()).toContain('30,000 of 40,000 rows')
    expect(bar()?.getAttribute('aria-valuenow')).toBe('75')

    removals.mockResolvedValue(status([], [finished()]))
    await act(async () => vi.advanceTimersByTime(REMOVALS_POLL_MS))
    expect(text()).toContain('Nothing is being removed.')
    expect(h.container.querySelectorAll('[aria-label="Recent removals"] tbody tr')).toHaveLength(1)
  })

  it('keeps the last list when a poll fails', async () => {
    vi.useFakeTimers()
    await render(status([removal()]))
    removals.mockRejectedValue(new Error('offline'))
    await act(async () => vi.advanceTimersByTime(REMOVALS_POLL_MS))
    expect(text()).toContain('12,000 of 40,000 rows')
  })
})

describe('ProjectRemovalStatus', () => {
  it('shows progress beside the project whose delete is running, and nothing for other projects', async () => {
    const deleting = removal({ project_path: '/git/scratch', reason: 'deleted', scope: 'everything' })
    await render(
      status([deleting]),
      <>
        <div id="mine">
          <ProjectRemovalStatus path="/git/scratch" />
        </div>
        <div id="other">
          <ProjectRemovalStatus path="/git/keep" />
        </div>
      </>,
    )
    expect(h.container.querySelector('#mine')?.textContent).toContain('Deleting (deleted by a person)')
    expect(h.container.querySelector('#mine')?.textContent).toContain('12,000 of 40,000 rows')
    expect(h.container.querySelector('#other')?.textContent).toBe('')
  })

  it('calls an index-only removal dropping the index, not deleting', async () => {
    await render(status([removal({ reason: 'reset' })]), <ProjectRemovalStatus path="/spaces/ai-old/api" compact />)
    expect(text()).toContain('Dropping index: Removing vectors')
    expect(text()).not.toContain('Deleting')
  })
})

describe('DormantRemovals', () => {
  it('renders nothing when no project is going dormant and none has', async () => {
    await render(status([removal({ reason: 'deleted' })], [finished({ reason: 'prune' })]), <DormantRemovals />)
    expect(text()).toBe('')
  })

  it('shows the sweep as it runs: project N of M, the one waiting, and each result', async () => {
    await render(
      status(
        [
          removal({ batch_index: 2, batch_size: 3 }),
          removal({ id: 'rm_3', project_path: '/spaces/ai-next/api', state: 'queued', phase: undefined, queue_position: 1, batch_index: 3, batch_size: 3 }),
          removal({ id: 'rm_x', project_path: '/git/scratch', reason: 'deleted', scope: 'everything' }),
        ],
        [
          finished({ id: 'rm_0', project_path: '/spaces/ai-done/api' }),
          finished({ id: 'rm_e', project_path: '/spaces/ai-fail/api', state: 'error', error: 'database is locked', duration_ms: 30000 }),
        ],
      ),
      <DormantRemovals />,
    )
    expect(text()).toContain('Going dormant now')
    expect(text()).toContain('/spaces/ai-old/api · project 2 of 3')
    expect(text()).toContain('/spaces/ai-next/api · project 3 of 3')
    expect(text()).toContain('Queued · next')
    expect(text()).not.toContain('/git/scratch')
    expect(text()).toContain('Recently went dormant')
    expect(text()).toContain('/spaces/ai-done/api · 40,000 rows removed · 88.0 MB for reuse · 2m 08s')
    expect(text()).toContain('/spaces/ai-fail/api · failed after 30s: database is locked')
  })
})
