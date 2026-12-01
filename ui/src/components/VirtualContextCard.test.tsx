import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ContextNoteListParams } from '../api/types'
import { ToastProvider } from '../context/ToastContext'
import { fixtureCleanupNotes, fixtureContextSessions, fixtureStats, fixtureWeeklyDigest } from '../storybook/fixtures'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const contextNotesList = vi.fn()
const contextNoteDelete = vi.fn()
const flushContextOrphans = vi.fn()

vi.mock('../api/client', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../api/client')>()),
  api: {
    contextNotesList: (params: ContextNoteListParams) => contextNotesList(params),
    contextNoteDelete: (ref: string) => contextNoteDelete(ref),
    flushContextOrphans: (project?: string) => flushContextOrphans(project),
  },
}))

const { VirtualContextCard } = await import('./VirtualContextCard')

let container: HTMLDivElement
let root: Root
const onChanged = vi.fn()
const stats = { ...fixtureStats, VirtualNotesCount: 123, VirtualOrphanCount: 107, VirtualUtilPct30d: 13 }

const render = async (projectPath?: string) => {
  await act(async () => {
    root.render(
      <ToastProvider>
        <VirtualContextCard stats={stats} digest={fixtureWeeklyDigest} sessions={fixtureContextSessions} projectPath={projectPath} onChanged={onChanged} />
      </ToastProvider>,
    )
  })
}
const click = (el: Element) =>
  act(async () => {
    ;(el as HTMLElement).click()
  })
const button = (text: string, scope: ParentNode = document.body) => [...scope.querySelectorAll('button')].find((b) => b.textContent?.includes(text))!

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  contextNotesList.mockReset().mockResolvedValue(fixtureCleanupNotes)
  contextNoteDelete.mockReset().mockImplementation(async (ref: string) => ({ status: 'deleted', ref, virtual_tokens_freed: 100 }))
  flushContextOrphans.mockReset().mockResolvedValue({ flushed_refs: 5, virtual_tokens_freed: 900, kept_recent: 1 })
  onChanged.mockReset()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

describe('VirtualContextCard', () => {
  it('shows stored notes against fetched and never-fetched ones, and what utilization means', async () => {
    await render()
    expect(container.querySelector('[data-testid="funnel-stored"]')!.textContent).toContain('123')
    expect(container.querySelector('[data-testid="funnel-fetched"]')!.textContent).toContain('16')
    expect(container.querySelector('[data-testid="funnel-fetched"]')!.textContent).toContain('13%')
    expect(container.querySelector('[data-testid="funnel-never"]')!.textContent).toContain('107')
    expect(container.textContent).toContain('30-day utilization is 13%: tokens fetched back ÷ tokens stored')
  })

  it('lists never-fetched notes first, oldest first, scoped to the project filter', async () => {
    await render('/Users/demo/project')
    expect(contextNotesList).toHaveBeenLastCalledWith({ filter: 'orphans', sort: 'oldest', project_id: '/Users/demo/project', per_page: 8, page: 1 })
    expect(container.querySelectorAll('[data-testid^="cleanup-note-"]')).toHaveLength(fixtureCleanupNotes.items.length)
    expect(container.textContent).toContain('Showing 3 of 31')
  })

  it('switches to the stale and largest views', async () => {
    await render()
    await click(button('Stale 30d+', container))
    expect(contextNotesList).toHaveBeenLastCalledWith({ filter: 'stale', sort: 'oldest', project_id: undefined, per_page: 8, page: 1 })
    await click(button('Largest', container))
    expect(contextNotesList).toHaveBeenLastCalledWith({ sort: 'largest', project_id: undefined, per_page: 8, page: 1 })
  })

  it('deletes only the ticked notes, and only after the review step', async () => {
    await render()
    const [first, second] = fixtureCleanupNotes.items
    expect(button('Review and delete', container).disabled).toBe(true)
    await click(container.querySelector(`[data-testid="cleanup-note-${first.ref}"]`)!)
    await click(container.querySelector(`[data-testid="cleanup-note-${second.ref}"]`)!)
    await click(button('Review and delete (2)', container))
    expect(contextNoteDelete).not.toHaveBeenCalled()
    const review = document.body.querySelector('[data-testid="cleanup-review-list"]')!
    expect(review.textContent).toContain(first.label)
    expect(review.textContent).toContain(second.label)
    await click(button('Delete 2 notes'))
    expect(contextNoteDelete.mock.calls.map((c) => c[0])).toEqual([first.ref, second.ref])
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('cancelling the review deletes nothing', async () => {
    await render()
    await click(container.querySelector(`[data-testid="cleanup-note-${fixtureCleanupNotes.items[0].ref}"]`)!)
    await click(button('Review and delete (1)', container))
    await click(button('Cancel'))
    expect(contextNoteDelete).not.toHaveBeenCalled()
  })

  it('says so when a view has nothing to clean up', async () => {
    contextNotesList.mockResolvedValue({ items: [], total: 0, page: 1, per_page: 8, total_pages: 0 })
    await render()
    expect(container.querySelector('[data-testid="context-cleanup"]')!.textContent).toContain('Every stored note has been fetched back')
  })

  it('shows the error when the list fails to load', async () => {
    contextNotesList.mockRejectedValue(new Error('context-notes: HTTP 500'))
    await render()
    expect(container.textContent).toContain('context-notes: HTTP 500')
  })
})
