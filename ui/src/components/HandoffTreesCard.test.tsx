import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { fixtureHandoffTreeDetail, fixtureHandoffTrees, fixtureHandoffTreesEmpty } from '../storybook/fixtures'
import { typeInto } from '../test/settingsHarness'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const handoffTreeDetail = vi.fn()
const flushHandoffTree = vi.fn()

vi.mock('../api/client', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../api/client')>()),
  api: {
    handoffTreeDetail: (id: string) => handoffTreeDetail(id),
    flushHandoffTree: (id: string) => flushHandoffTree(id),
  },
}))

const { HandoffTreesCard } = await import('./HandoffTreesCard')

let container: HTMLDivElement
let root: Root
const onChanged = vi.fn()

const render = async (data = fixtureHandoffTrees) => {
  await act(async () => {
    root.render(<HandoffTreesCard data={data} onChanged={onChanged} />)
  })
}
const rowIds = () => [...container.querySelectorAll('tbody tr')].map((r) => r.getAttribute('data-testid'))
const click = (el: Element) =>
  act(async () => {
    ;(el as HTMLElement).click()
  })
const button = (text: string, scope: ParentNode = document.body) => [...scope.querySelectorAll('button')].find((b) => b.textContent?.includes(text))!

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  handoffTreeDetail.mockReset().mockResolvedValue(fixtureHandoffTreeDetail)
  flushHandoffTree.mockReset().mockResolvedValue({ status: 'ok', flushed: { tree_id: 'x', handoffs: 1, children: 1, notes_deleted: 0, memory_deleted: 0 } })
  onChanged.mockReset()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const [live, old] = fixtureHandoffTrees.trees

describe('HandoffTreesCard', () => {
  it('lists one row per tree, named after its first handoff, live trees first', async () => {
    await render()
    expect(rowIds()).toEqual([`handoff-tree-${live.tree_id}`, `handoff-tree-${old.tree_id}`])
    const first = container.querySelector('tbody tr')!
    expect(first.textContent).toContain('Trace the auth middleware')
    expect(first.textContent).toContain(live.root_session_id)
  })

  it('filters rows as you type', async () => {
    await render()
    await typeInto(container.querySelector<HTMLInputElement>('input[aria-label="Filter handoff trees"]')!, live.root_session_id)
    expect(rowIds()).toEqual([`handoff-tree-${live.tree_id}`])
    await typeInto(container.querySelector<HTMLInputElement>('input[aria-label="Filter handoff trees"]')!, 'zzz-no-such-tree')
    expect(rowIds()).toEqual([])
    expect(container.textContent).toContain('No trees match')
  })

  it('sorts by a column when its header is clicked', async () => {
    await render()
    const saved = [...container.querySelectorAll('th .MuiTableSortLabel-root')].find((h) => h.textContent === 'Saved')!
    await click(saved)
    const bySavedDesc = [...fixtureHandoffTrees.trees].sort((a, b) => b.tokens_saved - a.tokens_saved).map((t) => `handoff-tree-${t.tree_id}`)
    expect(rowIds()).toEqual(bySavedDesc)
    await click(saved)
    expect(rowIds()).toEqual([...bySavedDesc].reverse())
  })

  it('opens a drawer with the brief, child results, claims and scratchpad', async () => {
    await render()
    await click(container.querySelector(`[data-testid="handoff-tree-${live.tree_id}"]`)!)
    expect(handoffTreeDetail).toHaveBeenCalledWith(live.tree_id)
    const drawer = document.body.querySelector('[data-testid="handoff-tree-drawer"]')!
    expect(drawer.textContent).toContain('Report: the middleware order')
    expect(drawer.textContent).toContain('Held by router to middleware — adding a trace log')
    expect(drawer.textContent).toContain('Waiting #1')
    expect(drawer.textContent).toContain('The token is read in requireSession()')
    expect(drawer.textContent).toContain('retracted')
    const partial = live.handoffs.flatMap((h) => h.children).find((c) => c.status === 'partial' || c.status === 'failed')
    if (partial) expect(drawer.textContent).toMatch(/Ended partial|Failed/)
  })

  it('shows the error when the drawer detail fails to load', async () => {
    handoffTreeDetail.mockRejectedValue(new Error('detail: HTTP 500'))
    await render()
    await click(container.querySelector(`[data-testid="handoff-tree-${live.tree_id}"]`)!)
    expect(document.body.querySelector('[data-testid="handoff-tree-drawer"]')!.textContent).toContain('detail: HTTP 500')
  })

  it('flushes every expired tree after one confirmation', async () => {
    await render()
    const expired = fixtureHandoffTrees.trees.filter((t) => t.expired)
    expect(expired.length).toBeGreaterThan(0)
    await click(button(`Flush all expired (${expired.length})`, container))
    expect(flushHandoffTree).not.toHaveBeenCalled()
    await click(button('Flush tree'))
    expect(flushHandoffTree.mock.calls.map((c) => c[0])).toEqual(expired.map((t) => t.tree_id))
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('explains the empty state and offers no bulk flush', async () => {
    await render(fixtureHandoffTreesEmpty)
    expect(container.textContent).toContain('No handoff trees')
    expect(container.textContent).not.toContain('Flush all expired')
  })
})
