import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { AnalyticsData, AnalyticsSlowCall } from '../api/types'
import { fixtureAnalytics, fixtureAnalyticsEmpty, fixtureAnalyticsSparse, fixtureIndexCharts, fixtureIndexChartsEmpty, fixtureSlowCalls } from '../storybook/analyticsFixtures'
import { buttonByText } from '../test/settingsHarness'

// Hoisted with the mock below, which runs before this file's imports.
const { analytics, analyticsSlowest, indexCall } = vi.hoisted(() => ({
  analytics: vi.fn<(projectId: string | undefined, range: string) => Promise<AnalyticsData>>(),
  analyticsSlowest: vi.fn<(tool: string) => Promise<AnalyticsSlowCall[]>>(),
  indexCall: vi.fn(async () => []),
}))

// Any other endpoint would be a fetch the tab has no business making.
vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  const known: Record<string, unknown> = { analytics, analyticsSlowest, symbolKinds: indexCall, languageStats: indexCall, topImports: indexCall }
  return {
    ...actual,
    api: new Proxy(
      {},
      {
        get: (_t, key: string) =>
          known[key] ??
          (() => {
            throw new Error(`unexpected api.${key}`)
          }),
      },
    ),
  }
})

const { AnalyticsTab, AnalyticsView, ANALYTICS_REFRESH_MS } = await import('./AnalyticsTab')

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  analytics.mockClear()
  analytics.mockImplementation(async () => fixtureAnalytics)
  analyticsSlowest.mockClear()
  analyticsSlowest.mockImplementation(async () => fixtureSlowCalls)
  indexCall.mockClear()
  window.history.replaceState(null, '', '/dashboard/?tab=analytics')
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
  vi.useRealTimers()
})

const settle = () => act(async () => {})
const text = () => container.textContent ?? ''
const row = (tool: string) => [...container.querySelectorAll<HTMLElement>('tbody tr')].find((r) => r.textContent?.startsWith(tool))!
const sortHeader = (label: string) => [...container.querySelectorAll<HTMLElement>('th .MuiTableSortLabel-root')].find((el) => el.textContent?.startsWith(label))!
const rowOrder = () => [...container.querySelectorAll('tbody tr')].map((r) => r.querySelector('td')?.textContent?.replace('Slow', ''))

const view = (data: AnalyticsData | null, over: Partial<Parameters<typeof AnalyticsView>[0]> = {}) => (
  <AnalyticsView
    data={data}
    index={fixtureIndexCharts}
    range="30d"
    loading={false}
    error=""
    onRangeChange={() => {}}
    onRefresh={() => {}}
    loadSlowest={analyticsSlowest}
    {...over}
  />
)

describe('AnalyticsView', () => {
  it('puts the graphs first, then the slow-tool finder, the tool table and the index charts', () => {
    act(() => root.render(view(fixtureAnalytics)))
    const t = text()
    const order = ['Calls per day', 'Latency', 'Tokens saved per day', 'Errors and timeouts per day', 'Slow-tool finder', 'Tool performance', 'Symbols by kind', 'Top imports'].map((s) => t.indexOf(s))
    expect(order.every((i) => i >= 0)).toBe(true)
    expect([...order].sort((a, b) => a - b)).toEqual(order)
  })

  it('shows totals with the change against the previous period', () => {
    act(() => root.render(view(fixtureAnalytics)))
    expect(text()).toContain('4,180▲ 7% vs previous 30 days')
    expect(text()).toContain('18 ms typical · 1.2 min slowest 5%')
  })

  it('calls out the slow tools by name', () => {
    act(() => root.render(view(fixtureAnalytics)))
    expect(text()).toContain('3 tools have a slowest 5% of 10 s or more:')
    expect(text()).toContain('search_semantic · 4.0 min')
  })

  it('sorts the tool table by total time, and by a column when its header is selected', () => {
    act(() => root.render(view(fixtureAnalytics)))
    expect(rowOrder().slice(0, 3)).toEqual(['search_semantic', 'get_context_capsule', 'diff_impact'])
    act(() => sortHeader('Calls').click())
    expect(rowOrder()[0]).toBe('get_file_context')
    act(() => sortHeader('Calls').click())
    expect(rowOrder()[0]).toBe('store_memory')
  })

  it("opens a tool's latency spread and slowest calls from its row", async () => {
    act(() => root.render(view(fixtureAnalytics)))
    await act(async () => row('search_semantic').click())
    expect(analyticsSlowest).toHaveBeenCalledWith('search_semantic')
    const drawer = document.body.querySelector<HTMLElement>('.MuiDrawer-root')!
    expect(drawer.textContent).toContain('Latency spread')
    expect(drawer.textContent).toContain('where are invoices rounded')
    expect(drawer.textContent).toContain('Error: context deadline exceeded')
  })

  it('says so when a range has no calls, instead of drawing empty charts', () => {
    act(() => root.render(view(fixtureAnalyticsEmpty, { index: fixtureIndexChartsEmpty })))
    expect(text().match(/No calls in this range/g)).toHaveLength(6)
    expect(text()).toContain('Nothing indexed yet')
    expect(text()).not.toMatch(/[▲▼]/)
    expect(text()).not.toContain('NaN')
  })

  it('renders sparse data without a comparison when the previous period was empty', () => {
    act(() => root.render(view(fixtureAnalyticsSparse)))
    expect(text()).toContain('14none in the previous 30 days')
    expect(text()).toContain("No tool's slowest 5% of calls takes 10 s or more.")
    expect(text()).not.toContain('NaN')
  })

  it('keeps the last result on screen when a refresh fails', () => {
    act(() => root.render(view(fixtureAnalytics, { error: 'HTTP 500' })))
    expect(text()).toContain("Couldn't load analytics; showing the last result. HTTP 500")
    expect(text()).toContain('Slow-tool finder')
  })
})

describe('AnalyticsTab', () => {
  it('loads only its own endpoints, once each, when opened', async () => {
    act(() => root.render(<AnalyticsTab projectId="/proj" />))
    await settle()
    expect(analytics).toHaveBeenCalledTimes(1)
    expect(analytics).toHaveBeenCalledWith('/proj', '30d')
    expect(indexCall).toHaveBeenCalledTimes(3)
    expect(text()).toContain('Slow-tool finder')
  })

  it('reads the range from the address and writes it back on change', async () => {
    window.history.replaceState(null, '', '/dashboard/?tab=analytics&range=7d')
    act(() => root.render(<AnalyticsTab />))
    await settle()
    expect(analytics).toHaveBeenLastCalledWith(undefined, '7d')
    await act(async () => buttonByText(container, '24 hours').click())
    expect(analytics).toHaveBeenLastCalledWith(undefined, '24h')
    expect(window.location.search).toBe('?tab=analytics&range=24h')
    expect(indexCall).toHaveBeenCalledTimes(3)
  })

  it('refreshes once a minute, skips a tick while a request is open, and pauses when hidden', async () => {
    vi.useFakeTimers()
    let finish: (d: AnalyticsData) => void = () => {}
    analytics.mockImplementation(() => new Promise<AnalyticsData>((resolve) => (finish = resolve)))
    act(() => root.render(<AnalyticsTab />))
    expect(analytics).toHaveBeenCalledTimes(1)
    await act(async () => vi.advanceTimersByTime(ANALYTICS_REFRESH_MS * 3))
    expect(analytics).toHaveBeenCalledTimes(1)
    await act(async () => finish(fixtureAnalytics))
    await act(async () => vi.advanceTimersByTime(ANALYTICS_REFRESH_MS))
    expect(analytics).toHaveBeenCalledTimes(2)
    await act(async () => finish(fixtureAnalytics))

    const visibility = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
    await act(async () => vi.advanceTimersByTime(ANALYTICS_REFRESH_MS * 2))
    expect(analytics).toHaveBeenCalledTimes(2)
    visibility.mockRestore()
  })

  it('stops refreshing once the tab is closed', async () => {
    vi.useFakeTimers()
    act(() => root.render(<AnalyticsTab />))
    await settle()
    act(() => root.render(<div />))
    await act(async () => vi.advanceTimersByTime(ANALYTICS_REFRESH_MS * 2))
    expect(analytics).toHaveBeenCalledTimes(1)
  })
})
