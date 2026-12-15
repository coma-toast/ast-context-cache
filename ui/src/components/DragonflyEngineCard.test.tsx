import { ThemeProvider } from '@mui/material/styles'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { dashboardTheme } from '../theme'
import { DragonflyEngineCard } from './DragonflyEngineCard'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  vi.restoreAllMocks()
  act(() => root.unmount())
  container.remove()
})

describe('DragonflyEngineCard', () => {
  it('renders cleanly in standalone mode when Engine is disabled', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ enabled: false, connected: false }),
      }),
    )

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard />
        </ThemeProvider>,
      )
    })

    expect(container.textContent).toContain('Dragonfly Engine')
    expect(container.textContent?.toLowerCase()).toContain('standalone')
    expect(container.textContent?.toLowerCase()).not.toContain('error')
  })

  it('displays speculative hit rate, saved decode steps, and per-order 3..8-gram stats when connected', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          enabled: true,
          connected: true,
          mode: 'dynamic',
          totals: {
            entries: 120,
            hits: 30,
            accepted_tokens: 90,
            proposed_tokens: 120,
            saved_decode_steps: 42,
            hit_rate: 0.75,
          },
          repos: [
            {
              repo_id: 'demo_repo',
              by_order: {
                '3': { entries: 40, hits: 12, acceptance_rate: 0.7 },
                '5': { entries: 50, hits: 10, acceptance_rate: 0.8 },
                '8': { entries: 30, hits: 8, acceptance_rate: 0.85 },
              },
            },
          ],
        }),
      }),
    )

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard />
        </ThemeProvider>,
      )
    })

    const text = container.textContent ?? ''
    expect(text).toContain('Dragonfly Engine')
    expect(text).toContain('75%')
    expect(text).toContain('42')
    expect(text).toContain('3-gram')
    expect(text).toContain('5-gram')
    expect(text).toContain('8-gram')
  })

  it('supports real oMLX /admin/api/ngram/stats fields (verify_hit_rate, total_entries, accept_rate)', async () => {
    vi.stubGlobal('fetch', vi.fn())

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard
            initialStats={{
              enabled: true,
              connected: true,
              mode: 'dynamic',
              totals: {
                total_entries: 59111,
                saved_decode_steps: 11898,
                verify_hit_rate: 0.581,
                token_accept_rate: 0.282,
                avg_accepted_length: 3.79,
                by_order: {
                  '3': { entries: 2026, accept_rate: 0.265, avg_accepted_length: 2.15 },
                  '8': { entries: 28151, accept_rate: 0.267, avg_accepted_length: 5.73 },
                },
              },
            }}
          />
        </ThemeProvider>,
      )
    })

    const text = container.textContent ?? ''
    expect(text).toContain('Connected · dynamic')
    expect(text).toContain('58%')
    expect(text).toContain('11,898')
    expect(text).toContain('59,111')
    expect(text).toContain('28% (3.79 tok)')
    expect(text).toContain('3-gram')
    expect(text).toContain('8-gram')
  })

  it('routes Configure to onOpenSettings first, falling back to onOpenAnalytics, and routes Engine analytics to onOpenAnalytics', async () => {
    const onOpenSettings = vi.fn()
    const onOpenAnalytics = vi.fn()

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard
            initialStats={{ enabled: false, connected: false }}
            onOpenSettings={onOpenSettings}
            onOpenAnalytics={onOpenAnalytics}
          />
        </ThemeProvider>,
      )
    })

    const cfgBtn1 = Array.from(container.querySelectorAll('button')).find((b) => b.textContent === 'Configure')
    expect(cfgBtn1).toBeTruthy()
    await act(async () => {
      cfgBtn1?.click()
    })
    expect(onOpenSettings).toHaveBeenCalledTimes(1)
    expect(onOpenAnalytics).not.toHaveBeenCalled()

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard
            initialStats={{ enabled: false, connected: false }}
            onOpenAnalytics={onOpenAnalytics}
          />
        </ThemeProvider>,
      )
    })

    const cfgBtn2 = Array.from(container.querySelectorAll('button')).find((b) => b.textContent === 'Configure')
    expect(cfgBtn2).toBeTruthy()
    await act(async () => {
      cfgBtn2?.click()
    })
    expect(onOpenAnalytics).toHaveBeenCalledTimes(1)

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineCard
            initialStats={{ enabled: true, connected: true, mode: 'dynamic' }}
            onOpenSettings={onOpenSettings}
            onOpenAnalytics={onOpenAnalytics}
          />
        </ThemeProvider>,
      )
    })

    const analyticsBtn = Array.from(container.querySelectorAll('button')).find((b) => b.textContent === 'Engine analytics')
    expect(analyticsBtn).toBeTruthy()
    await act(async () => {
      analyticsBtn?.click()
    })
    expect(onOpenAnalytics).toHaveBeenCalledTimes(2)
    expect(onOpenSettings).toHaveBeenCalledTimes(1)
  })
})
