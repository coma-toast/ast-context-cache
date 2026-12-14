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
})
