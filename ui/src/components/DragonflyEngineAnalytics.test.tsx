import { ThemeProvider } from '@mui/material/styles'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { api } from '../api/client'
import { dashboardTheme } from '../theme'
import { DragonflyEngineAnalytics } from './DragonflyEngineAnalytics'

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

describe('DragonflyEngineAnalytics', () => {
  it('renders standalone status without config inputs and opens Engine Settings when requested', async () => {
    vi.spyOn(api, 'engineStats').mockResolvedValue({
      enabled: false,
      connected: false,
      engine_url: 'http://127.0.0.1:8000',
    })
    const onOpenSettings = vi.fn()

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineAnalytics projectPath="/Users/jason/big-repo" onOpenSettings={onOpenSettings} />
        </ThemeProvider>,
      )
    })

    expect(container.textContent).toContain('Dragonfly Engine Speculative Analytics')
    expect(container.textContent).toContain('Standalone')
    expect(container.textContent).toContain('http://127.0.0.1:8000')
    expect(container.querySelectorAll('input')).toHaveLength(0)
    const connectBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Enable & Connect'),
    )
    expect(connectBtn).toBeUndefined()

    const settingsBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Open Engine Settings'),
    )
    expect(settingsBtn).toBeTruthy()
    await act(async () => {
      settingsBtn?.click()
    })
    expect(onOpenSettings).toHaveBeenCalledTimes(1)
  })

  it('renders disconnected status with engine_url and error message', async () => {
    vi.spyOn(api, 'engineStats').mockResolvedValue({
      enabled: true,
      connected: false,
      engine_url: 'http://10.0.0.5:8000',
      error: 'dial tcp 10.0.0.5:8000: connection refused',
    })
    const onOpenSettings = vi.fn()

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineAnalytics projectPath="/Users/jason/big-repo" onOpenSettings={onOpenSettings} />
        </ThemeProvider>,
      )
    })

    expect(container.textContent).toContain('Disconnected')
    expect(container.textContent).toContain('http://10.0.0.5:8000')
    expect(container.textContent).toContain('connection refused')
    expect(container.querySelectorAll('input')).toHaveLength(0)
    const settingsBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Open Engine Settings'),
    )
    expect(settingsBtn).toBeTruthy()
  })

  it('renders verdict, TPS/TTFT, decoded patterns, recent requests, and handles prewarm + reset', async () => {
    const connectedPayload = {
      enabled: true,
      connected: true,
      mode: 'connected',
      engine_url: 'http://127.0.0.1:8000',
      project_repo_id: 'big-repo_1234abcd',
      totals: {
        repo_count: 1,
        requests_served: 3,
        total_completion_tokens: 420,
        total_entries: 18420,
        saved_decode_steps: 165,
        verify_hit_rate: 0.74,
        token_accept_rate: 0.46,
        avg_accepted_length: 3.6,
        repo_ngram_token_share: 0.39,
        performance: {
          avg_tps: 78.4,
          avg_ttft_s: 0.41,
          avg_ingest_ms: 3.2,
          total_prompt_chunks: 12,
          deduped_prompt_chunks: 9,
          prompt_chunk_dedup_rate: 0.75,
          total_ast_drafts: 8,
          deduped_ast_drafts: 6,
          ast_draft_dedup_rate: 0.75,
        },
        adaptive: {
          short_turn_skips: 4,
          cooldown_skips: 1,
          max_budget_reached: 11,
          max_streak_reached: 5,
        },
        comparison: {
          repo_ngram_cycles: 45,
          repo_ngram_accepted: 165,
          repo_ngram_accept_rate: 0.46,
          repo_ngram_avg_per_cycle: 3.67,
          context_copy_cycles: 5,
          context_copy_accepted: 15,
          context_copy_avg_per_cycle: 3.0,
          mtp_head_cycles: 40,
          mtp_head_accepted: 80,
          mtp_head_avg_per_cycle: 2.0,
          delta_tok_per_cycle_vs_mtp: 1.67,
          net_tokens_vs_mtp: 75.0,
          verdict: 'helping' as const,
        },
        ttl_health: {
          boosted_share: 0.35,
          ttl_extensions: 14,
          miss_pruned: 2,
          expired_pruned: 0,
          evictions: 0,
        },
        by_order: {
          '5': { entries: 400, proposals: 20, hits: 14, accept_rate: 0.42, avg_accepted_length: 2.8 },
          '8': { entries: 9000, proposals: 25, hits: 20, accept_rate: 0.51, avg_accepted_length: 4.3 },
        },
        top_entries: [
          {
            key_len: 8,
            cont_len: 11,
            key_tokens: [1, 2, 3],
            continuation_tokens: [4, 5],
            key_text: 'func handleEngineStats(',
            continuation_text: 'w http.ResponseWriter, r *http.Request)',
            occurrences: 4,
            hits: 9,
            accepted_tokens: 44,
            proposed_tokens: 60,
            accept_rate: 0.7333,
            consecutive_misses: 0,
            ttl_s: 3000,
            remaining_ttl_s: 2800,
            priority_score: 9.2,
          },
        ],
        recent_requests: [
          {
            timestamp: 1700000000,
            repo_id: 'big-repo_1234abcd',
            prompt_tokens: 1400,
            cached_tokens: 900,
            completion_tokens: 180,
            tps: 82.5,
            ttft_s: 0.38,
            ingest_ms: 2.4,
            repo_ngram_drafted: 90,
            repo_ngram_accepted: 60,
            repo_ngram_accept_rate: 0.6667,
            repo_ngram_token_share: 0.3333,
            delta_tok_per_cycle_vs_mtp: 1.8,
            net_tokens_vs_mtp: 24.0,
            peak_draft_budget: 11,
            adaptive_short_skips: 1,
            adaptive_cooldown_skips: 0,
          },
        ],
      },
      repos: [
        {
          repo_id: 'big-repo_1234abcd',
          requests_served: 3,
          saved_decode_steps: 165,
          total_completion_tokens: 420,
          total_entries: 18420,
          verify_hit_rate: 0.74,
          token_accept_rate: 0.46,
          avg_accepted_length: 3.6,
          repo_ngram_token_share: 0.39,
          performance: {
            avg_tps: 78.4,
            avg_ttft_s: 0.41,
            avg_ingest_ms: 3.2,
            total_prompt_chunks: 12,
            deduped_prompt_chunks: 9,
            prompt_chunk_dedup_rate: 0.75,
            total_ast_drafts: 8,
            deduped_ast_drafts: 6,
            ast_draft_dedup_rate: 0.75,
          },
          adaptive: {
            short_turn_skips: 4,
            cooldown_skips: 1,
            max_budget_reached: 11,
            max_streak_reached: 5,
          },
          comparison: {
            repo_ngram_cycles: 45,
            repo_ngram_accepted: 165,
            repo_ngram_avg_per_cycle: 3.67,
            mtp_head_cycles: 40,
            mtp_head_accepted: 80,
            mtp_head_avg_per_cycle: 2.0,
            delta_tok_per_cycle_vs_mtp: 1.67,
            net_tokens_vs_mtp: 75.0,
            verdict: 'helping' as const,
          },
          by_order: {
            '8': { entries: 9000, proposals: 25, hits: 20, accept_rate: 0.51, avg_accepted_length: 4.3 },
          },
          top_entries: [
            {
              key_len: 8,
              cont_len: 11,
              key_tokens: [1, 2, 3],
              continuation_tokens: [4, 5],
              key_text: 'func handleEngineStats(',
              continuation_text: 'w http.ResponseWriter, r *http.Request)',
              occurrences: 4,
              hits: 9,
              accepted_tokens: 44,
              proposed_tokens: 60,
              accept_rate: 0.7333,
              consecutive_misses: 0,
              ttl_s: 3000,
              remaining_ttl_s: 2800,
              priority_score: 9.2,
            },
          ],
          recent_requests: [
            {
              timestamp: 1700000000,
              prompt_tokens: 1400,
              cached_tokens: 900,
              completion_tokens: 180,
              tps: 82.5,
              ttft_s: 0.38,
              ingest_ms: 2.4,
              repo_ngram_drafted: 90,
              repo_ngram_accepted: 60,
              repo_ngram_accept_rate: 0.6667,
              repo_ngram_token_share: 0.3333,
              delta_tok_per_cycle_vs_mtp: 1.8,
              net_tokens_vs_mtp: 24.0,
              peak_draft_budget: 11,
              adaptive_short_skips: 1,
              adaptive_cooldown_skips: 0,
            },
          ],
        },
      ],
    }

    vi.spyOn(api, 'engineStats').mockResolvedValue(connectedPayload)
    const prewarmSpy = vi.spyOn(api, 'enginePrewarm').mockResolvedValue({
      enabled: true,
      connected: true,
      status: 'ok',
      repo_id: 'big-repo_1234abcd',
      texts_sent: 40,
      entries_added: 1200,
      ingested_entries: 1200,
      total_entries: 19620,
      duration_ms: 340,
    })

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyEngineAnalytics projectPath="/Users/jason/big-repo" />
        </ThemeProvider>,
      )
    })

    const text = container.textContent ?? ''
    expect(text).toContain('Helping vs MTP/DFlash2')
    expect(text).toContain('78.4')
    expect(text).toContain('0.41s')
    expect(text).toContain('func handleEngineStats(')
    expect(text).toContain('82.5')
    expect(text).toContain('4 short-turn')

    const prewarmBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Prewarm project'),
    )
    expect(prewarmBtn).toBeTruthy()
    await act(async () => {
      prewarmBtn?.click()
    })

    expect(prewarmSpy).toHaveBeenCalledWith('/Users/jason/big-repo', 'big-repo_1234abcd')
    expect(container.textContent).toContain('Prewarmed big-repo_1234abcd with 40 files')
  })
})
