import { ThemeProvider } from '@mui/material/styles'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { api } from '../api/client'
import { dashboardTheme } from '../theme'
import { CodebaseOptimizerPanel } from './CodebaseOptimizerPanel'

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

const sampleAnalyzeResponse = {
  auto_conventions_enabled: true,
  opt_report: {
    repo_root: '/Users/jason/demo',
    tokenizer_mode: 'offline_fallback',
    suppressed_count: 0,
    total_saved_steps: 14,
    clusters: [
      {
        id: 'syn_config',
        kind: 'synonym_local' as const,
        canonical_name: 'config',
        variants: [
          { name: 'config', count: 5 },
          { name: 'cfg', count: 3 },
        ],
        edits: [
          { file: 'a.go', start_byte: 10, end_byte: 13, old_text: 'cfg', new_text: 'config', line: 2 },
        ],
        score: 14,
        sim_delta: {
          before_steps: 2,
          after_steps: 16,
          saved_decode_steps: 14,
          before_hit_rate: 0.2,
          after_hit_rate: 0.7,
        },
        reason: 'Unify 1 local synonym occurrences',
      },
    ],
  },
  diff: {
    repo_root: '/Users/jason/demo',
    cluster_count: 1,
    edit_count: 1,
    added: 1,
    removed: 1,
    total_saved_steps: 14,
    unified_diff: '--- a/a.go\n+++ b/a.go\n@@ -2,1 +2,1 @@\n-cfg := 1\n+config := 1\n',
    files: [{ file: 'a.go', edits: 1, diff: '...', added: 1, removed: 1 }],
  },
  conventions: {
    toml_snippet: '[canonical]\n"cfg" = "config"\n',
    agents_snippet: '## N-gram & Speculative Decoding Conventions\n',
    compact_summary: 'Canonical N-gram conventions: config (+14 steps)',
  },
}

describe('CodebaseOptimizerPanel', () => {
  it('shows disabled banner with one-click enable when feature_ngram_optimizer is off', async () => {
    const statusSpy = vi
      .spyOn(api, 'optimizeStatus')
      .mockResolvedValueOnce({
        enabled: false,
        auto_conventions_enabled: true,
        engine_enabled: false,
        engine_connected: false,
      })
      .mockResolvedValueOnce({
        enabled: true,
        auto_conventions_enabled: true,
        engine_enabled: false,
        engine_connected: false,
      })
    const flagSpy = vi.spyOn(api, 'setFlag').mockResolvedValue({ status: 'ok', flags: [] })

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <CodebaseOptimizerPanel projectPath="/Users/jason/demo" />
        </ThemeProvider>,
      )
    })

    expect(container.textContent).toContain('feature_ngram_optimizer')
    const btn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Enable N-Gram Optimizer'),
    )
    expect(btn).toBeTruthy()

    await act(async () => {
      btn?.click()
    })

    expect(flagSpy).toHaveBeenCalledWith('feature_ngram_optimizer', true)
    expect(statusSpy).toHaveBeenCalledTimes(2)
    expect(container.textContent).toContain('Standalone (offline tokenizer)')
  })

  it('prompts to select a project when projectPath is empty', async () => {
    vi.spyOn(api, 'optimizeStatus').mockResolvedValue({
      enabled: true,
      auto_conventions_enabled: true,
      engine_enabled: false,
      engine_connected: false,
    })

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <CodebaseOptimizerPanel />
        </ThemeProvider>,
      )
    })

    expect(container.textContent).toContain('N-Gram Codebase Optimizer & Converter')
    expect(container.textContent).toContain('Standalone (offline tokenizer)')
    expect(container.textContent).toContain('Select a specific project')
  })

  it('analyzes a codebase, saves conventions, and runs test-gated convert after confirmation', async () => {
    vi.spyOn(api, 'optimizeStatus').mockResolvedValue({
      enabled: true,
      auto_conventions_enabled: true,
      engine_enabled: false,
      engine_connected: false,
    })
    const analyzeSpy = vi.spyOn(api, 'optimizeAnalyze').mockResolvedValue(sampleAnalyzeResponse)
    const convSpy = vi.spyOn(api, 'optimizeConventions').mockResolvedValue({
      conventions: {
        ...sampleAnalyzeResponse.conventions,
        wrote_conventions: true,
      },
      memory_ref: 'mem_123',
      total_saved_steps: 14,
      cluster_count: 1,
    })
    const convertSpy = vi.spyOn(api, 'optimizeConvert').mockResolvedValue({
      opt_report: sampleAnalyzeResponse.opt_report,
      diff: sampleAnalyzeResponse.diff,
      conventions: sampleAnalyzeResponse.conventions,
      applied: true,
      memory_ref: 'mem_456',
      apply_report: {
        repo_root: '/Users/jason/demo',
        net_saved_steps: 14,
        dry_run: false,
        results: [
          {
            cluster_id: 'syn_config',
            canonical_name: 'config',
            status: 'kept',
            saved_decode_steps: 14,
          },
        ],
      },
    })

    await act(async () => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <CodebaseOptimizerPanel projectPath="/Users/jason/demo" />
        </ThemeProvider>,
      )
    })

    const clickBtn = async (labelPart: string) => {
      const btn = Array.from(document.querySelectorAll('button')).find((b) =>
        b.textContent?.includes(labelPart),
      )
      expect(btn).toBeTruthy()
      await act(async () => {
        btn?.click()
      })
    }

    await clickBtn('Analyze Codebase')
    expect(analyzeSpy).toHaveBeenCalledWith('/Users/jason/demo', { scope: '', includeExported: false })
    expect(container.textContent).toContain('syn_config')
    expect(container.textContent).toContain('--- a/a.go')

    await clickBtn('Save Conventions')
    expect(convSpy).toHaveBeenCalledWith(
      expect.objectContaining({ project_path: '/Users/jason/demo', write_toml: true, store_memory: true }),
    )
    expect(container.textContent).toContain('mem_123')

    await clickBtn('Convert Codebase')
    expect(document.body.textContent).toContain('Confirm Test-Gated Codebase Conversion')

    await clickBtn('Run Conversion')
    expect(convertSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        project_path: '/Users/jason/demo',
        cluster_ids: ['syn_config'],
        write: true,
      }),
    )
    expect(container.textContent).toContain('1 clusters kept, 0 reverted')
  })
})
