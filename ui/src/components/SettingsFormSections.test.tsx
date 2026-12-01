import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { api } from '../api/client'
import type { SettingsData } from '../api/types'
import { buttonByText, clickAndSettle, mountHarness, type Harness, typeInto } from '../test/settingsHarness'
import { EmbeddingSection, HostDiskSection, PerformanceSection, SecondEmbedderSection, WatcherSection } from './SettingsFormSections'

let h: Harness

beforeEach(() => {
  h = mountHarness()
})

afterEach(() => h.unmount())

const embedData = (extra: Partial<SettingsData> = {}) =>
  ({ EmbedBackend: 'onnx', EmbedHTTPURL: '', EmbedHTTPBearer: '', EmbedOpenAIAPIKey: '', EmbedActiveBackend: 'onnx', EmbedActiveModel: 'm', ...extra }) as SettingsData

const field = (label: string) =>
  [...h.container.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input, textarea')].find((el) => el.closest('.MuiFormControl-root')?.querySelector('label')?.textContent?.startsWith(label))!

describe('EmbeddingSection', () => {
  it('saves backend, URL and bearer in one batch', async () => {
    h.render(<EmbeddingSection data={embedData()} />)
    act(() => {
      h.container.querySelector<HTMLElement>('[role="combobox"]')!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }))
    })
    act(() => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((o) => o.textContent === 'http')!.click())
    typeInto(field('HTTP URL'), 'http://embed.local/embed')
    typeInto(field('HTTP bearer'), 'tok')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledTimes(1)
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_BACKEND: 'http', EMBED_HTTP_URL: 'http://embed.local/embed', EMBED_HTTP_BEARER: 'tok' })
  })

  it('leaves a stored secret alone when blank and sends "" only after Clear', async () => {
    h.render(<EmbeddingSection data={embedData({ EmbedBackend: 'openai', EmbedOpenAIAPIKeySet: true })} />)
    expect(field('OpenAI API key').value).toBe('')
    expect(h.container.textContent).toContain('Saved. Leave blank to keep it')
    expect(buttonByText(h.container, 'Save').disabled).toBe(true)
    typeInto(field('OpenAI API key'), 'x')
    typeInto(field('OpenAI API key'), '')
    expect(buttonByText(h.container, 'Save').disabled).toBe(true)
    act(() => buttonByText(h.container, 'Clear').click())
    expect(h.container.textContent).toContain('Removed when you save')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_OPENAI_API_KEY: '' })
  })
})

const PROVIDERS = [
  { value: 'auto', label: 'auto (CoreML (CPU/GPU/ANE))', device: 'CoreML (CPU/GPU/ANE)' },
  { value: 'coreml-ane', label: 'Neural Engine (ANE)', device: 'Neural Engine' },
  { value: 'cpu', label: 'CPU', device: 'CPU' },
]
const labels = () => [...h.container.querySelectorAll('label')].map((l) => l.textContent)
const pick = (labelId: string, option: string) => {
  act(() => {
    h.container.querySelector<HTMLElement>(`[aria-labelledby~="${labelId}"]`)!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }))
  })
  act(() => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((o) => o.textContent === option)!.click())
}

describe('EmbeddingSection backend fields', () => {
  it.each([
    ['onnx', ['Local device', 'Model directory'], ['HTTP URL', 'Ollama host', 'Base URL', 'Request timeout']],
    ['http', ['HTTP URL', 'HTTP bearer', 'Workers', 'Max workers'], ['Local device', 'Model directory', 'Ollama host', 'Base URL']],
    ['ollama', ['Ollama host', 'Ollama model'], ['Local device', 'HTTP URL', 'Base URL', 'Dimensions']],
    ['openai', ['Base URL', 'OpenAI API key', 'Model', 'Dimensions'], ['Local device', 'HTTP URL', 'Ollama host', 'Docker Model Runner URL']],
    ['docker', ['Docker Model Runner URL', 'Model', 'Dimensions'], ['Local device', 'HTTP URL', 'OpenAI API key', 'Base URL']],
  ])('shows only the %s fields', (backend, shown, hidden) => {
    h.render(<EmbeddingSection data={embedData({ EmbedBackend: backend, OnnxProviderOptions: PROVIDERS, EmbedWorkers: 3 })} />)
    for (const l of shown) expect(labels(), l).toContain(l)
    for (const l of hidden) expect(labels(), l).not.toContain(l)
  })

  it('saves the local device and marks the model directory as needing a restart', async () => {
    h.render(<EmbeddingSection data={embedData({ OnnxProviderOptions: PROVIDERS, EmbedModelDir: '/models/a' })} />)
    expect(h.container.textContent).toContain('Needs restart')
    pick('EMBED_ONNX_PROVIDER-label', 'Neural Engine (ANE)')
    typeInto(field('Model directory'), '/models/b')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_ONNX_PROVIDER: 'coreml-ane', MODEL_DIR: '/models/b' })
  })

  it('saves the openai base URL, model and dimensions without touching the stored key', async () => {
    h.render(<EmbeddingSection data={embedData({ EmbedBackend: 'openai', EmbedOpenAIAPIKeySet: true, EmbedOpenAIModel: 'old' })} />)
    typeInto(field('Base URL'), 'https://llm.example/v1')
    typeInto(field('Model'), 'text-embedding-3-small')
    typeInto(field('Dimensions'), '768')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({
      EMBED_OPENAI_BASE_URL: 'https://llm.example/v1',
      EMBED_OPENAI_MODEL: 'text-embedding-3-small',
      EMBED_OPENAI_DIMENSIONS: '768',
    })
  })

  it('keeps another backend\'s edits out of sight but in the draft, and never shows a saved secret', () => {
    h.render(<EmbeddingSection data={embedData({ EmbedBackend: 'http', EmbedHTTPBearerSet: true, EmbedOpenAIAPIKeySet: true })} />)
    expect(field('HTTP bearer').value).toBe('')
    for (const el of h.container.querySelectorAll('input')) expect(el.value).not.toContain('\u0000set')
    typeInto(field('HTTP URL'), 'http://x/embed')
    pick('EMBED_BACKEND-label', 'ollama')
    expect(labels()).not.toContain('HTTP URL')
    pick('EMBED_BACKEND-label', 'http')
    expect(field('HTTP URL').value).toBe('http://x/embed')
  })

  it('says when an environment variable wins over a field', () => {
    h.render(<EmbeddingSection data={embedData({ EmbedBackend: 'ollama', EmbedEnvOverrides: ['OLLAMA_HOST'] })} />)
    expect(h.container.textContent).toContain('The OLLAMA_HOST environment variable is set and wins over this value.')
  })
})

describe('WatcherSection', () => {
  it('toggles .log indexing as a draft', async () => {
    h.render(<WatcherSection data={{ WatcherIgnoreGlobs: '[]', IndexLogFiles: false } as SettingsData} />)
    const toggle = h.container.querySelector<HTMLInputElement>('input[type="checkbox"]')!
    act(() => toggle.click())
    expect(h.saveBatch).not.toHaveBeenCalled()
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ index_log_files: 'true' })
  })
})

describe('EmbeddingSection workers', () => {
  it('saves the worker count and its cap with the backend settings', async () => {
    h.render(<EmbeddingSection data={embedData({ EmbedWorkers: 3, EmbedWorkerMax: 15 })} />)
    expect(field('Workers').value).toBe('3')
    typeInto(field('Workers'), '6')
    typeInto(field('Max workers'), '8')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_WORKERS: '6', embed_worker_max: '8' })
  })

  it('hides the worker count for a server that does not report it', () => {
    h.render(<EmbeddingSection data={embedData({ EmbedWorkerMax: 15 })} />)
    expect(labels()).not.toContain('Workers')
    expect(labels()).toContain('Max workers')
  })
})

describe('SecondEmbedderSection', () => {
  const one = (extra: Partial<SettingsData> = {}) => embedData({ EmbedBackend: 'openai', EmbedAuxBackend: 'onnx', EmbedAuxWorkers: 0, EmbedAuxWorkerMax: 10, OnnxProviderOptions: PROVIDERS, ...extra })

  it('shows a single embedder as one option: no second card, just Add', () => {
    h.render(<SecondEmbedderSection data={one()} />)
    expect(h.container.textContent).toContain('One embedder')
    expect(labels()).toHaveLength(0)
    expect(buttonByText(h.container, 'Add an embedder')).toBeTruthy()
    expect(h.markDirty).not.toHaveBeenCalledWith('embedder-2', true)
  })

  it('adds a second embedder with its own backend, fields and workers in one save', async () => {
    h.render(<SecondEmbedderSection data={one()} />)
    act(() => buttonByText(h.container, 'Add an embedder').click())
    expect(field('Workers').value).toBe('1')
    pick('EMBED_AUX_BACKEND-label', 'ollama')
    typeInto(field('Ollama host'), 'http://big-box:11434')
    typeInto(field('Workers'), '4')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_AUX_BACKEND: 'ollama', OLLAMA_HOST: 'http://big-box:11434', EMBED_AUX_WORKERS: '4' })
  })

  it('does not offer embedder 1\'s backend, and offers the device only for the local model', () => {
    h.render(<SecondEmbedderSection data={one({ EmbedAuxWorkers: 2 })} />)
    expect(labels()).toContain('Local device')
    act(() => {
      h.container.querySelector<HTMLElement>('[aria-labelledby~="EMBED_AUX_BACKEND-label"]')!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }))
    })
    const offered = [...document.querySelectorAll<HTMLElement>('[role="option"]')].map((o) => o.textContent)
    expect(offered).toEqual(['onnx (local model)', 'http', 'ollama', 'docker (Model Runner)'])
    act(() => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((o) => o.textContent === 'http')!.click())
    expect(labels()).not.toContain('Local device')
    expect(labels()).toContain('HTTP URL')
  })

  it('warns when both embedders are on the same backend', () => {
    h.render(<SecondEmbedderSection data={one({ EmbedBackend: 'onnx', EmbedAuxWorkers: 2 })} />)
    expect(h.container.textContent).toContain("This is embedder 1's backend")
  })

  it('removes the second embedder by saving zero workers, and cancels an unsaved add', async () => {
    h.render(<SecondEmbedderSection data={one({ EmbedAuxWorkers: 3 })} />)
    act(() => buttonByText(h.container, 'Remove embedder 2').click())
    expect(h.container.textContent).toContain('Its workers stop when you save')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_AUX_WORKERS: '0' })
    h.unmount()
    h = mountHarness()
    h.render(<SecondEmbedderSection data={one()} />)
    act(() => buttonByText(h.container, 'Add an embedder').click())
    act(() => buttonByText(h.container, 'Remove embedder 2').click())
    expect(h.container.textContent).toContain('One embedder')
    expect(h.saveBatch).not.toHaveBeenCalled()
  })
})

describe('PerformanceSection', () => {
  it('holds the idle unload, remote request timeout and probe interval', async () => {
    h.render(<PerformanceSection data={{ IdleUnloadMinutes: 30, EmbedProbeIntervalSec: 10, EmbedRemoteTimeout: '' } as SettingsData} />)
    expect(labels()).toEqual(['Idle unload (minutes)', 'Request timeout', 'Probe interval (sec)'])
    typeInto(field('Request timeout'), '90s')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ EMBED_REMOTE_TIMEOUT: '90s' })
  })
})

describe('HostDiskSection', () => {
  afterEach(() => vi.restoreAllMocks())

  it('tests the typed URL without saving it and lists the disks', async () => {
    const spy = vi.spyOn(api, 'hostDiskTest').mockResolvedValue({ ok: true, disks: 2, devices: ['sda', 'sdb'], latency_ms: 12 })
    h.render(<HostDiskSection data={{} as SettingsData} />)
    expect(buttonByText(h.container, 'Test').disabled).toBe(true)
    typeInto(field('Host disk health URL'), ' http://pve:9633/metrics ')
    await clickAndSettle(buttonByText(h.container, 'Test'))
    expect(spy).toHaveBeenCalledWith('http://pve:9633/metrics')
    expect(h.saveBatch).not.toHaveBeenCalled()
    expect(h.container.textContent).toContain('Reached the exporter in 12 ms: 2 disks (sda, sdb).')
  })

  it('shows the error and the fix-it hint when the test fails', async () => {
    vi.spyOn(api, 'hostDiskTest').mockResolvedValue({
      ok: false,
      disks: 0,
      latency_ms: 3,
      error: 'fetch host disk health: connection refused',
      hint: 'Nothing is listening on that port.',
    })
    h.render(<HostDiskSection data={{ HostDiskHealthURL: 'http://pve:9633/metrics' } as SettingsData} />)
    await clickAndSettle(buttonByText(h.container, 'Test'))
    expect(h.container.textContent).toContain('connection refused')
    expect(h.container.textContent).toContain('Nothing is listening on that port.')
  })

  it('saves the URL as one key', async () => {
    h.render(<HostDiskSection data={{} as SettingsData} />)
    expect(buttonByText(h.container, 'Save').disabled).toBe(true)
    typeInto(field('Host disk health URL'), 'http://192.168.1.10:9633/metrics')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ host_disk_health_url: 'http://192.168.1.10:9633/metrics' })
  })

  it.each([
    ['192.168.1.10:9633/metrics', 'Must start with http:// or https://'],
    ['http://root:pw@pve:9633/metrics', 'Must not contain a user name or password'],
  ])('blocks %s before sending it', async (value, msg) => {
    h.render(<HostDiskSection data={{} as SettingsData} />)
    typeInto(field('Host disk health URL'), value)
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).not.toHaveBeenCalled()
    expect(h.container.textContent).toContain(msg)
  })

  it('clears a saved URL with an empty value', async () => {
    h.render(<HostDiskSection data={{ HostDiskHealthURL: 'http://pve:9633/metrics' } as SettingsData} />)
    expect(field('Host disk health URL').value).toBe('http://pve:9633/metrics')
    typeInto(field('Host disk health URL'), '')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenCalledWith({ host_disk_health_url: '' })
  })

  it('keeps the setup steps and the guide link next to the field', () => {
    h.render(<HostDiskSection data={{} as SettingsData} />)
    expect(h.container.textContent).toContain('How to set this up')
    expect(h.container.textContent).toContain('grep smartctl_device')
    const link = [...h.container.querySelectorAll('a')].find((a) => a.href.endsWith('docs/host-disk-health.md'))
    expect(link).toBeDefined()
  })
})
