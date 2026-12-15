import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { api } from '../api/client'
import type { FlagState, SettingsData } from '../api/types'
import { ToastProvider } from '../context/ToastContext'
import { buttonByText, clickAndSettle, mountHarness, type Harness, typeInto } from '../test/settingsHarness'
import { DragonflyEngineSettingsSection } from './DragonflyEngineSettingsSection'

let h: Harness

beforeEach(() => {
  h = mountHarness()
})

afterEach(() => {
  vi.restoreAllMocks()
  h.unmount()
})

const makeFlag = (overrides: Partial<FlagState> = {}): FlagState => ({
  key: 'feature_dragonfly_engine',
  description: 'Enable Dragonfly Engine integration',
  source: 'default',
  env: 'DRAGONFLY_FEATURE_ENGINE',
  enabled: false,
  default: false,
  locked: false,
  affects_tools: true,
  ...overrides,
})

const renderSection = (data: Partial<SettingsData> = {}) =>
  h.render(
    <ToastProvider>
      <DragonflyEngineSettingsSection data={data as SettingsData} />
    </ToastProvider>,
  )

const field = (label: string) =>
  [...h.container.querySelectorAll<HTMLInputElement>('input')].find((el) =>
    el.closest('.MuiFormControl-root')?.querySelector('label')?.textContent?.startsWith(label),
  )!

const toggleSwitch = () => h.container.querySelector<HTMLInputElement>('input[type="checkbox"]')!

describe('DragonflyEngineSettingsSection', () => {
  it('saves Engine URL and Admin API key together, and blocks invalid URLs', async () => {
    vi.spyOn(api, 'flags').mockResolvedValue({ flags: [makeFlag()] })
    vi.spyOn(api, 'engineStats').mockResolvedValue({ enabled: false, connected: false })

    await act(async () => {
      renderSection({})
    })

    expect(buttonByText(h.container, 'Save').disabled).toBe(true)

    typeInto(field('Engine URL'), '127.0.0.1:8000')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).not.toHaveBeenCalled()
    expect(h.container.textContent).toContain('Must start with http:// or https://')

    typeInto(field('Engine URL'), 'http://user:pass@127.0.0.1:8000')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).not.toHaveBeenCalled()
    expect(h.container.textContent).toContain('Must not contain a user name or password')

    typeInto(field('Engine URL'), 'http://127.0.0.1:8000')
    typeInto(field('Admin API key'), 'secret-token')
    await clickAndSettle(buttonByText(h.container, 'Save'))

    expect(h.saveBatch).toHaveBeenCalledTimes(1)
    expect(h.saveBatch).toHaveBeenCalledWith({
      dragonfly_engine_url: 'http://127.0.0.1:8000',
      dragonfly_engine_api_key: 'secret-token',
    })
  })

  it('masks a stored API key when editing only URL and clears it cleanly with Clear + Save', async () => {
    vi.spyOn(api, 'flags').mockResolvedValue({ flags: [makeFlag({ enabled: true, source: 'setting' })] })
    vi.spyOn(api, 'engineStats').mockResolvedValue({ enabled: true, connected: true, mode: 'dynamic' })

    await act(async () => {
      renderSection({
        DragonflyEngineURL: 'http://127.0.0.1:8000',
        DragonflyEngineAPIKeySet: true,
      })
    })

    expect(field('Admin API key').value).toBe('')
    expect(h.container.textContent).toContain('Saved. Leave blank to keep it')

    typeInto(field('Engine URL'), 'http://127.0.0.1:9000')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenLastCalledWith({ dragonfly_engine_url: 'http://127.0.0.1:9000' })

    act(() => {
      buttonByText(h.container, 'Clear').click()
    })
    expect(h.container.textContent).toContain('Removed when you save')
    await clickAndSettle(buttonByText(h.container, 'Save'))
    expect(h.saveBatch).toHaveBeenLastCalledWith({ dragonfly_engine_api_key: '' })
  })

  it('toggles feature_dragonfly_engine and refreshes engine status', async () => {
    vi.spyOn(api, 'flags').mockResolvedValue({ flags: [makeFlag({ enabled: false })] })
    const setFlagSpy = vi.spyOn(api, 'setFlag').mockResolvedValue({
      status: 'ok',
      flags: [makeFlag({ enabled: true, source: 'setting' })],
    })
    const statsSpy = vi
      .spyOn(api, 'engineStats')
      .mockResolvedValueOnce({ enabled: false, connected: false })
      .mockResolvedValueOnce({ enabled: true, connected: true, mode: 'dynamic' })

    await act(async () => {
      renderSection({})
    })

    expect(h.container.textContent).toContain('Standalone')
    expect(toggleSwitch().checked).toBe(false)
    expect(toggleSwitch().disabled).toBe(false)

    await act(async () => {
      toggleSwitch().click()
    })

    expect(setFlagSpy).toHaveBeenCalledWith('feature_dragonfly_engine', true)
    expect(statsSpy).toHaveBeenCalledTimes(2)
    expect(h.container.textContent).toContain('Connected · dynamic')
  })

  it('locks the enable switch when source is env', async () => {
    vi.spyOn(api, 'flags').mockResolvedValue({
      flags: [makeFlag({ enabled: true, source: 'env', locked: true, env: 'DRAGONFLY_FEATURE_ENGINE' })],
    })
    vi.spyOn(api, 'engineStats').mockResolvedValue({
      enabled: true,
      connected: false,
      error: 'connection refused',
    })

    await act(async () => {
      renderSection({})
    })

    expect(toggleSwitch().checked).toBe(true)
    expect(toggleSwitch().disabled).toBe(true)
    expect(h.container.textContent).toContain('Set by DRAGONFLY_FEATURE_ENGINE in the environment')
    expect(h.container.textContent).toContain('Disconnected')
    expect(h.container.textContent).toContain('connection refused')
  })

  it('refreshes connection status on Test connection and renders cleanly while pending', async () => {
    vi.spyOn(api, 'flags').mockImplementation(() => new Promise(() => {}))
    const statsSpy = vi
      .spyOn(api, 'engineStats')
      .mockImplementationOnce(() => new Promise(() => {}))
      .mockResolvedValueOnce({ enabled: true, connected: true, mode: 'dynamic' })

    await act(async () => {
      renderSection({ DragonflyEngineURL: 'http://127.0.0.1:8000' })
    })

    expect(h.container.querySelector('#settings-engine')).toBeTruthy()
    expect(field('Engine URL').value).toBe('http://127.0.0.1:8000')
    expect(h.markDirty).not.toHaveBeenCalledWith('engine', true)

    await clickAndSettle(buttonByText(h.container, 'Test connection'))
    expect(statsSpy).toHaveBeenCalledTimes(2)
    expect(h.container.textContent).toContain('Connected · dynamic')
  })
})
