import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { fixtureSettings } from '../storybook/fixtures'
import { buttonByText, clickAndSettle, typeInto } from '../test/settingsHarness'

const saveSettings = vi.fn(async (settings: Record<string, string>) => ({ status: 'ok', values: settings }))

// Everything else the page fetches stays pending, so only the save path runs.
vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return { ...actual, api: new Proxy({}, { get: (_t, key) => (key === 'saveSettings' ? saveSettings : () => new Promise(() => {})) }) }
})

const { SettingsTab } = await import('./SettingsTab')

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  window.history.replaceState(null, '', '/dashboard/?tab=settings')
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
  saveSettings.mockClear()
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

const idleField = () =>
  [...container.querySelectorAll<HTMLInputElement>('input')].find((el) => el.closest('.MuiFormControl-root')?.querySelector('label')?.textContent?.startsWith('Idle unload'))!

const leavePage = () => {
  const e = new Event('beforeunload', { cancelable: true })
  window.dispatchEvent(e)
  return e.defaultPrevented
}

const tab = (label: string) => [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((t) => t.textContent?.replace(' •', '') === label)!
const openTab = (label: string) => act(() => tab(label).click())
const shown = (cardId: string) => {
  const card = container.querySelector<HTMLElement>(`#settings-${cardId}`)
  return !!card && getComputedStyle(card.closest('[role="tabpanel"]')!).display !== 'none'
}

describe('SettingsTab', () => {
  it('warns before leaving while a section is unsaved, and saves only that section', async () => {
    const onRefresh = vi.fn(async () => {})
    act(() => root.render(<SettingsTab data={fixtureSettings} mcpTier={null} onRefresh={onRefresh} />))
    expect(leavePage()).toBe(false)
    openTab('Embedding')
    typeInto(idleField(), '45')
    expect(leavePage()).toBe(true)
    expect(tab('Embedding').textContent).toBe('Embedding •')
    expect(tab('General').textContent).toBe('General')
    const card = container.querySelector<HTMLElement>('#settings-performance')!
    await clickAndSettle(buttonByText(card, 'Save'))
    expect(saveSettings).toHaveBeenCalledTimes(1)
    expect(saveSettings).toHaveBeenCalledWith({ idle_unload_minutes: '45' })
    expect(onRefresh).toHaveBeenCalledTimes(1)
    expect(leavePage()).toBe(false)
    expect(tab('Embedding').textContent).toBe('Embedding')
  })

  it('shows one tab at a time and keeps the open tab in the URL', () => {
    act(() => root.render(<SettingsTab data={fixtureSettings} mcpTier={null} onRefresh={() => {}} />))
    expect(shown('general')).toBe(true)
    expect(container.querySelector('#settings-performance')).toBeNull()
    openTab('Embedding')
    expect(shown('performance')).toBe(true)
    expect(shown('general')).toBe(false)
    expect(window.location.search).toBe('?tab=settings&group=embedding')
    openTab('General')
    expect(window.location.search).toBe('?tab=settings')
  })

  it('keeps unsaved edits and the tab marker when another tab is opened', () => {
    act(() => root.render(<SettingsTab data={fixtureSettings} mcpTier={null} onRefresh={() => {}} />))
    openTab('Embedding')
    typeInto(idleField(), '45')
    openTab('Storage')
    expect(tab('Embedding').textContent).toBe('Embedding •')
    expect(leavePage()).toBe(true)
    openTab('Embedding')
    expect(idleField().value).toBe('45')
  })

  it('opens the tab an old #settings-<card> link points at', () => {
    window.history.replaceState(null, '', '/dashboard/?tab=settings#settings-embed-queue')
    act(() => root.render(<SettingsTab data={fixtureSettings} mcpTier={null} onRefresh={() => {}} />))
    expect(shown('embed-queue')).toBe(true)
    expect(window.location.search).toBe('?tab=settings&group=embedding')
    expect(window.location.hash).toBe('#settings-embed-queue')
    act(() => {
      window.history.replaceState(null, '', '/dashboard/?tab=settings&group=embedding#settings-network')
      window.dispatchEvent(new Event('hashchange'))
    })
    expect(shown('network')).toBe(true)
    expect(tab('Access').getAttribute('aria-selected')).toBe('true')
  })
})
