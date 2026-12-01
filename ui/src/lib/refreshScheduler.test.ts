import { describe, expect, it } from 'vitest'

import { createRefreshScheduler } from './refreshScheduler'

type Key = 'health' | 'memory' | 'tools'

function harness(gapMs = 5000) {
  let clock = 0
  const timers: { at: number; fn: () => void; id: number }[] = []
  let nextId = 1
  const calls: Key[] = []
  const open: Partial<Record<Key, (() => void)[]>> = {}
  const scheduler = createRefreshScheduler<Key>({
    fetch: (key) => {
      calls.push(key)
      return new Promise<void>((resolve) => {
        open[key] = [...(open[key] ?? []), resolve]
      })
    },
    minIntervalMs: () => gapMs,
    now: () => clock,
    setTimer: (fn, ms) => {
      const id = nextId++
      timers.push({ at: clock + ms, fn, id })
      return id
    },
    clearTimer: (id) => {
      const i = timers.findIndex((t) => t.id === id)
      if (i >= 0) timers.splice(i, 1)
    },
  })
  const finish = async (key: Key) => {
    open[key]?.shift()?.()
    await Promise.resolve()
    await Promise.resolve()
  }
  const advance = (ms: number) => {
    clock += ms
    for (const t of timers.filter((x) => x.at <= clock)) {
      timers.splice(timers.indexOf(t), 1)
      t.fn()
    }
  }
  return { scheduler, calls, finish, advance }
}

describe('createRefreshScheduler', () => {
  it('fetches the active keys once when a view opens', () => {
    const h = harness()
    h.scheduler.setActive(['health', 'memory'])
    expect(h.calls).toEqual(['health', 'memory'])
  })

  it('skips a pushed refresh while the last request is still open', async () => {
    const h = harness(0)
    h.scheduler.setActive(['memory'])
    h.scheduler.request(['memory'])
    h.scheduler.request(['memory'])
    expect(h.calls).toEqual(['memory'])
    await h.finish('memory')
    h.scheduler.request(['memory'])
    expect(h.calls).toEqual(['memory', 'memory'])
  })

  it('spaces pushed refreshes by the minimum gap, sending one when it ends', async () => {
    const h = harness(5000)
    h.scheduler.setActive(['health'])
    await h.finish('health')
    h.advance(1000)
    h.scheduler.request(['health'])
    h.scheduler.request(['health'])
    expect(h.calls).toHaveLength(1)
    h.advance(3999)
    expect(h.calls).toHaveLength(1)
    h.advance(1)
    expect(h.calls).toHaveLength(2)
  })

  it('does not fetch keys the current view does not show until it does', async () => {
    const h = harness(0)
    h.scheduler.setActive(['health'])
    h.scheduler.request(['tools'])
    h.scheduler.request(['tools'], { force: true })
    expect(h.calls).toEqual(['health'])
    h.scheduler.setActive(['health', 'tools'])
    expect(h.calls).toEqual(['health', 'tools'])
  })

  it('does not refetch fresh data when the view comes back', async () => {
    const h = harness(0)
    h.scheduler.setActive(['tools'])
    await h.finish('tools')
    h.scheduler.setActive(['health'])
    h.scheduler.setActive(['tools'])
    expect(h.calls).toEqual(['tools', 'health'])
  })

  it('pauses pushed refreshes while the page is hidden and catches up once', async () => {
    const h = harness(0)
    h.scheduler.setActive(['health', 'memory'])
    await h.finish('health')
    await h.finish('memory')
    h.scheduler.setHidden(true)
    h.scheduler.request(['health'])
    h.scheduler.request(['health'])
    h.scheduler.request(['memory'])
    expect(h.calls).toHaveLength(2)
    h.scheduler.setHidden(false)
    expect(h.calls).toEqual(['health', 'memory', 'health', 'memory'])
  })

  it('runs a forced refresh at once, and once more after an open request', async () => {
    const h = harness(60_000)
    h.scheduler.setActive(['memory'])
    h.scheduler.request(['memory'], { force: true })
    h.scheduler.request(['memory'], { force: true })
    expect(h.calls).toHaveLength(1)
    await h.finish('memory')
    expect(h.calls).toHaveLength(2)
    await h.finish('memory')
    h.scheduler.request(['memory'], { force: true })
    expect(h.calls).toHaveLength(3)
  })

  it('keeps going after a failed fetch', async () => {
    let fail = true
    const calls: string[] = []
    const scheduler = createRefreshScheduler<Key>({
      fetch: (key) => {
        calls.push(key)
        return fail ? Promise.reject(new Error('boom')) : Promise.resolve()
      },
      minIntervalMs: () => 0,
    })
    scheduler.setActive(['health'])
    await Promise.resolve()
    await Promise.resolve()
    fail = false
    scheduler.request(['health'])
    expect(calls).toEqual(['health', 'health'])
  })

  it('stops after dispose', () => {
    const h = harness(0)
    h.scheduler.dispose()
    h.scheduler.setActive(['health'])
    h.scheduler.request(['health'], { force: true })
    expect(h.calls).toEqual([])
  })
})
