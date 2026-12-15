/**
 * Decides when each dashboard endpoint is fetched. The server pushes "refresh" messages every
 * couple of seconds; fetching on every one piled requests up behind slow endpoints until the
 * browser refused new ones. The scheduler keeps:
 *
 * - one request in flight per key (a push that arrives while one is open is skipped);
 * - a minimum gap between pushed refreshes of a key (the next one waits for the gap);
 * - nothing fetched for keys the visible tab doesn't show, or while the page is hidden —
 *   those keys are marked stale and fetched when they are next needed.
 *
 * `force` is for the user's own actions (a save, a retry, a filter change): it skips the gap,
 * and if a request is already open it runs once more when that one finishes.
 */

export interface RefreshSchedulerOptions<K extends string> {
  /** Fetches one key and applies the result. Rejections are the caller's to report. */
  fetch: (key: K) => Promise<unknown>
  /** Minimum ms between pushed refreshes of a key. */
  minIntervalMs: (key: K) => number
  now?: () => number
  setTimer?: (fn: () => void, ms: number) => unknown
  clearTimer?: (id: unknown) => void
}

export interface RefreshScheduler<K extends string> {
  /** Asks for keys to be refreshed. Inactive keys are only marked stale. */
  request: (keys: readonly K[], opts?: { force?: boolean }) => void
  /** Sets the keys the current view shows; stale or never-loaded ones are fetched now. */
  setActive: (keys: readonly K[]) => void
  /** Pauses pushed refreshes while the page is hidden; catches up when it shows again. */
  setHidden: (hidden: boolean) => void
  /** Cancels timers and ignores further requests. */
  dispose: () => void
}

interface KeyState {
  inFlight: boolean
  /** Run again as soon as the open request finishes. */
  again: boolean
  /** Needs a fetch once the key is active and the page is visible. */
  stale: boolean
  loaded: boolean
  lastStart: number
  timer: unknown
}

export function createRefreshScheduler<K extends string>(opts: RefreshSchedulerOptions<K>): RefreshScheduler<K> {
  const now = opts.now ?? (() => Date.now())
  const setTimer = opts.setTimer ?? ((fn, ms) => globalThis.setTimeout(fn, ms))
  const clearTimer = opts.clearTimer ?? ((id) => globalThis.clearTimeout(id as ReturnType<typeof setTimeout>))
  const states = new Map<K, KeyState>()
  let active = new Set<K>()
  let hidden = false
  let disposed = false

  const state = (key: K): KeyState => {
    let s = states.get(key)
    if (!s) {
      s = { inFlight: false, again: false, stale: false, loaded: false, lastStart: -Infinity, timer: null }
      states.set(key, s)
    }
    return s
  }

  const start = (key: K) => {
    const s = state(key)
    if (s.timer != null) {
      clearTimer(s.timer)
      s.timer = null
    }
    s.inFlight = true
    s.again = false
    s.stale = false
    s.loaded = true
    s.lastStart = now()
    const finish = () => {
      s.inFlight = false
      if (disposed || !s.again) return
      s.again = false
      if (active.has(key)) start(key)
      else s.stale = true
    }
    let task: Promise<unknown>
    try {
      task = opts.fetch(key)
    } catch {
      finish()
      return
    }
    task.then(finish, finish)
  }

  const pushed = (key: K) => {
    const s = state(key)
    if (!active.has(key) || hidden) {
      s.stale = true
      return
    }
    if (s.inFlight || s.timer != null) return
    const wait = s.lastStart + opts.minIntervalMs(key) - now()
    if (wait <= 0) {
      start(key)
      return
    }
    s.timer = setTimer(() => {
      s.timer = null
      if (disposed) return
      if (!active.has(key) || hidden) s.stale = true
      else if (!s.inFlight) start(key)
    }, wait)
  }

  const forced = (key: K) => {
    const s = state(key)
    if (!active.has(key)) {
      s.stale = true
      return
    }
    if (s.inFlight) s.again = true
    else start(key)
  }

  const catchUp = () => {
    for (const key of active) {
      const s = state(key)
      if ((s.stale || !s.loaded) && !s.inFlight) pushed(key)
    }
  }

  return {
    request(keys, { force = false } = {}) {
      if (disposed) return
      for (const key of keys) (force ? forced : pushed)(key)
    },
    setActive(keys) {
      if (disposed) return
      active = new Set(keys)
      for (const key of active) {
        const s = state(key)
        // A view the user just opened should not wait out the gap.
        if ((s.stale || !s.loaded) && !s.inFlight && !hidden) start(key)
      }
    },
    setHidden(next) {
      if (disposed || hidden === next) return
      hidden = next
      if (!hidden) catchUp()
    },
    dispose() {
      disposed = true
      for (const s of states.values()) {
        if (s.timer != null) clearTimer(s.timer)
        s.timer = null
      }
    },
  }
}
