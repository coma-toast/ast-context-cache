import { useSyncExternalStore } from 'react'

import type { Removal, RemovalsStatus } from '../api/types'

import { api } from '../api/client'

/** How often the removal list is fetched while something on the page shows it. */
export const REMOVALS_POLL_MS = 1500

let current: RemovalsStatus | null = null
let timer: ReturnType<typeof setInterval> | undefined
const listeners = new Set<() => void>()

const poll = async () => {
  try {
    current = await api.removals()
    for (const l of listeners) l()
  } catch {
    // transient poll failure: try again next tick
  }
}

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  if (listeners.size === 1) {
    void poll()
    timer = setInterval(() => void poll(), REMOVALS_POLL_MS)
  }
  return () => {
    listeners.delete(listener)
    if (listeners.size === 0) {
      clearInterval(timer)
      current = null
    }
  }
}

/**
 * Index removals queued, running and recently finished. The state lives in the server, so it
 * survives a reload; every component on the page shares one poll.
 */
export const useRemovals = (): RemovalsStatus | null => useSyncExternalStore(subscribe, () => current)

/** Fetches the list now, e.g. right after starting a delete, so it shows without waiting a tick. */
export const refreshRemovals = () => poll()

/** The queued or running removal for one project, if any. */
export const useActiveRemoval = (projectPath: string): Removal | undefined =>
  useRemovals()?.active?.find((r) => r.project_path === projectPath)
