export type ToastSeverity = 'success' | 'error' | 'info' | 'warning'

export interface StackedToast {
  key: number
  message: string
  severity: ToastSeverity
  // Toasts in one group share a single hold: a newer toast takes it over and
  // the older one falls back to a normal timer.
  group?: string
  held: boolean
  durationMs: number
  /** How many times this same message arrived; shown as "×N" from 2 up. */
  count?: number
  /** Bumped when a repeat arrives, to restart the close timer. */
  renewed?: number
}

export interface ToastStackState {
  visible: StackedToast[]
  queued: StackedToast[]
}

export const MAX_VISIBLE_TOASTS = 10
export const TOAST_DURATION_MS = 4000
// A held toast still closes after this long, in case its release never
// arrives (a dropped WebSocket, a server restart).
export const MAX_HOLD_MS = 120_000
// Toasts waiting behind the visible ones. Past this the oldest waiting ones are dropped, so a
// flood can't keep replaying for hours.
export const MAX_QUEUED_TOASTS = 20
// "Close all" appears from this many visible toasts, or whenever any are waiting.
export const CLOSE_ALL_MIN_VISIBLE = 3

export const emptyToastStack: ToastStackState = { visible: [], queued: [] }

const unholdGroup = (list: StackedToast[], group: string | undefined) =>
  group === undefined ? list : list.map((t) => (t.group === group && t.held ? { ...t, held: false, durationMs: TOAST_DURATION_MS } : t))

const isRepeat = (a: StackedToast, b: StackedToast) => a.message === b.message && a.severity === b.severity && a.group === b.group

const bumpRepeat = (list: StackedToast[], toast: StackedToast): StackedToast[] | null => {
  const i = list.findIndex((t) => isRepeat(t, toast))
  if (i < 0) return null
  const prev = list[i]
  const next = [...list]
  next[i] = { ...prev, held: toast.held, durationMs: toast.durationMs, count: (prev.count ?? 1) + 1, renewed: (prev.renewed ?? 0) + 1 }
  return next
}

// pushToast adds a toast. A repeat of one already showing or waiting (same text, severity and
// group) raises that toast's count instead of adding another.
export function pushToast(state: ToastStackState, toast: StackedToast): ToastStackState {
  const visible = unholdGroup(state.visible, toast.group)
  const queued = unholdGroup(state.queued, toast.group)
  const bumpedVisible = bumpRepeat(visible, toast)
  if (bumpedVisible) return { visible: bumpedVisible, queued }
  const bumpedQueued = bumpRepeat(queued, toast)
  if (bumpedQueued) return { visible, queued: bumpedQueued }
  if (visible.length < MAX_VISIBLE_TOASTS) return { visible: [...visible, toast], queued }
  return { visible, queued: [...queued, toast].slice(-MAX_QUEUED_TOASTS) }
}

/** Closes every toast, visible and waiting. */
export function clearToasts(): ToastStackState {
  return emptyToastStack
}

export function showCloseAll(state: ToastStackState): boolean {
  return state.queued.length > 0 || state.visible.length >= CLOSE_ALL_MIN_VISIBLE
}

// releaseGroup lets a group's held toast close delayMs after it is shown (or
// from now, when it already is).
export function releaseGroup(state: ToastStackState, group: string, delayMs: number): ToastStackState {
  const release = (list: StackedToast[]) => list.map((t) => (t.group === group && t.held ? { ...t, held: false, durationMs: delayMs } : t))
  return { visible: release(state.visible), queued: release(state.queued) }
}

export function removeToast(state: ToastStackState, key: number): ToastStackState {
  const visible = state.visible.filter((t) => t.key !== key)
  if (visible.length === state.visible.length) return { visible, queued: state.queued.filter((t) => t.key !== key) }
  const free = MAX_VISIBLE_TOASTS - visible.length
  return { visible: [...visible, ...state.queued.slice(0, free)], queued: state.queued.slice(free) }
}

// shouldHoldIndexToast holds an indexing toast open while its project still
// has work queued. drainGen guards the race where the drain message beats a
// toast flushed before it: such a toast carries an older generation.
export function shouldHoldIndexToast(pending: number, drainGen: number, lastDrainGen: number | undefined): boolean {
  return pending > 0 && drainGen >= (lastDrainGen ?? 0)
}
