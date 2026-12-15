// The instance name arrives with the first settings or health response. Remembering the last
// one lets the tab title show it from the first paint instead of flipping during load.
const KEY = 'ast-dashboard-instance-name'
const BASE_TITLE = 'AST Context Cache'

export function titleFor(instanceName: string): string {
  return instanceName ? `${instanceName} · ${BASE_TITLE}` : BASE_TITLE
}

export function readCachedInstanceName(): string {
  try {
    return window.localStorage.getItem(KEY) ?? ''
  } catch {
    return ''
  }
}

export function cacheInstanceName(name: string) {
  try {
    if (name) window.localStorage.setItem(KEY, name)
    else window.localStorage.removeItem(KEY)
  } catch {
    // storage unavailable: the title falls back to the plain name until data loads
  }
}

/** Sets the tab title from the remembered name before the app renders. */
export function applyCachedTitle() {
  if (typeof document === 'undefined') return
  document.title = titleFor(readCachedInstanceName())
}
