/** Tabs that were removed, and the tab that took over their content. */
const LEGACY_TABS: Record<string, string> = {
  // The Activity graph moved onto the Analytics page.
  activity: 'analytics',
}

/** The tab an old `?tab=` value now points to, or the value unchanged. */
export function resolveLegacyTab(raw: string | null): string | null {
  return isLegacyTab(raw) ? LEGACY_TABS[raw as string] : raw
}

export function isLegacyTab(raw: string | null): boolean {
  return raw != null && Object.hasOwn(LEGACY_TABS, raw)
}
