/** One Settings card: its id is the `#settings-<id>` anchor and the key it reports unsaved edits under. */
export interface SettingsSectionRef {
  id: string
  label: string
}

/** One Settings tab and the cards on it, in display order. */
export interface SettingsGroup {
  id: string
  label: string
  sections: SettingsSectionRef[]
}

/** The Settings tabs. Every card id appears in exactly one tab. */
export const SETTINGS_GROUPS: SettingsGroup[] = [
  {
    id: 'general',
    label: 'General',
    sections: [
      { id: 'general', label: 'General' },
      { id: 'updates', label: 'Updates' },
      { id: 'features', label: 'Features' },
      { id: 'engine', label: 'Dragonfly Engine' },
      { id: 'mcp', label: 'MCP tier' },
    ],
  },
  {
    id: 'storage',
    label: 'Storage',
    sections: [
      { id: 'storage', label: 'Storage' },
      { id: 'retention', label: 'Retention' },
      { id: 'host-disks', label: 'Host disks' },
    ],
  },
  {
    id: 'embedding',
    label: 'Embedding',
    sections: [
      { id: 'embedding', label: 'Embedder 1' },
      { id: 'embedder-2', label: 'Embedder 2' },
      { id: 'performance', label: 'Performance' },
      { id: 'embed-queue', label: 'Embed queue' },
    ],
  },
  {
    id: 'projects',
    label: 'Projects',
    sections: [
      { id: 'sweep', label: 'Dormancy sweep' },
      { id: 'projects', label: 'Projects' },
      { id: 'dormant', label: 'Dormant projects' },
      { id: 'removals', label: 'Index removals' },
      { id: 'watcher', label: 'Watcher' },
    ],
  },
  {
    id: 'context',
    label: 'Context',
    sections: [
      { id: 'virtual', label: 'Virtual context' },
      { id: 'handoff', label: 'Handoff' },
    ],
  },
  {
    id: 'access',
    label: 'Access',
    sections: [
      { id: 'agents', label: 'Agent integration' },
      { id: 'network', label: 'Network access' },
    ],
  },
]

export const DEFAULT_SETTINGS_GROUP = SETTINGS_GROUPS[0].id

/** Query parameter that holds the open Settings tab. */
export const SETTINGS_GROUP_PARAM = 'group'

const HASH_PREFIX = '#settings-'

const isGroup = (id: string | null | undefined): id is string => !!id && SETTINGS_GROUPS.some((g) => g.id === id)

/** The tab a card lives on, or undefined for an unknown card id. */
export const groupForSection = (sectionId: string): string | undefined =>
  SETTINGS_GROUPS.find((g) => g.sections.some((s) => s.id === sectionId))?.id

/**
 * The tab and card a URL points at. An old `#settings-<card>` link wins over the tab parameter, so
 * links made before the page had tabs still open the right tab and scroll to the card.
 */
export const settingsTargetFromUrl = (search: string, hash: string): { group: string; section?: string } => {
  if (hash.startsWith(HASH_PREFIX)) {
    const section = hash.slice(HASH_PREFIX.length)
    const group = groupForSection(section)
    if (group) return { group, section }
  }
  const param = new URLSearchParams(search).get(SETTINGS_GROUP_PARAM)
  return { group: isGroup(param) ? param : DEFAULT_SETTINGS_GROUP }
}

/**
 * The URL for a Settings tab: the default tab has no parameter. `keepHash` keeps a card anchor
 * that belongs to the tab; a tab switch drops it.
 */
export const settingsUrlForGroup = (group: string, loc: { pathname: string; search: string; hash: string }, keepHash: boolean): string => {
  const params = new URLSearchParams(loc.search)
  if (group === DEFAULT_SETTINGS_GROUP) params.delete(SETTINGS_GROUP_PARAM)
  else params.set(SETTINGS_GROUP_PARAM, group)
  const qs = params.toString()
  return `${loc.pathname}${qs ? `?${qs}` : ''}${keepHash ? loc.hash : ''}`
}

/** Whether any card on the tab has unsaved edits. */
export const groupDirty = (group: SettingsGroup, dirtySections: Record<string, boolean>): boolean =>
  group.sections.some((s) => !!dirtySections[s.id])
