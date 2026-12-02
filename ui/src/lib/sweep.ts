import type { RetentionCandidate, RetentionSweepScope } from '../api/types'

/** Section id: the nav chip links to #settings-sweep. */
export const SWEEP_SECTION_ID = 'sweep'

/** How often the sweep card asks whether a running sweep has finished. */
export const SWEEP_POLL_MS = 1500

/**
 * Fired on window when dormancy settings are saved or a sweep started here finishes, so the
 * Dormancy sweep and Dormant projects cards reload each other without waiting for a page refresh.
 */
export const RETENTION_CHANGED_EVENT = 'astcache:retention-changed'

export const announceRetentionChanged = () => window.dispatchEvent(new Event(RETENTION_CHANGED_EVENT))

/** The scope the two checkboxes stand for, or null when neither is ticked. */
export const sweepScope = (projects: boolean, spaces: boolean): RetentionSweepScope | null =>
  projects && spaces ? 'all' : projects ? 'projects' : spaces ? 'spaces' : null

interface CandidateGroup {
  label: string
  candidates: RetentionCandidate[]
}

/** Standalone projects first, then one group per space, in path order. */
export const groupCandidates = (candidates: RetentionCandidate[]): CandidateGroup[] => {
  const standalone = candidates.filter((c) => !c.space)
  const bySpace = new Map<string, RetentionCandidate[]>()
  for (const c of candidates) {
    if (c.space) bySpace.set(c.space, [...(bySpace.get(c.space) ?? []), c])
  }
  const groups: CandidateGroup[] = []
  if (standalone.length > 0) groups.push({ label: 'Projects', candidates: standalone })
  for (const space of [...bySpace.keys()].sort()) groups.push({ label: `Space ${space}`, candidates: bySpace.get(space)! })
  return groups
}
