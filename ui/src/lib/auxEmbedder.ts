import type { IndexHealth, SettingsData } from '../api/types'

/**
 * Whether Settings hides the aux embedder controls: the aux backend is onnx and ONNX Runtime
 * can't load. Older servers don't send AuxAvailable, so only an explicit false hides them.
 */
export const auxUnavailable = (data: Pick<SettingsData, 'AuxAvailable'>) => data.AuxAvailable === false

export type AuxCatchupTone = 'default' | 'info' | 'warning'

export interface AuxCatchupStatus {
  /** Short chip text, e.g. "running locally · Neural Engine". */
  label: string
  /** Longer hover text. */
  detail: string
  tone: AuxCatchupTone
  /** True while catch-up jobs are embedding on this machine. */
  runningLocally: boolean
}

type AuxFields = Pick<
  IndexHealth,
  | 'EmbedAuxBackend'
  | 'EmbedAuxModel'
  | 'EmbedAuxWorkers'
  | 'EmbedAuxActive'
  | 'EmbedAuxLocal'
  | 'EmbedAuxDevice'
  | 'EmbedAuxLoaded'
  | 'EmbedAuxLoading'
  | 'EmbedAuxLoadedDevice'
  | 'EmbedAuxSharesPrimary'
>

/**
 * Where catch-up (aux) embedding runs and what it is doing right now, for the Overview.
 * Returns null for older servers that don't report the aux location.
 */
export function auxCatchupStatus(h: AuxFields): AuxCatchupStatus | null {
  if (h.EmbedAuxLocal == null && h.EmbedAuxDevice == null) return null
  const backend = h.EmbedAuxBackend || 'onnx'
  const workers = h.EmbedAuxWorkers ?? 0
  const active = h.EmbedAuxActive ?? 0
  const device = h.EmbedAuxLoadedDevice || h.EmbedAuxDevice || backend
  const model = h.EmbedAuxModel ? ` (${h.EmbedAuxModel})` : ''
  if (h.EmbedAuxSharesPrimary) {
    return {
      label: `uses primary · ${backend}`,
      detail: `Aux backend matches the primary backend, so catch-up runs on the primary embedder${model}.`,
      tone: 'default',
      runningLocally: false,
    }
  }
  if (h.EmbedAuxLocal) {
    if (h.EmbedAuxLoading) {
      return {
        label: `loading model · ${device}`,
        detail: `Opening the local ONNX model on ${device} for catch-up. A first CoreML compile takes a few minutes; later loads use the cache.`,
        tone: 'warning',
        runningLocally: true,
      }
    }
    if (active > 0) {
      return {
        label: `running locally · ${device} · ${active} active`,
        detail: `Catch-up is embedding on this machine with the local ONNX model on ${device}.`,
        tone: 'warning',
        runningLocally: true,
      }
    }
    if (workers === 0) {
      return {
        label: 'off · nothing runs locally',
        detail: `0 aux workers: the local model${model} is ${h.EmbedAuxLoaded ? 'still loaded until the idle timeout' : 'not loaded'}. Device when on: ${device}.`,
        tone: 'default',
        runningLocally: false,
      }
    }
    return {
      label: `idle · local ${device}${h.EmbedAuxLoaded ? ' · loaded' : ''}`,
      detail: `${workers} aux worker${workers === 1 ? '' : 's'} waiting. The local model loads on the first catch-up job and unloads after the idle timeout.`,
      tone: 'info',
      runningLocally: false,
    }
  }
  if (active > 0) {
    return { label: `${active} active · ${device}`, detail: `Catch-up is embedding remotely via ${backend}${model}.`, tone: 'info', runningLocally: false }
  }
  return {
    label: workers === 0 ? `off · ${device}` : `idle · ${device}`,
    detail: `Catch-up uses ${backend}${model}; nothing runs on this machine.`,
    tone: 'default',
    runningLocally: false,
  }
}
