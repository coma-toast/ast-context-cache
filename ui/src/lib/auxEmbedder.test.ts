import { describe, expect, it } from 'vitest'
import { auxCatchupStatus } from './auxEmbedder'

describe('auxCatchupStatus', () => {
  it('returns null for servers that do not report the aux location', () => {
    expect(auxCatchupStatus({ EmbedAuxBackend: 'onnx' })).toBeNull()
  })

  it('says nothing runs locally with zero local workers', () => {
    const s = auxCatchupStatus({ EmbedAuxLocal: true, EmbedAuxDevice: 'Neural Engine', EmbedAuxWorkers: 0 })
    expect(s?.label).toBe('off · nothing runs locally')
    expect(s?.runningLocally).toBe(false)
  })

  it('flags local catch-up with the loaded device', () => {
    const s = auxCatchupStatus({
      EmbedAuxLocal: true,
      EmbedAuxDevice: 'Neural Engine',
      EmbedAuxLoaded: true,
      EmbedAuxLoadedDevice: 'CPU',
      EmbedAuxWorkers: 2,
      EmbedAuxActive: 1,
    })
    expect(s?.label).toBe('running locally · CPU · 1 active')
    expect(s?.tone).toBe('warning')
    expect(s?.runningLocally).toBe(true)
  })

  it('shows a local model that is still loading', () => {
    const s = auxCatchupStatus({ EmbedAuxLocal: true, EmbedAuxDevice: 'Neural Engine', EmbedAuxLoading: true, EmbedAuxWorkers: 1, EmbedAuxActive: 1 })
    expect(s?.label).toBe('loading model · Neural Engine')
    expect(s?.runningLocally).toBe(true)
  })

  it('reports a remote backend as not local', () => {
    const s = auxCatchupStatus({ EmbedAuxLocal: false, EmbedAuxDevice: 'remote (openai)', EmbedAuxBackend: 'openai', EmbedAuxWorkers: 3 })
    expect(s?.label).toBe('idle · remote (openai)')
    expect(s?.runningLocally).toBe(false)
  })

  it('reports aux sharing the primary embedder', () => {
    const s = auxCatchupStatus({ EmbedAuxLocal: false, EmbedAuxDevice: 'remote (openai)', EmbedAuxBackend: 'openai', EmbedAuxSharesPrimary: true })
    expect(s?.label).toBe('uses primary · openai')
  })
})
