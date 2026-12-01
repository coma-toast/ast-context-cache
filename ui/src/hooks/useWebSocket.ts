import { useEffect, useRef } from 'react'

const panelToQuery: Record<string, string[]> = {
  'health-bar': ['health'],
  stats: ['stats', 'weeklyDigest', 'featureCoverage', 'contextSessions'],
  'index-health': ['indexHealth'],
  memory: ['memory', 'contextSessions'],
  kb: ['kb'],
  recent: ['recent'],
  'symbol-chart': ['symbolKinds'],
  'language-chart': ['languageStats'],
  'tool-chart': ['tools'],
  'import-chart': ['topImports'],
  settings: ['settings'],
  handoffs: ['handoffTrees'],
}

export function useWebSocket(
  onRefresh: (panels: string[]) => void,
  onToast?: (data: Record<string, string>) => void,
  onIndexDrained?: (data: Record<string, string>) => void,
) {
  const onRefreshRef = useRef(onRefresh)
  const onToastRef = useRef(onToast)
  const onIndexDrainedRef = useRef(onIndexDrained)
  onRefreshRef.current = onRefresh
  onToastRef.current = onToast
  onIndexDrainedRef.current = onIndexDrained

  useEffect(() => {
    // Closing on unmount must not schedule a reconnect, or every remount leaves an extra
    // socket delivering each refresh a second time.
    let closed = false
    let ws: WebSocket | null = null
    let retry: ReturnType<typeof setTimeout> | undefined
    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
      ws = new WebSocket(`${proto}//${location.host}/ws`)
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data)
          if (msg.type === 'refresh' && msg.data?.panels) {
            onRefreshRef.current(msg.data.panels as string[])
          } else if (msg.type === 'toast' && msg.data) {
            onToastRef.current?.(msg.data as Record<string, string>)
          } else if (msg.type === 'index-drained' && msg.data) {
            onIndexDrainedRef.current?.(msg.data as Record<string, string>)
          }
        } catch {
          /* ignore */
        }
      }
      ws.onclose = () => {
        if (!closed) retry = setTimeout(connect, 3000)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      ws?.close()
    }
  }, [])
}

export function panelsToKeys(panels: string[]): string[] {
  const keys = new Set<string>()
  for (const p of panels) {
    for (const k of panelToQuery[p] || []) keys.add(k)
  }
  return [...keys]
}

export { panelToQuery }
