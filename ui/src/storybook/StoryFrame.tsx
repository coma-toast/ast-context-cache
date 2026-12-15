import type { ReactNode } from 'react'

export function StoryFrame({ children, minHeight = 400 }: { children: ReactNode; minHeight?: number | string }) {
  return (
    <div
      className="story-frame"
      data-testid="story-frame"
      style={{ width: 1280, minHeight, background: '#0d1117', padding: 16, boxSizing: 'border-box' }}
    >
      {children}
    </div>
  )
}
