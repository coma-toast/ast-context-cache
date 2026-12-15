import { ThemeProvider } from '@mui/material/styles'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { dashboardTheme } from '../theme'
import { DragonflyLogo, DragonflySidebarHeader } from './DragonflyBrand'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let container: HTMLDivElement
let root: Root

beforeEach(() => {
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

describe('DragonflyBrand', () => {
  it('renders the DragonflyLogo SVG with accessible label', () => {
    act(() => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflyLogo size={40} />
        </ThemeProvider>,
      )
    })
    const svg = container.querySelector('svg[aria-label="Dragonfly logo"]')
    expect(svg).not.toBeNull()
    expect(svg?.getAttribute('width')).toBe('40')
    expect(svg?.getAttribute('height')).toBe('40')
  })

  it('renders DragonflySidebarHeader with and without instanceName', () => {
    act(() => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflySidebarHeader instanceName="MBP" />
        </ThemeProvider>,
      )
    })
    expect(container.querySelector('svg[aria-label="Dragonfly logo"]')).not.toBeNull()
    expect(container.textContent).toContain('Dragonfly')
    expect(container.textContent).toContain('Operator dashboard')
    expect(container.textContent).toContain('MBP')

    act(() => {
      root.render(
        <ThemeProvider theme={dashboardTheme}>
          <DragonflySidebarHeader instanceName="" />
        </ThemeProvider>,
      )
    })
    expect(container.textContent).toContain('Dragonfly')
    expect(container.textContent).toContain('Operator dashboard')
    expect(container.querySelector('.MuiChip-root')).toBeNull()
  })
})
