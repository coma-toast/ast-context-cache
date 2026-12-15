import { describe, expect, it } from 'vitest'

import { titleFor } from './instanceName'

describe('titleFor', () => {
  it('returns Dragonfly when instance name is empty', () => {
    expect(titleFor('')).toBe('Dragonfly')
  })

  it('prefixes the instance name before Dragonfly', () => {
    expect(titleFor('MBP')).toBe('MBP · Dragonfly')
  })
})
