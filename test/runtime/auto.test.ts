import { describe, expect, it } from 'vite-plus/test'
import { AUTO_WEBGPU_MIN_MACS, chooseBackend } from '../../src/runtime/auto.ts'

describe('chooseBackend with an injected threshold', () => {
  it('picks the CPU below the threshold and names the rule and the numbers', () => {
    expect(chooseBackend(200, 4, 1_000)).toEqual({
      backend: 'cpu',
      reason:
        'auto chose cpu by the rule "below the WebGPU threshold": 200 multiply-adds per token * 4 tokens = 800 < AUTO_WEBGPU_MIN_MACS = 1000',
    })
  })

  it('picks WebGPU at the threshold', () => {
    expect(chooseBackend(200, 5, 1_000)).toEqual({
      backend: 'webgpu',
      reason:
        'auto chose webgpu by the rule "at or above the WebGPU threshold": 200 multiply-adds per token * 5 tokens = 1000 >= AUTO_WEBGPU_MIN_MACS = 1000',
    })
  })

  it('picks the CPU for an empty input whatever the threshold', () => {
    expect(chooseBackend(200, 0, 1).backend).toBe('cpu')
  })

  it('has a positive placeholder threshold', () => {
    expect(AUTO_WEBGPU_MIN_MACS).toBeGreaterThan(0)
  })
})
