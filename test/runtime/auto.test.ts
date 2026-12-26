import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS, chooseBackend } from '../../src/runtime/auto.ts'

interface Measurement {
  readonly chosen: number
  readonly crossover: number
  readonly margin: number
  readonly rows: readonly { readonly macs: number; readonly cpuMs: number }[]
}

function measurement(file: string): Measurement {
  return JSON.parse(readFileSync(new URL(`../../docs/measurements/${file}`, import.meta.url), 'utf8'))
}

const threshold = { name: 'AUTO_WEBGPU_MIN_MACS', macs: 1_000 }

describe('chooseBackend with an injected threshold', () => {
  it('picks the CPU below the threshold and names the rule and the numbers', () => {
    expect(chooseBackend(200, 4, threshold)).toEqual({
      backend: 'cpu',
      reason:
        'auto chose cpu by the rule "below the WebGPU threshold": 200 multiply-adds per token * 4 tokens = 800 < AUTO_WEBGPU_MIN_MACS = 1000',
    })
  })

  it('picks WebGPU at the threshold', () => {
    expect(chooseBackend(200, 5, threshold)).toEqual({
      backend: 'webgpu',
      reason:
        'auto chose webgpu by the rule "at or above the WebGPU threshold": 200 multiply-adds per token * 5 tokens = 1000 >= AUTO_WEBGPU_MIN_MACS = 1000',
    })
  })

  it('picks the CPU for an empty input whatever the threshold', () => {
    expect(chooseBackend(200, 0, { ...threshold, macs: 1 }).backend).toBe('cpu')
  })

  it('uses the threshold recorded in docs/measurements/auto-threshold.json', () => {
    expect(measurement('auto-threshold.json')).toMatchObject({
      chosen: AUTO_WEBGPU_MIN_MACS,
      adapterKind: 'software adapter (llvmpipe)',
    })
  })

  it('uses the hardware threshold recorded in docs/measurements/auto-threshold-hardware.json, at least 4 times its crossover', () => {
    const measured = measurement('auto-threshold-hardware.json')
    expect(measured).toMatchObject({ chosen: AUTO_WEBGPU_HARDWARE_MIN_MACS, adapterKind: 'hardware adapter' })
    const { crossover, margin } = measured
    expect(margin).toBeCloseTo(AUTO_WEBGPU_HARDWARE_MIN_MACS / crossover, 1)
    expect(AUTO_WEBGPU_HARDWARE_MIN_MACS).toBeGreaterThanOrEqual(4 * crossover)
  })

  it('records a CPU that makes the whole pass: its time grows with the multiply-adds', () => {
    const { rows } = measurement('auto-threshold-hardware.json')
    const perMac = rows.filter(({ macs }) => macs >= 3_000_000).map(({ macs, cpuMs }) => cpuMs / macs)
    // A run that reuses the one before it costs almost nothing at any length.
    expect(Math.max(...perMac)).toBeLessThan(3 * Math.min(...perMac))
  })

  it('keeps the hardware threshold at or below the software one, which rule 2 relies on', () => {
    expect(AUTO_WEBGPU_HARDWARE_MIN_MACS).toBeLessThanOrEqual(AUTO_WEBGPU_MIN_MACS)
  })
})
