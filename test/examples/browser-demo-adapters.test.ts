// The adapter lines examples/browser-demo shows (SPEC.md section 12): the adapter every WebGPU device ran on, each
// adapter when they differ, each model's adapters, and a result recorded before the page named them.
// test/gpu/browser-demo-adapters.test.ts checks the adapters a real run reports.

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { adapterText, modelAdapterText } from '../../examples/browser-demo/src/demo.ts'
import type { AdapterReport } from '../../examples/browser-demo/src/demo.ts'

function adapter(description: string): AdapterReport {
  return {
    name: `test software ${description}`,
    vendor: 'test',
    architecture: 'software',
    device: '',
    description,
    fallback: null,
  }
}

const one = adapter('llvmpipe request 2')
const two = adapter('llvmpipe request 3')

describe('the adapter the browser demo shows', () => {
  it('is the adapter every device ran on, or each adapter when they differ, or none', () => {
    expect(adapterText({ adapter: one, adapters: [one] })).toBe(one.name)
    expect(adapterText({ adapter: null, adapters: [one, two] })).toBe(`differs per device: ${one.name}; ${two.name}`)
    expect(adapterText({ adapter: null, adapters: [] })).toBe('none')
  })

  it("names each model's two devices, and nothing for a model that ran no WebGPU", () => {
    expect(modelAdapterText({ adapters: { shipped: one, logits: two } })).toBe(
      `WebGPU adapters: the built package (decoded results and timings) on ${one.name}; ` +
        `the logits and head output on ${two.name}.`,
    )
    expect(modelAdapterText({ adapters: null })).toBeUndefined()
  })

  it('reads a result recorded before the page named the adapter of each device', () => {
    const recorded: unknown = JSON.parse(
      readFileSync(join(import.meta.dirname, '../../docs/measurements/real-gpu-2026-11-22.json'), 'utf8'),
    )
    const runs: unknown = typeof recorded === 'object' && recorded !== null ? Reflect.get(recorded, 'runs') : undefined
    const shown = (Array.isArray(runs) ? runs : []).map((run) => {
      const page = Reflect.get(run, 'page')
      expect(page).not.toHaveProperty('adapters')
      for (const model of page.models) expect(modelAdapterText(model)).toBeUndefined()
      return [page.adapter?.name ?? 'none', adapterText(page)]
    })
    expect(shown.length).toBeGreaterThan(0)
    for (const [recordedName, text] of shown) expect(text).toBe(recordedName)
    expect(shown.map(([name]) => name)).toEqual(expect.arrayContaining(['apple metal-3', 'none']))
  })
})
