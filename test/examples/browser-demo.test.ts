// examples/browser-demo (SPEC.md section 12): the page's logic, run in Node on the CPU backend. Its inputs are dev
// inputs only, its tolerances are the examples' parity tolerances, and its CPU results are what each example's shipped
// entry returns. `pnpm test:gpu` runs it on both backends (test/gpu/browser-demo.test.ts).

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { runDemo } from '../../examples/browser-demo/src/demo.ts'
import { retrieveInputs, tagInputs } from '../../examples/browser-demo/src/inputs.ts'
import * as retrieveEntry from '../../examples/retrieve/src/index.ts'
import * as tagEntry from '../../examples/tag/src/index.ts'

const repo = join(import.meta.dirname, '../..')

function devInputs(example: string): Set<string> {
  const text = readFileSync(join(repo, example, 'data/dev/main.jsonl'), 'utf8')
  return new Set(
    text
      .split('\n')
      .filter((line) => line.trim() !== '')
      .map((line): unknown => JSON.parse(line))
      .map((row) => (typeof row === 'object' && row !== null ? Reflect.get(row, 'input') : undefined)),
  )
}

describe('the browser demo', () => {
  it.each([tagInputs, retrieveInputs])(
    '$example: every input is a dev input, and the tolerance is the parity tolerance',
    (set) => {
      const dev = devInputs(set.example)
      expect(set.inputs.length).toBe(20)
      expect(new Set(set.inputs).size).toBe(set.inputs.length)
      for (const input of set.inputs) expect(dev.has(input), input).toBe(true)
      const parity: unknown = JSON.parse(readFileSync(join(repo, set.example, 'parity.json'), 'utf8'))
      expect(set.tolerance).toBe(typeof parity === 'object' && parity !== null ? Reflect.get(parity, 'tolerance') : 0)
    },
  )

  it('runs both models on the CPU without WebGPU, as the shipped entries do, and fails the WebGPU side', async () => {
    const result = await runDemo({
      gpu: undefined,
      userAgent: 'node',
      now: () => performance.now(),
      clock: 'performance.now',
      rounds: 1,
    })
    expect(JSON.parse(JSON.stringify(result))).toEqual(result)
    expect(result.webgpu).toBe('no WebGPU entry point (navigator.gpu is missing)')
    expect(result.adapter).toBeNull()
    expect(result.pass).toBe(false)
    expect(result.models.map((model) => model.example)).toEqual(['examples/tag', 'examples/retrieve'])
    for (const [model, set, entry] of [
      [result.models[0], tagInputs, tagEntry],
      [result.models[1], retrieveInputs, retrieveEntry],
    ] as const) {
      expect(model?.pass).toBe(false)
      expect(model?.errors).toEqual(['webgpu: not run, no WebGPU adapter'])
      expect(model?.timings.webgpu).toBeNull()
      expect(model?.timings.cpu?.runs).toBe(set.inputs.length)
      const shipped = await entry.load({ backend: 'cpu' })
      for (const [index, input] of set.inputs.entries()) {
        const [error, decoded] = await shipped.run(input)
        expect(error).toBeUndefined()
        expect(model?.rows[index]?.input).toBe(input)
        expect(model?.rows[index]?.cpu).toEqual(decoded)
        expect(model?.rows[index]?.webgpu).toBeNull()
      }
      await shipped.destroy()
    }
  })
})
