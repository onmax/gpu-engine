// examples/browser-demo (SPEC.md section 12): the page's logic, run in Node on the CPU backend. Its inputs are dev
// inputs only, its tolerances are the examples' parity tolerances, and its decoded results come from each example's
// built package, the same as its source entry returns. `pnpm test:gpu` runs it on both backends
// (test/gpu/browser-demo.test.ts).

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { runDemo } from '../../examples/browser-demo/src/demo.ts'
import type { ShippedEntry } from '../../examples/browser-demo/src/demo.ts'
import { retrieveInputs, tagInputs } from '../../examples/browser-demo/src/inputs.ts'
import * as retrieveEntry from '../../examples/retrieve/src/index.ts'
import * as tagEntry from '../../examples/tag/src/index.ts'
import { moduleImports } from '../../src/harness/module-imports.ts'
import { builtExamples, failsAfter } from '../helpers/built-examples.ts'

const repo = join(import.meta.dirname, '../..')

/** `entry`, counting the inputs its loaded models run. */
function counted(entry: ShippedEntry, runs: string[]): ShippedEntry {
  return {
    async load(options) {
      const model = await entry.load(options)
      return {
        run: (text) => (runs.push(text), model.run(text)),
        inspect: () => model.inspect(),
        destroy: () => model.destroy(),
      }
    },
  }
}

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

  it('the page runs the built packages, which resolve to the dist/index.mjs that `gpu-engine build` writes', () => {
    const page = readFileSync(join(repo, 'examples/browser-demo/src/page.ts'), 'utf8')
    const specifiers = moduleImports(page).map((found) => found.specifier)
    expect(specifiers).toEqual(expect.arrayContaining(['unit-phrases', 'command-lookup']))
    for (const [name, example] of [
      ['unit-phrases', 'tag'],
      ['command-lookup', 'retrieve'],
    ] as const) {
      const manifest: unknown = JSON.parse(readFileSync(join(repo, 'examples', example, 'package.json'), 'utf8'))
      expect(manifest).toMatchObject({ name, exports: { '.': { import: './dist/index.mjs' } } })
    }
  })

  it('decodes through the built packages on the CPU without WebGPU, and fails the WebGPU side', async () => {
    const built = await builtExamples()
    const runs: string[] = []
    const result = await runDemo({
      entries: { tag: counted(built.tag, runs), retrieve: counted(built.retrieve, runs) },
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
      expect(model?.timings.cpu?.failed).toBe(0)
      expect(model?.reasons.webgpu).toBeNull()
      // The built package decodes every compared input and every timed run.
      expect(runs.filter((input) => set.inputs.includes(input))).toHaveLength(set.inputs.length * 2)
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

  it('a timed run that returns an error is counted as failed, not timed, and named in the errors', async () => {
    const built = await builtExamples()
    const inputs = tagInputs.inputs.length
    const result = await runDemo({
      // The compared pass and the first timed round decode; the second timed round returns an error on every input.
      entries: { tag: failsAfter(built.tag, 'cpu', inputs * 2), retrieve: built.retrieve },
      gpu: undefined,
      userAgent: 'node',
      now: () => performance.now(),
      clock: 'performance.now',
      rounds: 2,
    })
    expect(JSON.parse(JSON.stringify(result))).toEqual(result)
    const [tag, retrieve] = result.models
    expect(tag?.errors).toEqual([
      'webgpu: not run, no WebGPU adapter',
      'cpu: timed run: RUN_GPU_FAILED: the device was lost',
    ])
    expect(tag?.timings.cpu).toMatchObject({ runs: inputs, failed: inputs })
    expect(tag?.rows.every((row) => row.cpu !== null)).toBe(true)
    expect(retrieve?.errors).toEqual(['webgpu: not run, no WebGPU adapter'])
    expect(retrieve?.timings.cpu).toMatchObject({ runs: retrieveInputs.inputs.length * 2, failed: 0 })
  })
})
