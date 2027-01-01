// Batches of overlapping runs (SPEC.md section 9, WebGPU pipeline): every run of a batch gets the bits it gets alone,
// whatever shares the batch. Submits are counted, so a test that never batched fails.

import { create } from 'webgpu'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { poolLinearWgsl } from '../../src/heads/pooled.ts'
import { loadModel } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { createProgram } from '../../src/runtime/program.ts'
import type { Model, ModelDefinition } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

const rig = await gpuRig()
const gpu = create([])
const words = ['how', 'many', 'feet', 'in', 'miles', 'kg', 'to', 'pounds', 'Litre', '12', '?', 'naïve']
const textOf = (n: number, seed = 0) =>
  Array.from({ length: n }, (_, t) => words[(t * (1 + (seed % 5)) + seed) % words.length]).join(' ')
const bits = (values: Float32Array) => [...new Uint32Array(values.buffer, values.byteOffset, values.length)]

const max = 64
const base = {
  input: { kind: 'tokens', max, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }] },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 100_000, macsPerToken: 100_000 },
} as const
const table = Array.from({ length: 70 }, (_, r) => ({ id: `row ${r}`, text: textOf(1 + (r % 9), r) }))
const definitions: readonly [string, ModelDefinition, typeof table?][] = [
  [
    'tag, stacked layers',
    defineModel({
      ...base,
      name: 'batch-tag',
      net: [
        { kind: 'embed', size: 24 },
        { kind: 'conv', taps: 5 },
        { kind: 'biScan', size: 16 },
        { kind: 'conv', taps: 3 },
        { kind: 'biScan', size: 9 },
        { kind: 'dense', size: 24, activation: 'tanh' },
        { kind: 'dense', size: 7, activation: 'relu' },
      ],
      head: { kind: 'tag', labels: ['a', 'b', 'c'] },
    }),
  ],
  [
    'tag right after embed',
    defineModel({
      ...base,
      name: 'batch-short',
      net: [{ kind: 'embed', size: 5 }],
      head: { kind: 'tag', labels: ['a', 'b'] },
    }),
  ],
  [
    'pooled labels',
    defineModel({
      ...base,
      name: 'batch-pooled',
      net: [
        { kind: 'embed', size: 70 },
        { kind: 'conv', taps: 5 },
        { kind: 'biScan', size: 12 },
      ],
      head: { kind: 'pooled', labels: ['a', 'b', 'c'] },
    }),
  ],
  [
    'pooled values',
    defineModel({
      ...base,
      name: 'batch-values',
      net: [
        { kind: 'embed', size: 16 },
        { kind: 'dense', size: 80, activation: 'tanh' },
      ],
      head: { kind: 'pooled', outputs: 66 },
    }),
  ],
  [
    'pooled labels of one token',
    defineModel({
      ...base,
      name: 'batch-one-token',
      input: { ...base.input, max: 1 },
      net: [{ kind: 'embed', size: 70 }],
      head: { kind: 'pooled', labels: ['a', 'b', 'c'] },
    }),
  ],
  [
    'retrieve',
    defineModel({
      ...base,
      name: 'batch-retrieve',
      net: [
        { kind: 'embed', size: 16 },
        { kind: 'dense', size: 16, activation: 'tanh' },
      ],
      head: { kind: 'retrieve', size: 24 },
    }),
    table,
  ],
]

async function openDevice(): Promise<GPUDevice> {
  const adapter = await gpu.requestAdapter()
  if (!adapter) throw new Error('no adapter')
  return adapter.requestDevice()
}

async function logits(model: Model, text: string): Promise<number[]> {
  const [error, raw] = await runLogits(model, text)
  if (error) throw new Error(`${error.code}: ${error.message}`)
  return bits(raw.logits)
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe.skipIf(!rig)(`batches of overlapping runs, ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each(definitions)('%s: gives any mix of runs the bits of the runs alone', async (_name, definition, rows) => {
    const { bytes } = seededWeights(definition, 5)
    const device = await openDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device, ...(rows && { table: rows }) })
    const mixes = {
      'one length': Array.from({ length: 150 }, (_, k) => textOf(16, k)),
      'one token': Array.from({ length: 150 }, (_, k) => textOf(1, k)),
      'every length, empty and past the limit': Array.from({ length: 200 }, (_, k) => textOf((k * 7) % (max + 4), k)),
      'the longest': Array.from({ length: 70 }, (_, k) => textOf(max, k)),
      'a few long ones': Array.from({ length: 100 }, (_, k) => textOf(k % 10 === 3 ? max : 5, k)),
      two: [textOf(3), textOf(9)],
      three: [textOf(3), textOf(9), textOf(9, 1)],
    }
    const alone = new Map<string, number[]>()
    for (const text of new Set(Object.values(mixes).flat())) alone.set(text, await logits(model, text))
    const submits = vi.spyOn(device.queue, 'submit')
    for (const [name, texts] of Object.entries(mixes)) {
      submits.mockClear()
      const together = await Promise.all(texts.map((text) => logits(model, text)))
      if (texts.length > 2) expect(submits.mock.calls.length, name).toBeLessThan(texts.length)
      for (const [k, got] of together.entries()) expect(got, `${name}, run ${k}`).toEqual(alone.get(texts[k] ?? ''))
    }
    // One run after another still takes one submit each.
    submits.mockClear()
    for (let k = 0; k < 3; k++) expect(await logits(model, textOf(16, k))).toEqual(alone.get(textOf(16, k)))
    expect(submits).toHaveBeenCalledTimes(3)
    await model.destroy()
    device.destroy()
  })

  it.each(definitions)('%s: gives batches that outgrow the buffers the bits of the runs alone', async (...args) => {
    const [, definition, rows] = args
    const device = await openDevice()
    const options = { backend: 'webgpu', device, ...(rows && { table: rows }) } as const
    const model = await loadModel(seededWeights(definition, 5).bytes, options)
    const bursts = [3, 20, 120, 400].map((count) => Array.from({ length: count }, (_, k) => textOf(1 + (k % max), k)))
    const alone = new Map<string, number[]>()
    for (const text of new Set(bursts.flat())) alone.set(text, await logits(model, text))
    // Each burst starts while the batches of the ones before it are in flight.
    const runs: Promise<number[]>[] = []
    for (const texts of bursts) {
      runs.push(...texts.map((text) => logits(model, text)))
      await Promise.resolve()
      await Promise.resolve()
    }
    for (const [k, got] of (await Promise.all(runs)).entries()) {
      expect(got, `run ${k}`).toEqual(alone.get(bursts.flat()[k] ?? ''))
    }
    // Retrying failed batches individually would also give the right logits, but disable later batching.
    const submits = vi.spyOn(device.queue, 'submit')
    await Promise.all([0, 1, 2].map((k) => logits(model, textOf(1, k))))
    expect(submits).toHaveBeenCalledTimes(2)
    await model.destroy()
    device.destroy()
  })

  it('gives overlapping runs with their own limits the first entries of the ranking alone', async () => {
    const [, definition] = definitions.at(-1)!
    const device = await openDevice()
    const model = await loadModel(seededWeights(definition, 5).bytes, { backend: 'webgpu', device, table })
    const runs = Array.from({ length: 80 }, (_, k) => ({ text: textOf(k % 6, k), limit: 1 + k }))
    const alone = []
    for (const { text } of runs) alone.push((await model.run(text))[1])
    const submits = vi.spyOn(device.queue, 'submit')
    const together = await Promise.all(runs.map(({ text, limit }) => model.run(text, { limit })))
    expect(submits.mock.calls.length).toBeLessThan(runs.length)
    for (const [k, { limit }] of runs.entries()) expect(together[k]).toEqual([undefined, alone[k]?.slice(0, limit)])
    await model.destroy()
    device.destroy()
  })

  it('pools each run of a batch by itself, also values whose sum would overflow', async () => {
    const random = testRandom(4)
    const { op, size } = planOp({ kind: 'pooled', outputs: 3 }, 5)
    const weights = Float32Array.from({ length: size }, () => random() - 0.5)
    const device = await openDevice()
    const program = await createProgram(device, {
      weights,
      ops: [poolLinearWgsl(op, { maxTokens: 8, maxWidth: 5 })],
      inputLength: 40,
      scratchLength: 40,
      maxOutputLength: 3,
      batch: { inputWidth: 5, maxWidth: 5 },
    })
    const inputs = Array.from({ length: 30 }, (_, k) => {
      const scale = [1, 3e38, 1e-38][k % 3] ?? 1
      return Float32Array.from({ length: (1 + (k % 8)) * 5 }, () => (random() * 2 - 1) * scale)
    })
    const alone = []
    for (const input of inputs) alone.push(bits(await program.run(input, input.length / 5, 3)))
    const submits = vi.spyOn(device.queue, 'submit')
    const together = await Promise.all(inputs.map((input) => program.run(input, input.length / 5, 3)))
    expect(submits.mock.calls.length).toBeLessThan(inputs.length)
    expect(together.map(bits)).toEqual(alone)
    await program.destroy()
    device.destroy()
  })

  const [, tagDefinition] = definitions[0]!
  const { bytes } = seededWeights(tagDefinition, 5)

  it('fails invalid inputs alone, before they reach a batch', async () => {
    const device = await openDevice()
    const model: Model = await loadModel(bytes, { backend: 'webgpu', device })
    const good = await model.run('12 feet')
    const inputs: unknown[] = ['12 feet', 5, '12 feet', null, { text: 'a b', flags: { nope: [] } }, '12 feet']
    // The invalid inputs go in past the ModelInput type.
    const runUntyped: Model['run'] = (input) => model.run(input)
    const results: Awaited<ReturnType<Model['run']>>[] = await Promise.all(
      inputs.map((input) => Reflect.apply(runUntyped, undefined, [input])),
    )
    for (const [k, result] of results.entries()) {
      if (inputs[k] === '12 feet') expect(result).toEqual(good)
      else expect(result[0]).toMatchObject({ code: 'RUN_INPUT_INVALID' })
    }
    await model.destroy()
    device.destroy()
  })

  it('destroy finishes the batches already called, and a lost device settles every run of them', async () => {
    const device = await openDevice()
    const first = await loadModel(bytes, { backend: 'webgpu', device })
    const finishing = Array.from({ length: 1000 }, (_, k) => first.run(textOf(9, k)))
    await first.destroy()
    for (const [error] of await Promise.all(finishing)) expect(error).toBeUndefined()

    const second = await loadModel(bytes, { backend: 'webgpu', device })
    const lost = Array.from({ length: 1000 }, (_, k) => second.run(textOf(9, k)))
    await Promise.resolve()
    device.destroy()
    const codes = new Set((await Promise.all(lost)).map(([error]) => error?.code))
    expect(codes.has('RUN_GPU_FAILED')).toBe(true)
    codes.delete(undefined)
    expect([...codes]).toEqual(['RUN_GPU_FAILED'])
    expect((await second.run('12 feet'))[0]).toMatchObject({ code: 'RUN_GPU_FAILED' })
    await second.destroy()
  })
})
