// The buffer sets of a model (SPEC.md section 9, WebGPU pipeline, Buffer sizes) on a real device: every length has the
// bits it has in the buffers for `input.max`, alone and overlapping, and a set that cannot be made fails its runs only, which `auto` then runs on the CPU.

import { create } from 'webgpu'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { loadModel } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import type { Model, ModelDefinition } from '../../src/types.ts'
import { AUTO_WEBGPU_MIN_MACS } from '../../src/runtime/auto.ts'
import { plan } from '../../src/kit/plan.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

const rig = await gpuRig()
const gpu = create([])
const words = ['how', 'many', 'feet', 'in', 'miles', 'kg', 'to', 'pounds', 'Litre', '12', '?', 'naïve']
const textOf = (n: number, seed = 0) =>
  Array.from({ length: n }, (_, t) => words[(t * (1 + (seed % 5)) + seed) % words.length]).join(' ')

// Sets for 66, 525 and 4200 tokens.
const max = 4200
const base = {
  input: { kind: 'tokens', max, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }] },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 100_000, macsPerToken: 100_000 },
} as const
const stacked = defineModel({
  ...base,
  name: 'sets-tag',
  net: [
    { kind: 'embed', size: 24 },
    { kind: 'conv', taps: 5 },
    { kind: 'biScan', size: 13 },
    { kind: 'dense', size: 9, activation: 'tanh' },
  ],
  head: { kind: 'tag', labels: ['a', 'b', 'c'] },
})
const table = Array.from({ length: 70 }, (_, r) => ({ id: `row ${r}`, text: textOf(1 + (r % 9), r) }))
const definitions: readonly [string, ModelDefinition, typeof table?][] = [
  ['tag, stacked layers', stacked],
  [
    'pooled',
    defineModel({
      ...base,
      name: 'sets-pooled',
      net: [
        { kind: 'embed', size: 33 },
        { kind: 'conv', taps: 3 },
      ],
      head: { kind: 'pooled', labels: ['a', 'b', 'c'] },
    }),
  ],
  [
    'retrieve',
    defineModel({
      ...base,
      name: 'sets-retrieve',
      net: [{ kind: 'embed', size: 16 }],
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

/** The bits of the logits, or the code of the error. */
async function outcome(model: Model, text: string): Promise<string> {
  const [error, raw] = await runLogits(model, text)
  if (error) return error.code
  const { buffer, byteOffset, byteLength } = raw.logits
  return Buffer.from(buffer, byteOffset, byteLength).toString('base64')
}

const lengths = [0, max, 1, 65, 66, 67, 524, 525, 526, max - 1, max + 3, 7, 0, max]

afterEach(() => {
  vi.restoreAllMocks()
})

describe.skipIf(!rig)(`buffer sets, ${rig?.adapter ?? 'no adapter'}`, { timeout: 20_000 }, () => {
  it.each(definitions)('%s: gives every length the bits of the full buffers', async (_name, definition, rows) => {
    const { bytes } = seededWeights(definition, 5)
    const device = await openDevice()
    const created = vi.spyOn(device, 'createBuffer')
    const inputs = () => created.mock.calls.filter(([{ label }]) => label === 'input').map(([{ size }]) => size)
    const options = { backend: 'webgpu', device, ...(rows && { table: rows }) } as const
    const rowBytes = 4 * 4
    // Without limits to compare with, the model has the buffers for `input.max` only.
    const { limits } = device
    Object.defineProperty(device, 'limits', { value: undefined, configurable: true })
    const full = await loadModel(bytes, options)
    expect(inputs()).toEqual([max * rowBytes])
    Object.defineProperty(device, 'limits', { value: limits })
    created.mockClear()

    const model = await loadModel(bytes, options)
    expect(inputs()).toEqual([66 * rowBytes])
    const texts = lengths.map((n, seed) => textOf(n, seed))
    const expected: string[] = []
    for (const text of texts) expected.push(await outcome(full, text))
    const alone: string[] = []
    for (const text of texts) alone.push(await outcome(model, text))
    expect(alone).toEqual(expected)
    expect(inputs()).toEqual([66, max, 525].map((tokens) => tokens * rowBytes))

    // On a new model, so the sets are made while other runs are in flight; first in one tick, then a tick apart.
    for (const apart of [false, true]) {
      const other = await loadModel(bytes, options)
      const runs: Promise<string>[] = []
      for (const text of [...texts, ...texts]) {
        runs.push(outcome(other, text))
        if (apart) await new Promise((resolve) => setImmediate(resolve))
      }
      expect(await Promise.all(runs)).toEqual([...expected, ...expected])
      await other.destroy()
    }
    await Promise.all([full.destroy(), model.destroy()])
    device.destroy()
  })

  it('fails only the runs whose set the device refuses', async () => {
    const { bytes } = seededWeights(stacked, 5)
    const device = await openDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    const texts = [5, max, 300, max - 1, 66].map((n, seed) => textOf(n, seed))
    const createBuffer = device.createBuffer.bind(device)
    const spy = vi.spyOn(device, 'createBuffer').mockImplementation((descriptor) => {
      // Over the limit of the device, so Dawn returns an invalid buffer and reports an error to the scope.
      const refused = descriptor.label === 'temp' && descriptor.size > 2 ** 17
      return createBuffer(refused ? { ...descriptor, size: 2 ** 40 } : descriptor)
    })
    const outcomes = await Promise.all(texts.map((text) => outcome(model, text)))
    expect(outcomes.map((value) => value === 'RUN_GPU_FAILED')).toEqual([false, true, false, true, false])
    expect(await outcome(model, textOf(max, 1))).toBe('RUN_GPU_FAILED')
    spy.mockRestore()
    const sound = await loadModel(bytes, { backend: 'webgpu', device })
    for (const k of [0, 2, 4]) expect(outcomes[k]).toBe(await outcome(sound, texts[k] ?? ''))
    await sound.destroy()
    await model.destroy()
    device.destroy()
  })

  it('auto runs overlapping inputs whose set the device refuses on the CPU, and the others on WebGPU', async () => {
    const wide = defineModel({
      ...base,
      name: 'sets-wide',
      net: [
        { kind: 'embed', size: 64 },
        { kind: 'dense', size: 2048, activation: 'tanh' },
      ],
      head: { kind: 'pooled', labels: ['a', 'b', 'c'] },
      budgets: { brotliBytes: 1_000_000, macsPerToken: 1_000_000 },
    })
    const { bytes } = seededWeights(wide, 5)
    // From this many tokens `auto` runs on WebGPU on any adapter; the set for 525 tokens holds them.
    const short = Math.ceil(AUTO_WEBGPU_MIN_MACS / plan(wide).macsPerToken)
    expect(short).toBeLessThan(520)
    const texts = [short, 600, 5, short + 1, 700, short].map((n, seed) => textOf(n, seed))
    const device = await openDevice()
    const [auto, webgpu, cpu] = await Promise.all(
      (['auto', 'webgpu', 'cpu'] as const).map((backend) => loadModel(bytes, { backend, device })),
    )
    if (!auto || !webgpu || !cpu) throw new Error('no model')
    const createBuffer = device.createBuffer.bind(device)
    const spy = vi
      .spyOn(device, 'createBuffer')
      .mockImplementation((descriptor) =>
        createBuffer(descriptor.size > 600 * 2048 * 4 ? { ...descriptor, size: 2 ** 40 } : descriptor),
      )
    const expected: string[] = []
    for (const [k, text] of texts.entries()) expected.push(await outcome([1, 2, 4].includes(k) ? cpu : webgpu, text))
    expect(await Promise.all(texts.map((text) => outcome(auto, text)))).toEqual(expected)
    expect(auto.inspect().backend).toBe('webgpu')
    spy.mockClear()
    expect(await outcome(auto, texts[1] ?? '')).toBe(expected[1])
    expect(auto.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('no WebGPU buffers') })
    expect(spy).not.toHaveBeenCalled()
    expect(await outcome(webgpu, texts[1] ?? '')).toBe('RUN_GPU_FAILED')
    await Promise.all([auto.destroy(), webgpu.destroy()])
    device.destroy()
  })

  it('gives overlapping runs their bits when only the first readback buffer of each set can be made', async () => {
    const { bytes } = seededWeights(stacked, 5)
    const device = await openDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    const texts = [5, 300, max, 5, 5, 300, max - 1, 66].map((n, seed) => textOf(n, seed))
    const expected: string[] = []
    for (const text of texts) expected.push(await outcome(model, text))
    const createBuffer = device.createBuffer.bind(device)
    const spy = vi
      .spyOn(device, 'createBuffer')
      .mockImplementation((descriptor) =>
        createBuffer(descriptor.label?.includes('readback') ? { ...descriptor, size: 2 ** 40 } : descriptor),
      )
    expect(expected).not.toContain('RUN_GPU_FAILED')
    for (let again = 0; again < 2; again++)
      expect(await Promise.all(texts.map((text) => outcome(model, text)))).toEqual(expected)
    expect(spy).toHaveBeenCalled()
    await model.destroy()
    device.destroy()
  })

  it('settles every run when the device is lost while a set is made', async () => {
    const { bytes } = seededWeights(stacked, 5)
    const device = await openDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    const runs = [5, max, 300, max].map((n, seed) => outcome(model, textOf(n, seed)))
    device.destroy()
    const outcomes = await Promise.all(runs)
    expect(outcomes[1]).toBe('RUN_GPU_FAILED')
    expect(await outcome(model, textOf(max))).toBe('RUN_GPU_FAILED')
    await model.destroy()
  })
})
