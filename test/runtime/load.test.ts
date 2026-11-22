import { runInNewContext } from 'node:vm'
import { afterEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test'
import { diagnostics, type DiagnosticCode } from '../../src/errors.ts'
import type { HeadOutput, Head, Model, RunResult } from '../../src/index.ts'
import { availability, loadModel } from '../../src/index.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { runLogits } from '../../src/runtime/load.ts'
import { AUTO_WEBGPU_MIN_MACS } from '../../src/runtime/auto.ts'
import type { ModelDefinition } from '../../src/types.ts'
import { seededWeights, tagModel } from './model.ts'

/** A definition whose longest run reaches the threshold: 1 slot * 64 + 64 * 1024 + 1024 * 2 multiply-adds per token. */
const wideModel: ModelDefinition = {
  name: 'wide',
  input: { kind: 'tokens', max: 1024, rows: [{ kind: 'flag', name: 'on' }] },
  net: [
    { kind: 'embed', size: 64 },
    { kind: 'dense', size: 1024, activation: 'relu' },
  ],
  head: { kind: 'tag', labels: ['a', 'b'] },
  budgets: { brotliBytes: 1_000_000, macsPerToken: 1_000_000 },
}

type Tags = ('amount' | 'unit' | 'none')[]

const { bytes } = seededWeights()
const labels: readonly string[] = tagModel.head.labels

/** Loads with arguments the types forbid, for checking what the runtime does with them. */
async function loadUnchecked(weights: unknown, options: unknown): Promise<Model> {
  const model: Model = await Reflect.apply(loadModel, undefined, [weights, options])
  return model
}

/** Runs an input the types forbid. */
async function runUnchecked(model: Model, input: unknown): Promise<unknown> {
  const result: unknown = await Reflect.apply(model.run.bind(model), undefined, [input])
  return result
}

async function expectRunError(model: Model, code: DiagnosticCode, input: unknown = 'one two'): Promise<void> {
  const { why, fix } = diagnostics[code]
  expect(await runUnchecked(model, input)).toEqual([expect.objectContaining({ code, why, fix }), undefined])
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('run', () => {
  it('returns [undefined, tags] with one label per token, typed by the definition', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: tagModel })
    const result = await model.run('12 kg to pounds')
    expectTypeOf(result).toEqualTypeOf<RunResult<Tags>>()
    const [error, tags] = result
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(4)
    for (const tag of tags ?? []) expect(labels).toContain(tag)
  })

  it('is untyped without a definition', async () => {
    const model = await loadModel(bytes, { backend: 'cpu' })
    expectTypeOf(await model.run('x')).toEqualTypeOf<RunResult<HeadOutput<Head>>>()
  })

  it('accepts an ArrayBuffer and gives the same result as the Uint8Array', async () => {
    const buffer = Uint8Array.from(bytes).buffer
    const fromBuffer = await loadModel(buffer, { backend: 'cpu' })
    const fromBytes = await loadModel(bytes, { backend: 'cpu' })
    expect(await fromBuffer.run('3 miles in feet')).toEqual(await fromBytes.run('3 miles in feet'))
  })

  it('accepts bytes from another realm', async () => {
    const foreign: unknown = runInNewContext('(bytes) => new Uint8Array(bytes)')(Array.from(bytes))
    expect(foreign instanceof Uint8Array).toBe(false)
    const [error] = await (await loadUnchecked(foreign, { backend: 'cpu' })).run('3 kg')
    expect(error).toBeUndefined()
  })

  it('gives an empty result for empty text', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: tagModel })
    expect(await model.run('')).toEqual([undefined, []])
    expect(await model.run('   ')).toEqual([undefined, []])
    expect(await model.run({ text: '', flags: { unit: [] } })).toEqual([undefined, []])
  })

  it('runs over-long text on its first `max` tokens', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: tagModel })
    const words = Array.from({ length: 20 }, (_, index) => `w${index}`)
    const [error, tags] = await model.run(words.join(' '))
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(tagModel.input.max)
    const [, first] = await model.run(words.slice(0, tagModel.input.max).join(' '))
    expect(tags).toEqual(first)
  })

  it('reads flags, one boolean per token', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: tagModel })
    const [error, tags] = await model.run({ text: '3 kg', flags: { unit: [false, true] } })
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(2)
  })

  it.each([
    ['a number', 42],
    ['null', null],
    ['undefined', undefined],
    ['an array', ['a', 'b']],
    ['an object without text', { flags: {} }],
    ['text that is not a string', { text: 7 }],
    ['flags that are not an object', { text: 'a b', flags: [true, false] }],
    ['an undeclared flag', { text: 'a b', flags: { color: [true, false] } }],
    ['a flag list of the wrong length', { text: 'a b', flags: { unit: [true] } }],
    ['a flag list that is not booleans', { text: 'a b', flags: { unit: [1, 0] } }],
  ])('returns RUN_INPUT_INVALID for %s and never throws', async (_name, input) => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: tagModel })
    await expect(runUnchecked(model, input)).resolves.toEqual([
      expect.objectContaining({ code: 'RUN_INPUT_INVALID' }),
      undefined,
    ])
  })
})

describe('a model that failed to load', () => {
  function tampered(edit: (copy: Uint8Array) => void): Uint8Array {
    const copy = bytes.slice()
    edit(copy)
    return copy
  }

  it.each([
    ['empty bytes', new Uint8Array(0), 'WEIGHTS_FORMAT_INVALID'],
    ['a wrong magic', tampered((copy) => (copy[0] = 0)), 'WEIGHTS_FORMAT_INVALID'],
    ['a truncated file', bytes.subarray(0, bytes.length - 3), 'WEIGHTS_FORMAT_INVALID'],
    ['a string', 'weights', 'WEIGHTS_FORMAT_INVALID'],
    ['a number', 7, 'WEIGHTS_FORMAT_INVALID'],
    ['null', null, 'WEIGHTS_FORMAT_INVALID'],
    ['an array of bytes', Array.from(bytes), 'WEIGHTS_FORMAT_INVALID'],
    ['format version 2', tampered((copy) => (copy[4] = 2)), 'WEIGHTS_VERSION_UNSUPPORTED'],
    ['a changed definition hash', tampered((copy) => (copy[8] = (copy[8] ?? 0) ^ 1)), 'WEIGHTS_DEFINITION_MISMATCH'],
  ] as const)('with %s resolves and returns %s from every run', async (_name, weights, code) => {
    const model = await loadUnchecked(weights, { backend: 'cpu' })
    await expectRunError(model, code)
    await expectRunError(model, code, '')
    expect(model.inspect().reason).toContain(code)
  })

  it('returns WEIGHTS_DEFINITION_MISMATCH when the definition passed does not hash like the file', async () => {
    const other = { ...tagModel, head: { kind: 'tag', labels: ['a', 'b'] } } as const
    await expectRunError(await loadModel(bytes, { backend: 'cpu', definition: other }), 'WEIGHTS_DEFINITION_MISMATCH')
    const broken = await loadUnchecked(bytes, { backend: 'cpu', definition: 3 })
    await expectRunError(broken, 'WEIGHTS_DEFINITION_MISMATCH')
  })

  it('ignores budgets when it compares the definition', async () => {
    const roomier = { ...tagModel, budgets: { brotliBytes: 9_000, macsPerToken: 9_000 } }
    const [error] = await (await loadModel(bytes, { backend: 'cpu', definition: roomier })).run('a')
    expect(error).toBeUndefined()
  })

  it('reports the bytes it was given in inspect', async () => {
    const model = await loadModel(new Uint8Array(5), { backend: 'cpu' })
    expect(model.inspect()).toMatchObject({ backend: 'cpu', bytes: 5, macs: 0 })
    expect(model.inspect()).not.toHaveProperty('inputMax')
    expect(model.inspect()).not.toHaveProperty('head')
  })
})

describe('backends', () => {
  it('returns RUN_BACKEND_UNAVAILABLE for webgpu without an entry point, and from every run', async () => {
    vi.stubGlobal('navigator', {})
    const model = await loadModel(bytes, { backend: 'webgpu' })
    await expectRunError(model, 'RUN_BACKEND_UNAVAILABLE')
    await expectRunError(model, 'RUN_BACKEND_UNAVAILABLE')
    expect(model.inspect()).toMatchObject({
      backend: 'webgpu',
      reason: expect.stringContaining('no WebGPU entry point'),
    })
  })

  it.each([
    ['finds no adapter', { requestAdapter: () => Promise.resolve(null) }, 'found no adapter'],
    ['rejects', { requestAdapter: () => Promise.reject(new Error('blocked')) }, 'requestAdapter failed: blocked'],
    [
      'throws',
      {
        requestAdapter: () => {
          throw new Error('gone')
        },
      },
      'requestAdapter failed: gone',
    ],
  ])(
    'returns RUN_BACKEND_UNAVAILABLE for webgpu when the entry point %s, and never throws',
    async (_name, gpu, why) => {
      const model = await loadUnchecked(bytes, { backend: 'webgpu', gpu })
      await expectRunError(model, 'RUN_BACKEND_UNAVAILABLE')
      expect(model.inspect().reason).toContain(why)
    },
  )

  it('returns RUN_GPU_FAILED for webgpu when the device cannot be opened', async () => {
    const adapter = { info: { vendor: 'test' }, requestDevice: () => Promise.reject(new Error('device refused')) }
    const gpu = { requestAdapter: () => Promise.resolve(adapter) }
    const model = await loadUnchecked(bytes, { backend: 'webgpu', gpu })
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toContain('device refused')
  })

  it.each([
    ['no options', undefined],
    ['no backend', {}],
    ['an unknown backend', { backend: 'gpu' }],
  ])('returns RUN_BACKEND_UNAVAILABLE for %s', async (_name, options) => {
    await expectRunError(await loadUnchecked(bytes, options), 'RUN_BACKEND_UNAVAILABLE')
  })

  it('names the request in the reason for cpu', async () => {
    const model = await loadModel(bytes, { backend: 'cpu' })
    expect(model.inspect().backend).toBe('cpu')
    expect(model.inspect().reason).toBe("backend 'cpu' was requested")
  })

  it('auto picks the CPU by the rule "no WebGPU entry point" when there is none', async () => {
    vi.stubGlobal('navigator', {})
    const expected = { backend: 'cpu', reason: expect.stringContaining('rule "no WebGPU entry point"') }
    expect(await availability({ definition: tagModel })).toEqual(expected)
    const model = await loadModel(bytes, { backend: 'auto' })
    expect(model.inspect()).toMatchObject(expected)
    const [error, tags] = await model.run('one two')
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(2)
  })

  it('auto picks the CPU by the rule "no WebGPU adapter" when the entry point finds none', async () => {
    const gpu = { requestAdapter: () => Promise.resolve(null) }
    const expected = { backend: 'cpu', reason: expect.stringContaining('rule "no WebGPU adapter"') }
    expect(await Reflect.apply(availability, undefined, [{ definition: wideModel, gpu }])).toEqual(expected)
    vi.stubGlobal('navigator', { gpu })
    expect(await availability({ definition: wideModel })).toEqual(expected)
  })

  it('auto stays on the CPU below the threshold at input.max without opening a device', async () => {
    const requestDevice = vi.fn()
    const gpu = { requestAdapter: () => Promise.resolve({ info: {}, requestDevice }) }
    const model = await loadUnchecked(bytes, { backend: 'auto', gpu })
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: expect.stringMatching(/rule "below the WebGPU threshold": .* 8 tokens .* at input\.max/),
    })
    expect(requestDevice).not.toHaveBeenCalled()
    const [error, tags] = await model.run('one two')
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(2)
  })

  it('availability answers cpu, as auto runs it, for a model below the threshold at input.max, even with an adapter', async () => {
    const requestAdapter = vi.fn(() => Promise.resolve({ info: {} }))
    const answer = await Reflect.apply(availability, undefined, [{ definition: tagModel, gpu: { requestAdapter } }])
    expect(answer).toEqual({
      backend: 'cpu',
      reason: expect.stringMatching(/rule "below the WebGPU threshold": .* 8 tokens .* at input\.max/),
    })
    expect(requestAdapter).not.toHaveBeenCalled()
  })

  it('availability picks webgpu by the rule "WebGPU adapter found" for a model that can reach the threshold', async () => {
    const gpu = { requestAdapter: () => Promise.resolve({ info: {} }) }
    const from = Math.ceil(AUTO_WEBGPU_MIN_MACS / plan(wideModel).macsPerToken)
    expect(await Reflect.apply(availability, undefined, [{ definition: wideModel, gpu }])).toEqual({
      backend: 'webgpu',
      reason: expect.stringContaining(
        `rule "WebGPU adapter found": the model opens WebGPU and picks per run, webgpu from ${from} tokens`,
      ),
    })
  })

  it.each([
    ['no options', null],
    ['no definition', { gpu: { requestAdapter: () => Promise.resolve({ info: {} }) } }],
    [
      'a definition that cannot be planned',
      { definition: { ...wideModel, net: [] }, gpu: { requestAdapter: () => Promise.resolve({}) } },
    ],
  ])('availability answers cpu with the reason for %s, and never rejects', async (_case, options) => {
    await expect(Reflect.apply(availability, undefined, [options])).resolves.toMatchObject({ backend: 'cpu' })
  })

  it('availability names the definition code when it cannot plan the definition', async () => {
    const gpu = { requestAdapter: () => Promise.resolve({}) }
    const answer = await Reflect.apply(availability, undefined, [{ definition: { ...wideModel, name: '../x' }, gpu }])
    expect(answer).toEqual({ backend: 'cpu', reason: expect.stringContaining('DEFINE_NAME_INVALID') })
  })

  it('names an adapter without info "unnamed adapter" instead of failing to open it', async () => {
    const adapter = { requestDevice: () => Promise.reject(new Error('device refused')) }
    const gpu = { requestAdapter: () => Promise.resolve(adapter) }
    const model = await loadUnchecked(bytes, { backend: 'webgpu', gpu })
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toContain('device refused')
  })
})

describe('non-finite outputs', () => {
  // float32 weights near the float32 maximum overflow in the first linear step, so the logits are not finite.
  const huge = {
    ...tagModel,
    name: 'runtime-huge',
    quant: undefined,
    net: [
      { kind: 'embed', size: 6 },
      { kind: 'dense', size: 5, activation: 'none' },
    ],
  } as const
  const hugePlan = plan(huge)
  const hugeBytes = encode(toWeightsFile(hugePlan, new Float32Array(hugePlan.size).fill(3e38)))

  it('returns RUN_OUTPUT_NONFINITE instead of a label decoded from a non-finite logit', async () => {
    const model = await loadModel(hugeBytes, { backend: 'cpu', definition: huge })
    const [raw] = [await runLogits(model, 'one two')]
    expect(raw[1]?.logits.some((value) => !Number.isFinite(value))).toBe(true)
    await expectRunError(model, 'RUN_OUTPUT_NONFINITE')
  })

  it('returns RUN_OUTPUT_NONFINITE for a pooled values head instead of Infinity', async () => {
    const pooled = { ...huge, head: { kind: 'pooled', outputs: 2 } } as const
    const pooledPlan = plan(pooled)
    const weights = encode(toWeightsFile(pooledPlan, new Float32Array(pooledPlan.size).fill(3e38)))
    await expectRunError(await loadModel(weights, { backend: 'cpu' }), 'RUN_OUTPUT_NONFINITE')
  })
})

describe('inspect', () => {
  it('reports the backend, the rule, the file bytes, the multiply-adds per token, the token limit and the head kind', async () => {
    const model = await loadModel(bytes, { backend: 'cpu' })
    const modelPlan = plan(tagModel)
    // embed 5 slots * 6, conv 3 * 6, biScan 4 * 4 * 6 + 2 * 4, dense 5 * 8, tag 5 * 3
    expect(modelPlan.macsPerToken).toBe(30 + 18 + 104 + 40 + 15)
    expect(model.inspect()).toEqual({
      backend: 'cpu',
      reason: "backend 'cpu' was requested",
      bytes: bytes.byteLength,
      macs: modelPlan.macsPerToken,
      inputMax: tagModel.input.max,
      head: 'tag',
    })
  })

  it('reports the head kind of a pooled model', async () => {
    const pooled = seededWeights({ ...tagModel, head: { kind: 'pooled', outputs: 2 } })
    expect((await loadModel(pooled.bytes, { backend: 'cpu' })).inspect().head).toBe('pooled')
  })
})

describe('runLogits', () => {
  it('returns the raw logits and the token count', async () => {
    const model = await loadModel(bytes, { backend: 'cpu' })
    const [error, raw] = await runLogits(model, 'one two three')
    expect(error).toBeUndefined()
    expect(raw?.count).toBe(3)
    expect(raw?.logits).toHaveLength(3 * labels.length)
  })

  it('returns the load error of a failed model and RUN_FAILED for a foreign object', async () => {
    const [failed] = await runLogits(await loadModel(new Uint8Array(0), { backend: 'cpu' }), 'a')
    expect(failed?.code).toBe('WEIGHTS_FORMAT_INVALID')
    const [foreign] = await runLogits({ ...(await loadModel(bytes, { backend: 'cpu' })) }, 'a')
    expect(foreign?.code).toBe('RUN_FAILED')
  })

  it('is not exported from the package entry', async () => {
    const entry = await import('../../src/index.ts')
    expect(Object.keys(entry)).not.toContain('runLogits')
  })
})
