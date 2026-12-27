import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { afterEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test'
import { diagnostics, type DiagnosticCode } from '../../src/errors.ts'
import type { HeadOutput, Head, Model, ModelDefinition, RunResult } from '../../src/index.ts'
import { availability, loadModel } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { plan } from '../../src/kit/plan.ts'
import { decode, dequantize, encode, toWeightsFile } from '../../src/kit/weights.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS } from '../../src/runtime/auto.ts'
import { seededWeights, tagModel, wideModel } from './model.ts'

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

/** A list of `length` true flags with nothing at index `at`, as `[true, , true]` writes it. */
function holeAt(at: number, length: number): boolean[] {
  const list: boolean[] = []
  for (let index = 0; index < length; index++) if (index !== at) list[index] = true
  list.length = length
  return list
}

/** A device with every method the runtime checks for, whose first WebGPU call fails, and a `destroy` spy. */
function fakeDevice() {
  return {
    queue: {},
    lost: new Promise<object>(() => {}),
    adapterInfo: { vendor: 'test' },
    createBuffer: vi.fn(),
    createShaderModule: vi.fn(),
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(() => Promise.resolve(null)),
    createBindGroupLayout: () => {
      throw new Error('layout refused')
    },
    destroy: vi.fn(),
  }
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
    ['a flag list with a hole', { text: 'a b', flags: { unit: holeAt(1, 2) } }],
    ['a flag list with a hole after the cut at max', { text: 'a b c d e f g h i', flags: { unit: holeAt(8, 9) } }],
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

  it('runs a file with the largest float32 as a weight, and rejects the one the writer before the int6 scale cap wrote', async () => {
    const { weights } = seededWeights()
    weights[0] = 3.4028234663852886e38
    weights[1] = -3.4028234663852886e38
    const capped = encode(toWeightsFile(plan(tagModel), weights))
    const model = await loadModel(capped, { backend: 'cpu', definition: tagModel })
    expect(dequantize(decode(capped), plan(tagModel)).every(Number.isFinite)).toBe(true)
    const [error] = await model.run('12 kg')
    expect(error).toBeUndefined()
    // The first tensor's scale, one float32 step higher, is what the writer gave it before the cap.
    const old = capped.slice()
    const view = new DataView(old.buffer)
    const record = 24 + ((view.getUint32(16, true) + 3) & ~3)
    const scaleAt = record + 4 * Math.ceil((2 + view.getUint16(record, true)) / 4) + 4 + 8
    expect(view.getUint32(scaleAt, true)).toBe(0x7d042107)
    view.setUint32(scaleAt, 0x7d042108, true)
    await expectRunError(await loadModel(old, { backend: 'cpu' }), 'WEIGHTS_FORMAT_INVALID')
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

  it.each([
    ['an empty object', {}],
    ['a string', 'device'],
    ['an object without createBuffer', { queue: {}, lost: new Promise(() => {}), createShaderModule() {} }],
    ['an object without a loss promise', { ...fakeDevice(), lost: undefined }],
  ])('returns RUN_BACKEND_UNAVAILABLE for webgpu when `device` is %s, naming it', async (_name, device) => {
    const requestAdapter = vi.fn(() => Promise.resolve(null))
    const model = await loadUnchecked(bytes, { backend: 'webgpu', device, gpu: { requestAdapter } })
    await expectRunError(model, 'RUN_BACKEND_UNAVAILABLE')
    expect(model.inspect().reason).toContain('`device`')
    expect(requestAdapter).not.toHaveBeenCalled()
  })

  it('does not inspect GPU options for explicit CPU loads', async () => {
    const readDevice = vi.fn(() => undefined)
    const model = await loadUnchecked(bytes, {
      backend: 'cpu',
      gpu: null,
      get device() {
        return readDevice()
      },
    })
    expect(model.inspect().reason).toBe("backend 'cpu' was requested")
    expect(readDevice).not.toHaveBeenCalled()
  })

  it('does not read gpu when a device is supplied', async () => {
    const readGpu = vi.fn(() => {
      throw new Error('gpu should not be read')
    })
    const options = {
      backend: 'webgpu' as const,
      definition: wideModel,
      device: fakeDevice(),
      get gpu(): never {
        return readGpu()
      },
    }
    const model = await loadModel(seededWeights(wideModel).bytes, options)
    await expectRunError(model, 'RUN_GPU_FAILED')
    const answer = await availability(options)
    expect(answer.reason).toContain('WebGPU device given')
    expect(readGpu).not.toHaveBeenCalled()
  })

  it('auto picks the CPU by the rule "no WebGPU entry point" when `device` is not a device', async () => {
    const expected = { backend: 'cpu', reason: expect.stringContaining('rule "no WebGPU entry point"') }
    const gpu = { requestAdapter: () => Promise.resolve({ info: {} }) }
    expect(await Reflect.apply(availability, undefined, [{ definition: wideModel, device: {}, gpu }])).toEqual(expected)
    const model = await loadUnchecked(bytes, { backend: 'auto', device: {}, gpu })
    expect(model.inspect()).toMatchObject(expected)
  })

  it('availability picks webgpu by the rule "WebGPU device given" without requesting an adapter', async () => {
    const requestAdapter = vi.fn(() => Promise.resolve(null))
    const answer = await Reflect.apply(availability, undefined, [
      { definition: wideModel, device: fakeDevice(), gpu: { requestAdapter } },
    ])
    expect(answer).toEqual({ backend: 'webgpu', reason: expect.stringContaining('rule "WebGPU device given"') })
    expect(requestAdapter).not.toHaveBeenCalled()
  })

  it('never destroys a device the caller passed, also when the model fails to start on it', async () => {
    const device = fakeDevice()
    const model = await loadUnchecked(bytes, { backend: 'webgpu', device })
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toContain('layout refused')
    await model.destroy()
    expect(device.destroy).not.toHaveBeenCalled()
    const auto = await loadUnchecked(bytes, { backend: 'auto', device })
    expect(auto.inspect()).toMatchObject({ backend: 'cpu' })
    expect(device.destroy).not.toHaveBeenCalled()
  })

  it('names an adapter without info "unnamed adapter" instead of failing to open it', async () => {
    const adapter = { requestDevice: () => Promise.reject(new Error('device refused')) }
    const gpu = { requestAdapter: () => Promise.resolve(adapter) }
    const model = await loadUnchecked(bytes, { backend: 'webgpu', gpu })
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toContain('device refused')
  })
})

function sharedDevice() {
  type Loss = { reason: string; message: string }
  let resolveLoss!: (info: Loss) => void
  let rejectLoss!: (error: Error) => void
  const pendingLoss = new Promise<Loss>((resolve, reject) => {
    resolveLoss = resolve
    rejectLoss = reject
  })
  const loss = { promise: pendingLoss, resolve: resolveLoss, reject: rejectLoss }
  const destroyBuffer = vi.fn()
  const scopes: { filter: string; error: { message: string } | null }[] = []
  const emit = (filter: string, message: string) => {
    const scope = scopes.findLast((entry) => entry.filter === filter)
    if (scope === undefined) throw new Error(`uncaptured ${filter}: ${message}`)
    scope.error ??= { message }
  }
  // Rejects each pipeline still compiling while `failures.stall` is set.
  const stalled: ((error: Error) => void)[] = []
  const failures = { pipeline: false, stall: false, allocation: false, map: false, submit: false }
  const device = {
    ...fakeDevice(),
    lost: loss.promise,
    queue: {
      writeBuffer() {},
      submit() {
        if (failures.submit) emit('validation', 'submission failed')
      },
    },
    pushErrorScope(filter: string) {
      scopes.push({ filter, error: null })
    },
    popErrorScope() {
      return Promise.resolve(scopes.pop()?.error ?? null)
    },
    createBindGroupLayout() {},
    createPipelineLayout() {},
    createBindGroup() {},
    createShaderModule() {
      return { getCompilationInfo: () => Promise.resolve({ messages: [] }) }
    },
    // A pipeline that fails rejects with a GPUPipelineError and reaches no error scope.
    createComputePipelineAsync() {
      if (failures.stall) return new Promise<object>((_resolve, reject) => stalled.push(reject))
      if (!failures.pipeline) return Promise.resolve({})
      return Promise.reject(Object.assign(new Error('compiler failed'), { reason: 'internal' }))
    },
    createComputePipeline() {
      if (failures.pipeline) emit('validation', 'compiler failed')
      return {}
    },
    createBuffer({ label }: { label: string }) {
      const invalid = label === 'readback' && failures.allocation
      if (invalid) emit('out-of-memory', 'readback allocation failed')
      let rejectMap: ((reason: Error) => void) | undefined
      return {
        destroy() {
          destroyBuffer()
          rejectMap?.(new Error('readback destroyed while mapping'))
        },
        mapAsync() {
          if (invalid) {
            emit('validation', 'invalid readback buffer')
            return Promise.reject(new Error('map rejected'))
          }
          if (failures.submit) {
            return new Promise<void>((_resolve, reject) => {
              rejectMap = reject
            })
          }
          if (!failures.map) return Promise.resolve()
          emit('validation', 'readback mapping failed')
          return Promise.reject(new Error('map rejected'))
        },
      }
    },
    createCommandEncoder() {
      return {
        beginComputePass: () => ({ end() {}, setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {} }),
        finish() {},
      }
    },
  }
  return { device, loss, destroyBuffer, failures, stalled }
}

describe('shared WebGPU device lifecycle', () => {
  it('observes loss once across failed and destroyed models', async () => {
    const { device, failures } = sharedDevice()
    const subscribe = vi.spyOn(device.lost, 'then')
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    await model.destroy()
    failures.pipeline = true
    device.pushErrorScope('internal')
    await loadModel(bytes, { backend: 'webgpu', device })
    await device.popErrorScope()
    expect(subscribe).toHaveBeenCalledTimes(1)
  })

  it.each(['webgpu', 'auto'] as const)('rejects startup on a lost device for %s', async (backend) => {
    const { device, loss, destroyBuffer } = sharedDevice()
    const modelBytes = seededWeights(wideModel).bytes
    loss.resolve({ reason: 'destroyed', message: 'lost before startup' })
    const model = await loadModel(modelBytes, { backend, device })
    expect(model.inspect().reason).toContain('lost before startup')
    if (backend === 'webgpu') await expectRunError(model, 'RUN_GPU_FAILED')
    else expect(model.inspect().backend).toBe('cpu')
    expect(destroyBuffer).toHaveBeenCalledTimes(7)
    expect(device.destroy).not.toHaveBeenCalled()
  })

  it.each([
    ["the caller's device", 'webgpu', 'device'],
    ["the caller's device", 'auto', 'device'],
    ['a device the model opened', 'webgpu', 'gpu'],
    ['a device the model opened', 'auto', 'gpu'],
  ] as const)(
    'settles when %s is lost while pipelines compile for %s',
    async (_name, backend, given) => {
      const { device, loss, destroyBuffer, failures, stalled } = sharedDevice()
      failures.stall = true
      const adapter = { info: { vendor: 'test' }, requestDevice: () => Promise.resolve(device) }
      const target = given === 'device' ? { device } : { gpu: { requestAdapter: () => Promise.resolve(adapter) } }
      const loading = loadUnchecked(seededWeights(wideModel).bytes, { backend, ...target })
      // `auto` opens its own device at the first long run, which then finishes on the CPU.
      const late = backend === 'auto' && given === 'gpu'
      const long = late ? (await loading).run(textOf(1024)) : undefined
      await vi.waitUntil(() => stalled.length > 0)
      loss.resolve({ reason: 'destroyed', message: 'lost while compiling' })
      const model = await loading
      if (long !== undefined) expect((await long)[1]).toHaveLength(1024)
      expect(model.inspect().reason).toContain('the device on test was lost (destroyed): lost while compiling')
      if (backend === 'webgpu') await expectRunError(model, 'RUN_GPU_FAILED')
      else expect(model.inspect().backend).toBe('cpu')
      expect(destroyBuffer).toHaveBeenCalledTimes(7)
      expect(device.destroy).toHaveBeenCalledTimes(given === 'device' ? 0 : 1)
      // A compile that fails after the load has settled must not become an unhandled rejection.
      for (const reject of stalled) reject(new Error('late'))
      await new Promise((resolve) => setTimeout(resolve, 0))
    },
    5000,
  )

  it.each(['webgpu', 'auto'] as const)(
    'destroys the device it opened when a pipeline fails for %s',
    async (backend) => {
      const { device, destroyBuffer, failures } = sharedDevice()
      failures.pipeline = true
      const adapter = { info: { vendor: 'test' }, requestDevice: () => Promise.resolve(device) }
      const gpu = { requestAdapter: () => Promise.resolve(adapter) }
      const model = await loadUnchecked(seededWeights(wideModel).bytes, { backend, gpu })
      if (backend === 'auto') expect((await model.run(textOf(1024)))[1]).toHaveLength(1024)
      expect(model.inspect().reason).toContain('failed internal: compiler failed')
      expect(destroyBuffer).toHaveBeenCalledTimes(7)
      expect(device.destroy).toHaveBeenCalledTimes(1)
    },
  )

  it('loads on a device without createComputePipelineAsync and reports its pipeline errors', async () => {
    const { device, destroyBuffer, failures } = sharedDevice()
    Reflect.deleteProperty(device, 'createComputePipelineAsync')
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    expect(model.inspect()).toMatchObject({ backend: 'webgpu', reason: expect.stringContaining('running on') })
    await model.destroy()
    destroyBuffer.mockClear()
    failures.pipeline = true
    const failed = await loadModel(bytes, { backend: 'webgpu', device })
    await expectRunError(failed, 'RUN_GPU_FAILED')
    expect(failed.inspect().reason).toMatch(/pipeline '.+' failed validation: compiler failed/)
    expect(destroyBuffer).toHaveBeenCalledTimes(7)
  })

  it('reports a loss promise rejection without an unhandled rejection', async () => {
    const { device, loss } = sharedDevice()
    loss.reject(new Error('loss signal rejected'))
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toContain('loss signal rejected')
  })

  it('reports loss after startup on WebGPU runs', async () => {
    const { device, loss } = sharedDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    expect(model.inspect().reason).toContain('test')
    loss.resolve({ reason: 'destroyed', message: 'lost after startup' })
    await loss.promise
    await expectRunError(model, 'RUN_GPU_FAILED')
    await model.destroy()
    expect(device.destroy).not.toHaveBeenCalled()
  })

  it('keeps internal compilation errors out of the caller scope', async () => {
    const { device, failures, destroyBuffer } = sharedDevice()
    failures.pipeline = true
    device.pushErrorScope('internal')
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    expect(await device.popErrorScope()).toBeNull()
    await expectRunError(model, 'RUN_GPU_FAILED')
    expect(model.inspect().reason).toMatch(/pipeline '.+' failed internal: compiler failed/)
    expect(destroyBuffer).toHaveBeenCalledTimes(7)
  })

  it.each([
    // The load makes the first readback buffer, so this fault fails the load, which frees every buffer.
    ['allocation', 'out-of-memory', 'readback allocation failed', 7],
    ['map', 'validation', 'readback mapping failed', 1],
  ] as const)('keeps readback %s errors out of the caller scope', async (fault, filter, message, freed) => {
    const { device, failures, destroyBuffer } = sharedDevice()
    failures[fault] = true
    device.pushErrorScope(filter)
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    const [error] = await runLogits(model, '')
    expect(await device.popErrorScope()).toBeNull()
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining(message) })
    expect(destroyBuffer).toHaveBeenCalledTimes(freed)
    await model.destroy()
  })

  it('cancels a pending readback after a submission scope failure', async () => {
    const { device, failures, destroyBuffer } = sharedDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', device })
    failures.submit = true
    const [error] = await runLogits(model, '')
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('submission failed') })
    expect(destroyBuffer).toHaveBeenCalledTimes(1)
    await model.destroy()
    expect(destroyBuffer).toHaveBeenCalledTimes(8)
    expect(device.destroy).not.toHaveBeenCalled()
  }, 5000)
})

function textOf(tokens: number): string {
  return Array.from({ length: tokens }, () => 'one').join(' ')
}

describe('auto thresholds per adapter', () => {
  /** A model whose longest run is between the hardware and the software threshold. */
  const middleModel = { ...wideModel, name: 'middle', input: { ...wideModel.input, max: 256 } }
  const middle = seededWeights(middleModel).bytes
  const perToken = plan(middleModel).macsPerToken
  const from = Math.ceil(AUTO_WEBGPU_HARDWARE_MIN_MACS / perToken)
  const apple = { vendor: 'apple', architecture: 'metal-3', isFallbackAdapter: false }

  it('has a model between the two thresholds to test with', () => {
    expect(perToken * 256).toBeGreaterThanOrEqual(AUTO_WEBGPU_HARDWARE_MIN_MACS)
    expect(perToken * 256).toBeLessThan(AUTO_WEBGPU_MIN_MACS)
  })

  it('opens a device on a hardware adapter at the first long run, requested once, as availability says', async () => {
    const { device } = sharedDevice()
    const requestDevice = vi.fn(() => Promise.resolve(device))
    const requestAdapter = vi.fn(() => Promise.resolve({ info: apple, requestDevice }))
    const model = await loadUnchecked(middle, { backend: 'auto', gpu: { requestAdapter } })
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: `auto picks per run and WebGPU is not open yet: the first run where ${perToken} multiply-adds per token * tokens >= AUTO_WEBGPU_HARDWARE_MIN_MACS = ${AUTO_WEBGPU_HARDWARE_MIN_MACS} requests an adapter, cpu below`,
    })
    expect((await model.run(textOf(from - 1)))[0]).toBeUndefined()
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('below the WebGPU') })
    expect(requestAdapter).not.toHaveBeenCalled()
    // The fake device cannot read a result back, so only the choice counts here.
    await model.run(textOf(from))
    await model.run(textOf(from))
    expect(model.inspect()).toMatchObject({
      backend: 'webgpu',
      reason: `auto chose webgpu by the rule "at or above the WebGPU threshold": ${perToken} multiply-adds per token * ${from} tokens = ${perToken * from} >= AUTO_WEBGPU_HARDWARE_MIN_MACS = ${AUTO_WEBGPU_HARDWARE_MIN_MACS}`,
    })
    expect(requestAdapter).toHaveBeenCalledTimes(1)
    expect(requestDevice).toHaveBeenCalledTimes(1)
    expect(
      await Reflect.apply(availability, undefined, [{ definition: middleModel, gpu: { requestAdapter } }]),
    ).toEqual({
      backend: 'webgpu',
      reason: expect.stringContaining(`webgpu from ${from} tokens (${perToken} multiply-adds per token`),
    })
    expect(requestDevice).toHaveBeenCalledTimes(1)
    await model.destroy()
    expect(device.destroy).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['a fallback adapter', { info: { ...apple, isFallbackAdapter: true } }, 'apple metal-3'],
    ['llvmpipe', { info: { vendor: 'mesa', description: 'llvmpipe' } }, 'mesa llvmpipe'],
    ['an adapter with empty info', { info: {} }, 'unnamed adapter'],
    ['an adapter without info', {}, 'unnamed adapter'],
    [
      'an adapter whose info throws',
      {
        get info(): never {
          throw new Error('no info')
        },
      },
      'unnamed adapter',
    ],
  ])('stays on the CPU without opening a device on %s', async (_name, found, name) => {
    const requestDevice = vi.fn()
    const adapter = Object.defineProperties({ requestDevice }, Object.getOwnPropertyDescriptors(found))
    const gpu = { requestAdapter: () => Promise.resolve(adapter) }
    const expected = {
      backend: 'cpu',
      reason: `auto chose cpu by the rule "below the WebGPU threshold": ${perToken} multiply-adds per token * 256 tokens = ${perToken * 256} < AUTO_WEBGPU_MIN_MACS = ${AUTO_WEBGPU_MIN_MACS}, at input.max, the most tokens a run can have, on ${name}`,
    }
    const model = await loadUnchecked(middle, { backend: 'auto', gpu })
    expect((await model.run(textOf(from)))[1]).toHaveLength(from)
    expect(model.inspect()).toMatchObject(expected)
    expect(await Reflect.apply(availability, undefined, [{ definition: middleModel, gpu }])).toEqual(expected)
    expect(requestDevice).not.toHaveBeenCalled()
    expect((await model.run('one two'))[0]).toBeUndefined()
  })

  it("reads a caller's device the same way", async () => {
    const hardware = { ...sharedDevice().device, adapterInfo: apple }
    expect((await loadModel(middle, { backend: 'auto', device: hardware })).inspect().backend).toBe('webgpu')
    const software = { ...sharedDevice().device, adapterInfo: { ...apple, isFallbackAdapter: true } }
    const model = await loadModel(middle, { backend: 'auto', device: software })
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringMatching(/, on apple metal-3$/) })
  })

  it('after a lost device fails the runs from the threshold and keeps the shorter ones on the CPU', async () => {
    const { device, loss } = sharedDevice()
    const named = { ...device, adapterInfo: apple }
    const model = await loadModel(middle, { backend: 'auto', device: named })
    loss.resolve({ reason: 'unknown', message: 'driver reset' })
    await loss.promise
    await expectRunError(model, 'RUN_GPU_FAILED', textOf(from))
    expect(model.inspect().reason).toContain('AUTO_WEBGPU_HARDWARE_MIN_MACS')
    expect((await model.run(textOf(from - 1)))[0]).toBeUndefined()
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('below') })
  })

  it('reuses the previous run on the CPU below the threshold, and overlapping runs keep their own logits', async () => {
    const definition: ModelDefinition = {
      ...middleModel,
      net: [
        { kind: 'embed', size: 64 },
        { kind: 'dense', size: 1024, activation: 'tanh' },
      ],
      head: { kind: 'tag', labels: ['a', 'b', 'c'] },
    }
    const { bytes: file } = seededWeights(definition, 4)
    const device = { ...sharedDevice().device, adapterInfo: apple }
    const auto = await loadModel(file, { backend: 'auto', device })
    expect(auto.inspect().backend).toBe('webgpu')
    const inputs = [1, 1, 2, 30, 30].map((at) => ({
      text: textOf(40),
      flags: { on: Array.from({ length: 40 }, (_, index) => index <= at) },
    }))
    const tanh = vi.spyOn(Math, 'tanh')
    const results = await Promise.all(inputs.map((input) => auto.run(input)))
    // Two whole passes, token 2, tokens 3 to 30, and nothing.
    expect(tanh).toHaveBeenCalledTimes((40 + 40 + 1 + 28) * 1024)
    tanh.mockRestore()
    expect(auto.inspect().backend).toBe('cpu')
    // The inputs decode differently, so logits shared between the runs would show.
    expect(results[0]).not.toEqual(results[4])
    for (const [index, input] of inputs.entries()) {
      expect(results[index]).toEqual(await (await loadModel(file, { backend: 'cpu' })).run(input))
    }
  })

  it('overlaps short CPU runs with an in-flight WebGPU run without corrupting rows or previous', async () => {
    const { device } = sharedDevice()
    let writtenInput: Int32Array | undefined
    let releaseMap: (() => void) | undefined
    const named = {
      ...device,
      adapterInfo: apple,
      queue: {
        writeBuffer(buffer: { label?: string }, _offset: number, data: ArrayBuffer, byteOffset: number, size: number) {
          if (buffer.label === 'input') {
            writtenInput = new Int32Array(data.slice(byteOffset, byteOffset + size))
          }
        },
        submit() {},
      },
      createBuffer({ label, size }: { label: string; size: number }) {
        return {
          label,
          size,
          destroy() {},
          mapAsync: () =>
            new Promise<void>((resolve) => {
              releaseMap = resolve
            }),
          getMappedRange: (_offset: number, length: number) => new ArrayBuffer(length),
          unmap() {},
        }
      },
      createCommandEncoder() {
        return {
          beginComputePass: () => ({ end() {}, setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {} }),
          copyBufferToBuffer() {},
          finish() {},
        }
      },
    }
    const auto = await loadModel(middle, { backend: 'auto', device: named })
    const letters = 'abcdefghijklmnopqrstuvwxyz'
    const wordAt = (i: number) => `${letters[Math.floor(i / 26) % 26]}${letters[i % 26]}`
    const longText = Array.from({ length: from }, (_, i) => `long${wordAt(i)}`).join(' ')
    const gpuRun = auto.run(longText)
    const shortA = Array.from({ length: 12 }, (_, i) => `shorta${wordAt(i)}`).join(' ')
    const shortB = Array.from({ length: 12 }, (_, i) => `shortb${wordAt(i)}`).join(' ')
    const cpu = await loadModel(middle, { backend: 'cpu' })
    expect(await auto.run(shortA)).toEqual(await cpu.run(shortA))
    expect(await auto.run(shortB)).toEqual(await cpu.run(shortB))
    expect(auto.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('* 12 tokens') })
    await vi.waitUntil(() => releaseMap !== undefined)
    releaseMap?.()
    const [gpuErr, gpuOut] = await gpuRun
    expect(gpuErr).toBeUndefined()
    expect(gpuOut).toHaveLength(from)
    const expectedRows = featurize(middleModel.input, longText)
    expect(writtenInput).toEqual(expectedRows.rows.slice(0, expectedRows.count * expectedRows.slots))
    await auto.destroy()
    await cpu.destroy()
  })

  it.each([
    'examples/pooled/weights/note-kind.bin',
    'examples/retrieve/weights/command-lookup.bin',
    'examples/tag/weights/unit-phrases.bin',
    'models/month-range/weights/month-range.bin',
  ])('requests no adapter for the shipped weights %s', async (file) => {
    const { definition } = decode(readFileSync(new URL(`../../${file}`, import.meta.url)))
    const requestAdapter = vi.fn(() => Promise.resolve({ info: apple }))
    const answer = await Reflect.apply(availability, undefined, [{ definition, gpu: { requestAdapter } }])
    expect(answer).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('below the WebGPU threshold') })
    expect(requestAdapter).not.toHaveBeenCalled()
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
