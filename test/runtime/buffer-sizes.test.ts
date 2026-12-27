// The buffer sets of a program (SPEC.md section 9, WebGPU pipeline, Buffer sizes): which set a run uses, when it is
// made and freed, and what happens to every run when making one fails. A fake device that holds data and refuses
// destroyed buffers stands in for WebGPU, so this runs without an adapter; test/gpu/buffer-sizes.test.ts compares the
// sets with one full set on a real one.

import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vite-plus/test'
import type { FeatureRows, Head, ModelDefinition } from '../../src/types.ts'
import { plan } from '../../src/kit/plan.ts'
import { createProgram, type Program, type ProgramOptions } from '../../src/runtime/program.ts'
import type { EncodedTable } from '../../src/runtime/table.ts'
import { openWebGpuTarget } from '../../src/runtime/webgpu.ts'
import { loadModel } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { seededWeights, wideModel } from './model.ts'

interface FakeBuffer {
  readonly label: string
  readonly size: number
  readonly data: Uint8Array
  /** Made while memory was out, so work on it is an error. */
  readonly invalid: boolean
  destroyed: boolean
}

interface Conditions {
  /** Buffers of more bytes than this are out of memory. */
  memory?: number
  /** Buffers that are out of memory whatever their size. */
  refuses?: (label: string, size: number) => boolean
  /** Creating the temp buffer throws. */
  throws?: boolean
  /** Every map rejects, as on a lost device. */
  lost?: boolean
}

type Work = () => void

/** One pass copies the input to the output. Maps settle a macrotask after the submit, or when `release` is called. */
function fakeDevice(conditions: Conditions, limits: object | undefined, hold = false) {
  const buffers: FakeBuffer[] = []
  const scopes: { filter: string; message?: string }[] = []
  const held: Work[] = []
  const report = (filter: string, message: string) => {
    const scope = scopes.findLast((entry) => entry.filter === filter)
    if (scope === undefined) throw new Error(`no ${filter} scope for: ${message}`)
    scope.message ??= message
  }
  let queue: Work[] = []
  const usable = (used: readonly FakeBuffer[]) => {
    for (const buffer of used) if (buffer.destroyed) throw new Error(`${buffer.label} was destroyed before its use`)
    const invalid = used.find((buffer) => buffer.invalid)
    if (invalid) report('validation', `invalid ${invalid.label}`)
    return invalid === undefined
  }
  const device = {
    limits,
    lost: new Promise(() => undefined),
    adapterInfo: { vendor: 'fake' },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: ({ entries }: { entries: { resource: { buffer: FakeBuffer } }[] }) =>
      entries.map(({ resource }) => resource.buffer),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipelineAsync: () => Promise.resolve({}),
    pushErrorScope: (filter: string) => void scopes.push({ filter }),
    popErrorScope: () => {
      const message = scopes.pop()?.message
      return Promise.resolve(message === undefined ? null : { message })
    },
    queue: {
      writeBuffer: (buffer: FakeBuffer, _at: number, data: ArrayBuffer, from: number, bytes: number) => {
        if (bytes === undefined || !usable([buffer])) return
        buffer.data.set(new Uint8Array(data, from, bytes))
      },
      submit: () => {
        for (const work of queue) work()
      },
    },
    createCommandEncoder: () => {
      queue = []
      let bound: readonly FakeBuffer[] = []
      return {
        beginComputePass: () => ({
          setPipeline: () => undefined,
          setBindGroup: (_group: number, group: readonly FakeBuffer[]) => void (bound = group),
          dispatchWorkgroups: () => {
            const [, , input, output] = bound
            if (!input || !output) throw new Error('nothing is bound')
            queue.push(() => {
              if (usable(bound)) output.data.set(input.data.subarray(0, output.size))
            })
          },
          end: () => undefined,
        }),
        copyBufferToBuffer: (from: FakeBuffer, _at: number, to: FakeBuffer, _to: number, size: number) => {
          queue.push(() => {
            if (usable([from, to])) to.data.set(from.data.subarray(0, size))
          })
        },
        finish: () => ({}),
      }
    },
    createBuffer: ({ label, size }: { label: string; size: number }) => {
      if (conditions.throws === true && label === 'temp') throw new Error('no temp')
      const invalid = size > (conditions.memory ?? Infinity) || conditions.refuses?.(label, size) === true
      if (invalid) report('out-of-memory', `no memory for ${label}`)
      const buffer = {
        label,
        size,
        data: new Uint8Array(size),
        invalid,
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
        mapAsync: async () => {
          await new Promise<void>((resolve) => (hold ? held.push(resolve) : setImmediate(resolve)))
          if (conditions.lost === true) throw new Error('map failed')
        },
        getMappedRange: (from: number, bytes: number) => buffer.data.slice(from, from + bytes).buffer,
        unmap: () => undefined,
      }
      buffers.push(buffer)
      return buffer
    },
  }
  const live = (label?: string) =>
    buffers.filter((buffer) => !buffer.destroyed && (label === undefined || buffer.label === label))
  const sizes = (label: string) => live(label).map(({ size }) => size / 4)
  const release = () => {
    for (const settle of held.splice(0)) settle()
  }
  return { device, buffers, live, sizes, scopes, release }
}

const AMPLE = { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 27 }
const set = (tokens: number) => ({ inputLength: tokens, scratchLength: tokens, maxOutputLength: tokens })
const tick = () => new Promise((resolve) => setImmediate(resolve))

/** A program of sets for 8, 64 and 512 tokens. `run(n, k)` resolves to 'ok' when it gets its own `n` values back. */
async function programOn(conditions: Conditions = {}, hold = false, batch = false) {
  const fake = fakeDevice(conditions, AMPLE, hold)
  const pass = { label: 'copy', code: '', dispatch: () => [1, 1, 1] as const }
  const options: ProgramOptions = {
    weights: new Float32Array(4),
    ops: [[pass]],
    ...set(512),
    short: [set(8), set(64)],
    ...(batch && { batch: { inputWidth: 1, maxWidth: 1 } }),
  }
  // The fake has only what the program calls, so it goes in past the GPUDevice type.
  const program: Program = await Reflect.apply(createProgram, undefined, [fake.device, options])
  let calls = 0
  const run = async (n: number) => {
    calls += 1
    const input = Float32Array.from({ length: n }, (_, t) => calls * 1000 + t)
    try {
      const output = await program.run(input, n, n)
      return output.length === n && output.every((value, t) => value === input[t]) ? 'ok' : 'other values'
    } catch (error) {
      return error instanceof Error ? error.message : String(error)
    }
  }
  return { ...fake, program, run }
}

describe('the buffer sets of a program', { timeout: 10_000 }, () => {
  it('makes the smallest set at load and another one for the first run that needs it, once', async () => {
    const { run, sizes, live, program } = await programOn()
    expect(sizes('input')).toEqual([8])
    for (const n of [0, 1, 8]) expect(await run(n)).toBe('ok')
    expect(sizes('scratch a')).toEqual([8])
    expect(await run(512)).toBe('ok')
    expect(sizes('scratch a')).toEqual([8, 512])
    for (const n of [3, 9, 64, 65, 0, 512, 1, 64]) expect(await run(n)).toBe('ok')
    for (const label of ['input', 'scratch a', 'scratch b', 'temp', 'readback'])
      expect(sizes(label)).toEqual(expect.arrayContaining([8, 512, 64]))
    expect(live()).toHaveLength(2 + 3 * 5)
    await program.destroy()
    expect(live()).toEqual([])
  })

  it('frees and moves nothing while runs of other sets are in flight, and gives each run its own output', async () => {
    const { run, release, live, buffers, program } = await programOn({}, true)
    const lengths = [8, 65, 2, 512, 9, 0, 64, 300, 1, 512]
    const runs = lengths.map((n) => run(n))
    expect(buffers.some((buffer) => buffer.destroyed)).toBe(false)
    const destroying = program.destroy()
    await tick()
    expect(buffers.some((buffer) => buffer.destroyed)).toBe(false)
    release()
    expect(await Promise.all(runs)).toEqual(lengths.map(() => 'ok'))
    await destroying
    expect(live()).toEqual([])
  })

  it('fails only the runs of a set that has no memory, frees it, and never tries it again', async () => {
    const conditions: Conditions = { memory: 64 * 4 }
    const { run, sizes, live, buffers, scopes, program } = await programOn(conditions)
    const lengths = [8, 512, 3, 65, 64, 1, 0]
    const outcomes = await Promise.all(lengths.map((n) => run(n)))
    // The run of 65 tokens needs the set that the run of 512 could not make.
    const refusal = 'no buffers for the run: out-of-memory: no memory for input'
    expect([outcomes[1], outcomes[3]]).toEqual([refusal, refusal])
    expect(outcomes.filter((_, k) => k !== 1 && k !== 3)).toEqual(['ok', 'ok', 'ok', 'ok', 'ok'])
    expect(live().some((buffer) => buffer.invalid)).toBe(false)
    expect(sizes('input')).toEqual([8, 64])
    expect(scopes).toEqual([])
    delete conditions.memory
    const made = buffers.length
    expect(await Promise.all([run(512), run(65), run(2), run(64)])).toEqual([refusal, refusal, 'ok', 'ok'])
    expect(buffers).toHaveLength(made)
    await program.destroy()
    expect(live()).toEqual([])
  })

  it('tries no larger set after one that failed, and leaves a larger one it has to its own lengths', async () => {
    const conditions: Conditions = { memory: 8 * 4 }
    const first = await programOn(conditions)
    expect(await first.run(64)).toMatch(/^no buffers for the run/)
    const made = first.buffers.length
    expect(await first.run(512)).toMatch(/^no buffers for the run/)
    expect(first.buffers).toHaveLength(made)

    delete conditions.memory
    const second = await programOn(conditions)
    expect(await second.run(512)).toBe('ok')
    conditions.memory = 8 * 4
    expect(await second.run(64)).toMatch(/^no buffers for the run/)
    delete conditions.memory
    expect(await Promise.all([second.run(64), second.run(512), second.run(8)])).toEqual([
      'no buffers for the run: out-of-memory: no memory for input',
      'ok',
      'ok',
    ])
  })

  it('keeps the original error for a larger set when a smaller set fails later', async () => {
    const conditions: Conditions = {}
    const { run } = await programOn(conditions)
    conditions.refuses = (label) => label === 'temp'
    const refusal = 'no buffers for the run: out-of-memory: no memory for temp'
    expect(await run(512)).toBe(refusal)
    conditions.refuses = (label) => label === 'input'
    expect(await run(64)).toBe('no buffers for the run: out-of-memory: no memory for input')
    expect(await run(512)).toBe(refusal)
  })

  it('refuses overlapping runs that could share a batch like the same runs alone', async () => {
    const conditions: Conditions = { refuses: (label, size) => label === 'scratch a' && size > 8 * 4 }
    const { run, program, live } = await programOn(conditions, false, true)
    const refusal = 'no buffers for the run: out-of-memory: no memory for scratch a'
    const lengths = [20, 20, 20, 9, 9, 20]
    // First while the failure is not known yet, then after it.
    for (let again = 0; again < 2; again++) {
      expect(await Promise.all(lengths.map((n) => run(n)))).toEqual(lengths.map(() => refusal))
      expect(await run(20)).toBe(refusal)
    }
    await program.destroy()
    expect(live()).toEqual([])
  })

  it.each([false, true])(
    'gives overlapping runs one readback buffer when there is no second, batch %s',
    async (batch) => {
      const conditions: Conditions = {}
      const { run, program, live } = await programOn(conditions, false, batch)
      expect(await run(64)).toBe('ok')
      conditions.refuses = (label) => label.includes('readback')
      const lengths = [8, 3, 3, 64, 0, 64, 5, 64, 3]
      expect(await Promise.all(lengths.map((n) => run(n)))).toEqual(lengths.map(() => 'ok'))
      expect(live().some((buffer) => buffer.invalid && !buffer.label.startsWith('batch'))).toBe(false)
      await program.destroy()
      expect(live()).toEqual([])
    },
  )

  it('gives up a set whose only readback buffer a failed run freed, when it cannot be replaced', async () => {
    const conditions: Conditions = { lost: true }
    const { run, buffers, program, live } = await programOn(conditions)
    expect(await run(64)).toBe('map failed')
    conditions.lost = false
    conditions.refuses = (label) => label === 'readback'
    const refusal = 'no buffers for the run: out-of-memory: no memory for readback'
    expect(await run(64)).toBe(refusal)
    const made = buffers.length
    expect(await Promise.all([run(64), run(512), run(8)])).toEqual([refusal, refusal, 'ok'])
    expect(buffers).toHaveLength(made)
    await program.destroy()
    expect(live()).toEqual([])
  })

  it('frees what it made when making a set throws, and stays usable', async () => {
    const conditions: Conditions = {}
    const { run, sizes, live, scopes, program } = await programOn(conditions)
    conditions.throws = true
    expect(await Promise.all([run(9), run(8)])).toEqual(['no buffers for the run: Error: no temp', 'ok'])
    expect(sizes('input')).toEqual([8])
    expect(scopes).toEqual([])
    conditions.throws = false
    expect(await run(9)).toBe('no buffers for the run: Error: no temp')
    expect(await run(8)).toBe('ok')
    await program.destroy()
    expect(live()).toEqual([])
  })

  it('settles every run when the device is lost while a set is made', async () => {
    const conditions: Conditions = { lost: true }
    const { run, live, program } = await programOn(conditions)
    const lengths = [8, 512, 64, 3, 512]
    expect(await Promise.all(lengths.map((n) => run(n)))).toEqual(lengths.map(() => 'map failed'))
    await program.destroy()
    expect(live()).toEqual([])
  })
})

/** Buffer sizes are multiples of 16 bytes. */
const rounded = (elements: number) => Math.ceil(elements / 4) * 4

const tag: Head = { kind: 'tag', labels: ['a', 'b', 'c'] }
const retrieve: Head = { kind: 'retrieve', size: 8 }

/** Opens a model of `slots` 2 and `maxWidth` 16 on the fake device, and runs it once per length. */
async function modelOn(head: Head, max: number, limits: object | undefined, rows?: number, conditions = {}) {
  const modelPlan = plan({
    name: 'sets',
    input: { kind: 'tokens', max, rows: [{ kind: 'shape' }] },
    net: [{ kind: 'embed', size: 16 }],
    head,
    quant: { kind: 'int6', qatFrom: 0.7 },
  })
  const fake = fakeDevice(conditions, limits)
  const table: EncodedTable | undefined =
    rows === undefined ? undefined : { ids: [], vectors: new Float32Array(rows * 8), rows, size: 8 }
  const target = { kind: 'device', device: fake.device }
  const opened: Awaited<ReturnType<typeof openWebGpuTarget>> = await Reflect.apply(openWebGpuTarget, undefined, [
    target,
    modelPlan,
    new Float32Array(modelPlan.size),
    table,
  ])
  const { slots } = modelPlan
  const run = async (count: number) => {
    const input: FeatureRows = { rows: new Int32Array(count * slots), count, slots }
    return (await opened[1]?.backend.run(input))?.[0]?.code
  }
  return { ...fake, error: opened[0], run }
}

describe('the buffer sets of a model', { timeout: 10_000 }, () => {
  it.each<[string, Head, number, number | undefined, number[]]>([
    ['one set up to 512 tokens', tag, 512, undefined, [512]],
    ['an eighth, rounded up', tag, 513, undefined, [65, 513]],
    ['down to 512 or fewer', tag, 65_535, undefined, [128, 1024, 8192, 65_535]],
    ['none a table would keep large', retrieve, 65_535, 16_385, [8192, 65_535]],
    ['one set for a table larger than them all', retrieve, 4096, 70_000, [4096]],
  ])('%s', async (_name, head, max, rows, capacities) => {
    const { error, run, sizes, buffers } = await modelOn(head, max, AMPLE, rows)
    expect(error).toBeUndefined()
    const inputs = capacities.map((tokens) => rounded(tokens * 2))
    expect(sizes('input')).toEqual(inputs.slice(0, 1))
    for (const n of capacities) expect(await run(n)).toBeUndefined()
    // One token more than a set holds needs the next one.
    for (const n of capacities.slice(0, -1)) expect(await run(n + 1)).toBeUndefined()
    expect(sizes('input')).toEqual(inputs)
    const scratch = capacities.map((tokens) => rounded(Math.max(tokens * 16, rows ?? 0)))
    for (const label of ['scratch a', 'scratch b', 'temp']) expect(sizes(label)).toEqual(scratch)
    const outputs = capacities.map((tokens) => rounded(rows ?? tokens * 3))
    expect(sizes('readback')).toEqual(outputs)
    expect(buffers.some((buffer) => buffer.destroyed)).toBe(false)
  })

  it.each<[string, object | undefined]>([
    ['maxBufferSize', { ...AMPLE, maxBufferSize: 4096 * 16 * 4 - 1 }],
    ['maxStorageBufferBindingSize', { ...AMPLE, maxStorageBufferBindingSize: 4096 * 16 * 4 - 1 }],
    ['no limits', undefined],
  ])('makes only the set for input.max at load when it is over %s', async (_name, limits) => {
    const { sizes, run } = await modelOn(tag, 4096, limits)
    expect(sizes('scratch a')).toEqual([4096 * 16])
    expect(await run(1)).toBeUndefined()
    expect(sizes('scratch a')).toEqual([4096 * 16])
  })

  it('fails the load with the error of the device when it refuses the longest input', async () => {
    const limits = { ...AMPLE, maxBufferSize: 100_000 }
    const { error } = await modelOn(tag, 4096, limits, undefined, { memory: 100_000 })
    expect(error).toMatchObject({
      code: 'RUN_GPU_FAILED',
      message: 'WebGPU setup failed: the model pipeline failed out-of-memory: no memory for scratch a',
    })
  })

  it('fails the load when it cannot make the first readback buffer', async () => {
    const { error } = await modelOn(tag, 4096, AMPLE, undefined, { refuses: (label: string) => label === 'readback' })
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('no memory for readback') })
  })

  it('returns RUN_GPU_FAILED for a long run without memory and still runs short ones', async () => {
    const { error, run } = await modelOn(tag, 4096, AMPLE, undefined, { memory: 100_000 })
    expect(error).toBeUndefined()
    expect(await Promise.all([10, 4000, 512, 0].map((n) => run(n)))).toEqual([
      undefined,
      'RUN_GPU_FAILED',
      undefined,
      undefined,
    ])
  })
})

const textOf = (tokens: number) => Array.from({ length: tokens }, (_, t) => ['one', 'two', 'six'][t % 3]).join(' ')

describe('a run that gets no buffers', { timeout: 10_000 }, () => {
  // The fake copies the feature rows, which are no logits a head can decode, so runs on it read the raw output.
  // Sets for 512 and 4096 tokens; a run of 190 tokens or more reaches the threshold of `auto`.
  const definition = { ...wideModel, input: { ...wideModel.input, max: 4096 } }
  const { bytes } = seededWeights(definition)
  const load = async (backend: 'auto' | 'webgpu', conditions: Conditions, hold = false) => {
    const fake = fakeDevice(conditions, AMPLE, hold)
    const loss: { report?: (info: object) => void } = {}
    const lost = new Promise<object>((resolve) => {
      loss.report = resolve
    })
    const device: GPUDevice = Object.assign(Object.create(null), fake.device, { lost })
    return { ...fake, loss, model: await loadModel(bytes, { backend, device }) }
  }
  const onCpu = async (tokens: number) => (await loadModel(bytes, { backend: 'cpu' })).run(textOf(tokens))

  it.each([{ memory: 2 ** 22 }, { throws: true }])('auto runs it on the CPU and says why, %o', async (failure) => {
    const conditions: Conditions = {}
    const { model, buffers, live } = await load('auto', conditions)
    Object.assign(conditions, failure)
    expect(await model.run(textOf(600))).toEqual(await onCpu(600))
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: expect.stringMatching(/"no WebGPU buffers for this length": no buffers for the run: .*no (memory|temp)/),
    })
    expect(live().some((buffer) => buffer.invalid)).toBe(false)
    const made = buffers.length
    expect((await runLogits(model, textOf(300)))[0]).toBeUndefined()
    expect(model.inspect().backend).toBe('webgpu')
    expect(buffers).toHaveLength(made)
    // The memory is back, but the length is not tried again.
    delete conditions.memory
    delete conditions.throws
    for (const tokens of [4096, 513]) {
      expect(await model.run(textOf(tokens))).toEqual(await onCpu(tokens))
      expect(model.inspect().backend).toBe('cpu')
    }
    expect(buffers).toHaveLength(made)
    await model.destroy()
    expect(live()).toEqual([])
  })

  it('auto runs it on the CPU when the model has a larger set', async () => {
    const larger = { ...wideModel, input: { ...wideModel.input, max: 8192 } }
    const weights = seededWeights(larger).bytes
    const conditions: Conditions = {}
    const { device } = fakeDevice(conditions, AMPLE)
    const target: GPUDevice = Object.assign(Object.create(null), device)
    const model = await loadModel(weights, { backend: 'auto', device: target })
    const cpu = await loadModel(weights, { backend: 'cpu' })
    expect((await runLogits(model, textOf(8000)))[0]).toBeUndefined()
    expect(model.inspect().backend).toBe('webgpu')
    conditions.refuses = (label) => label === 'temp'
    for (let again = 0; again < 2; again++) {
      expect(await model.run(textOf(600))).toEqual(await cpu.run(textOf(600)))
      expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('no memory for temp') })
    }
    await model.destroy()
  })

  it('auto stays on the CPU when the load cannot make the first readback buffer', async () => {
    const { model } = await load('auto', { refuses: (label) => label === 'readback' })
    expect(await model.run(textOf(300))).toEqual(await onCpu(300))
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('WebGPU failed to start') })
  })

  it('webgpu returns RUN_GPU_FAILED for it and still runs shorter inputs', async () => {
    const { model } = await load('webgpu', { memory: 2 ** 22 })
    for (let again = 0; again < 2; again++) {
      expect((await model.run(textOf(600)))[0]).toMatchObject({
        code: 'RUN_GPU_FAILED',
        message: expect.stringContaining('out-of-memory: no memory for scratch a'),
      })
      expect((await runLogits(model, textOf(300)))[0]).toBeUndefined()
    }
    expect(model.inspect().backend).toBe('webgpu')
  })

  it('auto gives overlapping runs of that length the CPU result and leaves the others on WebGPU', async () => {
    const { model, release, live, buffers } = await load('auto', { memory: 2 ** 22 }, true)
    const lengths = [300, 600, 301, 4096, 5, 300, 700]
    const runs = lengths.map((tokens) => runLogits(model, textOf(tokens)))
    const long = await Promise.all([runs[1], runs[3], runs[6]])
    expect(long).toEqual(
      await Promise.all(
        [600, 4096, 700].map(async (tokens) => runLogits(await loadModel(bytes, { backend: 'cpu' }), textOf(tokens))),
      ),
    )
    // The short runs are still in flight, on buffers that the failure did not free.
    expect(live('scratch a')).toHaveLength(1)
    const destroying = model.destroy()
    const timer = setInterval(release)
    expect((await Promise.all(runs)).map(([error]) => error)).toEqual(lengths.map(() => undefined))
    await destroying
    clearInterval(timer)
    // One set was tried, however many runs needed it.
    expect(buffers.filter(({ label, invalid }) => label === 'scratch a' && invalid)).toHaveLength(1)
    expect(live()).toEqual([])
  })

  it('reports the choice of the latest run when an earlier one falls back after it started', async () => {
    const { model } = await load('auto', { memory: 2 ** 22 })
    await Promise.all([model.run(textOf(600)), runLogits(model, textOf(300))])
    expect(model.inspect()).toMatchObject({ backend: 'webgpu', reason: expect.stringContaining('* 300 tokens') })
  })

  it('auto returns RUN_GPU_FAILED when the device is lost instead', async () => {
    const conditions: Conditions = {}
    const { model, loss } = await load('auto', conditions)
    Object.assign(conditions, { lost: true, memory: 2 ** 22 })
    const run = model.run(textOf(600))
    loss.report?.({ reason: 'unknown', message: 'gone' })
    expect((await run)[0]).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('gone') })
    expect((await model.run(textOf(600)))[0]?.code).toBe('RUN_GPU_FAILED')
  })
})

setFlagsFromString('--expose-gc')
const exposeGc: unknown = runInNewContext('gc')

async function collectGarbage(): Promise<void> {
  if (typeof exposeGc !== 'function') throw new Error('gc is not exposed')
  for (let k = 0; k < 3; k++) {
    await new Promise((resolve) => setImmediate(resolve))
    exposeGc()
  }
}

describe('CPU runtime buffer sizing and release', () => {
  const largeMax: ModelDefinition = {
    name: 'large-max-cpu',
    input: {
      kind: 'tokens',
      max: 65535,
      rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 4 }],
    },
    net: [
      { kind: 'embed', size: 64 },
      { kind: 'biScan', size: 128 },
    ],
    head: { kind: 'tag', labels: ['a', 'b', 'c', 'd'] },
    budgets: { brotliBytes: 1e9, macsPerToken: 1e9 },
  }
  const largeBytes = seededWeights(largeMax, 21).bytes

  it('allocates no CPU scratch or previous buffers on backend webgpu', async () => {
    const fake = fakeDevice({}, AMPLE)
    const device: GPUDevice = Object.assign(Object.create(null), fake.device)
    await collectGarbage()
    const before = process.memoryUsage().arrayBuffers
    const model = await loadModel(largeBytes, { backend: 'webgpu', device })
    await collectGarbage()
    // Full input.max CPU buffers would be ~130 MiB; webgpu holds only the decoded weights (~0.2 MiB) plus small fake GPU buffers.
    expect(process.memoryUsage().arrayBuffers - before).toBeLessThan(8 * 1024 * 1024)
    await model.destroy()
    expect(model.inspect().backend).toBe('webgpu')
  })

  it('grows CPU buffers on demand for large input.max, matches a fresh model, and releases them on destroy', async () => {
    await collectGarbage()
    const before = process.memoryUsage().arrayBuffers
    const model = await loadModel(largeBytes, { backend: 'cpu' })
    await collectGarbage()
    const atLoad = process.memoryUsage().arrayBuffers - before
    expect(atLoad).toBeLessThan(2 * 1024 * 1024)

    const shortText = textOf(16)
    const [shortErr, shortOut] = await model.run(shortText)
    expect(shortErr).toBeUndefined()
    expect(shortOut).toHaveLength(16)
    await collectGarbage()
    expect(process.memoryUsage().arrayBuffers - before).toBeLessThan(2 * 1024 * 1024)

    // Grow through larger lengths and shrink back, verifying exact parity with a fresh model.
    const inputs = [textOf(64), textOf(256), textOf(256), textOf(1024), textOf(32)]
    const outputs = await Promise.all(inputs.map((input) => model.run(input)))
    for (const [index, input] of inputs.entries()) {
      const fresh = await loadModel(largeBytes, { backend: 'cpu' })
      expect(outputs[index]).toEqual(await fresh.run(input))
      await fresh.destroy()
    }
    await collectGarbage()
    const beforeDestroy = process.memoryUsage().arrayBuffers - before
    expect(beforeDestroy).toBeGreaterThan(2 * 1024 * 1024)

    // Destroying releases rowsBuf, cpuScratch and previous even while the caller still holds `model`.
    await model.destroy()
    await collectGarbage()
    expect(process.memoryUsage().arrayBuffers - before).toBeLessThan(2 * 1024 * 1024)
    expect(model.inspect().backend).toBe('cpu')
  })

  it('reuses CPU buffers without ArrayBuffer churn on short auto-mode runs', async () => {
    const fake = fakeDevice({}, AMPLE)
    const device: GPUDevice = Object.assign(Object.create(null), fake.device, {
      adapterInfo: { vendor: 'apple', architecture: 'metal-3' },
    })
    const model = await loadModel(largeBytes, { backend: 'auto', device })
    const inputs = ['alpha', 'beta', 'gamma', 'delta'].map((word) => Array.from({ length: 32 }, () => word).join(' '))
    // Warm up reusable rowsBuf, cpuScratch and previous.rows.
    for (const input of inputs) expect((await model.run(input))[0]).toBeUndefined()
    await collectGarbage()
    const before = process.memoryUsage().arrayBuffers
    for (let i = 0; i < 20; i++) expect((await model.run(inputs[i % inputs.length]!))[0]).toBeUndefined()
    // Zero per-run ArrayBuffer allocations on the synchronous auto CPU path.
    expect(process.memoryUsage().arrayBuffers - before).toBe(0)
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('* 32 tokens') })
    await model.destroy()
  })
})
