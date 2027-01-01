// Batches of overlapping runs (SPEC.md section 9, WebGPU pipeline): what shares a submit, what is held in memory and
// what happens when a batch fails. A fake device whose passes copy the input to the output stands in for WebGPU, so
// this runs without an adapter; test/gpu/batch.test.ts compares batches with single runs on a real one.

import { describe, expect, it } from 'vite-plus/test'
import { createProgram, MAX_RUNS_IN_FLIGHT, type Program, type ProgramOptions } from '../../src/runtime/program.ts'

interface FakeBuffer {
  readonly label: string
  readonly size: number
  readonly data: ArrayBuffer
  destroyed: boolean
}

interface Failures {
  /** The first scope of each batch submit reports a validation error, and its readback never settles. */
  batchScope?: boolean
  /** Mapping a batch readback rejects. */
  batchMap?: boolean
  /** Reading a mapped batch readback throws. */
  batchRange?: boolean
  /** Every map rejects, as on a lost device. */
  lost?: boolean
  /** The single run whose first input element is this fails in its scope. */
  input?: number
}

function fakeDevice(fail: Failures) {
  const buffers: FakeBuffer[] = []
  const submits: ('run' | 'batch')[] = []
  const flying = { now: 0, most: 0 }
  const labelled = (label: string) => buffers.find((buffer) => buffer.label === label && !buffer.destroyed)
  let scopes = 0
  let scopeError: string | undefined
  let copied: { from: 'run' | 'batch'; to: FakeBuffer; size: number } | undefined
  const device = {
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({}),
    pushErrorScope: () => {
      scopes += 1
    },
    popErrorScope: () => {
      scopes -= 1
      const message = scopeError
      scopeError = undefined
      return Promise.resolve(message === undefined ? null : { message })
    },
    queue: {
      writeBuffer: (
        buffer: FakeBuffer,
        offset: number,
        data: ArrayBuffer | ArrayBufferView,
        at = 0,
        length?: number,
      ) => {
        // Element counts for a view, bytes for an ArrayBuffer, as in WebGPU; every view here has 4-byte elements.
        const bytes = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset + at * 4, length === undefined ? data.byteLength : length * 4)
          : new Uint8Array(data, at, length)
        new Uint8Array(buffer.data).set(bytes, offset)
      },
      submit: () => {
        if (copied === undefined) throw new Error('nothing to copy')
        const { from, to, size } = copied
        const source = labelled(from === 'batch' ? 'batch input' : 'input')
        if (source === undefined || to.destroyed) throw new Error('the run uses a destroyed buffer')
        new Uint8Array(to.data).set(new Uint8Array(source.data, 0, size))
        submits.push(from)
        flying.now += 1
        flying.most = Math.max(flying.most, flying.now)
        if (from === 'batch' && fail.batchScope === true) scopeError = 'bad batch'
        if (from === 'run' && new Float32Array(source.data)[0] === fail.input) scopeError = 'bad run'
      },
    },
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: () => undefined,
        end: () => undefined,
      }),
      copyBufferToBuffer: (_from: FakeBuffer, _at: number, to: FakeBuffer, _to: number, size: number) => {
        copied = { from: to.label === 'batch readback' ? 'batch' : 'run', to, size }
      },
      finish: () => ({}),
    }),
    createBuffer: ({ label, size }: { label: string; size: number }) => {
      const buffer = {
        label,
        size,
        data: new ArrayBuffer(size),
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
        mapAsync: async () => {
          await new Promise((resolve) => setImmediate(resolve))
          flying.now -= 1
          if (label === 'batch readback' && fail.batchScope === true) await new Promise(() => undefined)
          if (fail.lost === true || (label === 'batch readback' && fail.batchMap === true))
            throw new Error('map failed')
        },
        getMappedRange: (from: number, length: number) => {
          if (label === 'batch readback' && fail.batchRange === true) throw new Error('no range')
          return buffer.data.slice(from, from + length)
        },
        unmap: () => undefined,
      }
      buffers.push(buffer)
      return buffer
    },
  }
  return { device, buffers, submits, flying, openScopes: () => scopes }
}

const MAX_TOKENS = 16
const pass = { label: 'copy', code: '', dispatch: () => [1, 1, 1] as const }

/** A program on the fake device. `run(k)` puts `k` through and resolves to `k` when the output is its own input. */
async function programOn(fail: Failures = {}) {
  const fake = fakeDevice(fail)
  const options: ProgramOptions = {
    weights: new Float32Array(4),
    ops: [[pass]],
    inputLength: MAX_TOKENS,
    scratchLength: MAX_TOKENS,
    maxOutputLength: MAX_TOKENS,
    batch: { inputWidth: 1, maxWidth: 32 },
  }
  // The fake has only what the program calls, so it goes in past the GPUDevice type.
  const program: Program = await Reflect.apply(createProgram, undefined, [fake.device, options])
  const run = async (k: number) => {
    const n = 1 + (k % MAX_TOKENS)
    const input = Float32Array.from({ length: n }, (_, t) => k + t / 32)
    try {
      const output = await program.run(input, n, n)
      return output.every((value, t) => value === input[t]) && output.length === n ? k : `run ${k} got other bits`
    } catch (error) {
      return error instanceof Error ? error.message : String(error)
    }
  }
  const burst = (count: number) => Promise.all(Array.from({ length: count }, (_, k) => run(k)))
  const live = () => fake.buffers.filter((buffer) => !buffer.destroyed)
  return { ...fake, program, run, burst, live }
}

const upTo = (count: number) => Array.from({ length: count }, (_, k) => k)

describe('batches of overlapping runs', () => {
  it('makes nothing for batches while runs go one at a time', async () => {
    const on = await programOn()
    const before = on.buffers.length
    for (let k = 0; k < 5; k++) expect(await on.run(k)).toBe(k)
    expect(on.submits).toEqual(upTo(5).map(() => 'run'))
    expect(on.buffers.slice(before)).toEqual([])
  })

  it('starts the first run of a tick at once and puts the rest in one submit', async () => {
    const on = await programOn()
    const runs = on.burst(100)
    expect(on.submits).toEqual(['run'])
    expect(await runs).toEqual(upTo(100))
    expect(on.submits).toEqual(['run', 'batch'])
    // Two overlapping runs have one left to put in a batch, which goes alone.
    on.submits.length = 0
    expect(await on.burst(2)).toEqual([0, 1])
    expect(on.submits).toEqual(['run', 'run'])
    await on.program.destroy()
    expect(on.live()).toEqual([])
  })

  it('holds a bounded number of buffers and submits through a burst of 10,000 runs', async () => {
    const on = await programOn()
    expect(await on.burst(10_000)).toEqual(upTo(10_000))
    expect(on.flying.most).toBeLessThanOrEqual(MAX_RUNS_IN_FLIGHT)
    const bytes = on.live().reduce((sum, { size }) => sum + size, 0)
    expect(await on.burst(10_000)).toEqual(upTo(10_000))
    expect(on.live().reduce((sum, { size }) => sum + size, 0)).toBe(bytes)
    expect(bytes).toBeLessThan(3 << 20)
    await on.program.destroy()
    expect(on.live()).toEqual([])
  })

  it('sizes the buffers for the largest batch so far', async () => {
    const on = await programOn()
    const batchBytes = () =>
      on
        .live()
        .filter(({ label }) => label.startsWith('batch '))
        .reduce((sum, { size }) => sum + size, 0)
    expect(await on.burst(9)).toEqual(upTo(9))
    const small = batchBytes()
    // 44 tokens: 64 in each of scratch a and b and 128 in temp, 32 floats each, and under 16 KiB for the rest.
    expect(small).toBeLessThan(256 * 32 * 4 + (16 << 10))
    expect(await on.burst(9)).toEqual(upTo(9))
    expect(batchBytes()).toBe(small)
    // The second batch of these is larger than the first, which is still in flight.
    const grown = await Promise.all([on.burst(9), Promise.resolve().then(() => on.burst(3000))])
    expect(grown).toEqual([upTo(9), upTo(3000)])
    const large = batchBytes()
    expect(large).toBeGreaterThan(small)
    expect(await on.burst(9)).toEqual(upTo(9))
    expect(batchBytes()).toBe(large)
    await on.program.destroy()
    expect(on.live()).toEqual([])
  })

  it.each(['batchScope', 'batchMap', 'batchRange'] as const)(
    'runs a batch that fails (%s) again one by one, so only the run at fault fails',
    async (failure) => {
      const fail: Failures = {}
      const on = await programOn(fail)
      expect(await on.burst(50)).toEqual(upTo(50))
      fail[failure] = true
      fail.input = 7
      const expected = upTo(50).map((k) => (k === 7 ? 'run failed out-of-memory: bad run' : k))
      expect(await on.burst(50)).toEqual(expected)
      expect(on.openScopes()).toBe(0)
      expect(on.live().map(({ label }) => label)).not.toContain('batch readback')
      // Batches are off for good.
      on.submits.length = 0
      expect(await on.burst(50)).toEqual(expected)
      expect(on.submits).toEqual(upTo(50).map(() => 'run'))
      await on.program.destroy()
      expect(on.live()).toEqual([])
    },
  )

  it('settles every run of a lost device', async () => {
    const fail: Failures = {}
    const on = await programOn(fail)
    const runs = on.burst(3000)
    fail.lost = true
    expect(new Set(await runs)).toEqual(new Set(['map failed']))
    await on.program.destroy()
    expect(on.live()).toEqual([])
  })

  it('destroy finishes the runs of the same tick, also when their batch fails', async () => {
    for (const batchMap of [false, true]) {
      const fail: Failures = {}
      const on = await programOn(fail)
      fail.batchMap = batchMap
      const runs = on.burst(3000)
      const destroying = on.program.destroy()
      await expect(on.program.run(new Float32Array(1), 1, 1)).rejects.toThrow('the program was destroyed')
      expect(await runs).toEqual(upTo(3000))
      await destroying
      expect(on.live()).toEqual([])
    }
  })

  it('rejects a run that does not fit before it reaches a batch', async () => {
    const on = await programOn()
    const runs = on.burst(20)
    await expect(on.program.run(new Float32Array(MAX_TOKENS + 1), 1, 1)).rejects.toThrow('the buffer holds 16')
    await expect(on.program.run(new Float32Array(1), 1, MAX_TOKENS + 1)).rejects.toThrow('exceeds the readback buffer')
    expect(await runs).toEqual(upTo(20))
  })
})
