// A program run (SPEC.md section 9, WebGPU pipeline): a failed run frees its readback buffer and pops each error
// scope it pushed once. A fake device stands in for WebGPU, so this runs without an adapter;
// test/gpu/program.test.ts runs the program on a real one.

import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vite-plus/test'
import type { WgslPass } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import {
  createProgram,
  MAX_IN_FLIGHT_MACS,
  MAX_RUNS_IN_FLIGHT,
  type Program,
  type ProgramOptions,
} from '../../src/runtime/program.ts'
import type { EncodedTable } from '../../src/runtime/table.ts'
import { openWebGpuTarget } from '../../src/runtime/webgpu.ts'
import type { Head } from '../../src/types.ts'

interface FakeBuffer {
  readonly label: string
  readonly size: number
  destroyed: boolean
  destroy(): void
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>
  getMappedRange(offset?: number, size?: number): ArrayBuffer
  unmap(): void
}

/** The ways a run can fail, each where a real device would report it. */
interface Failures {
  /** `queue.writeBuffer` throws on the input buffer. */
  write?: boolean
  /** Creating the readback buffer throws. */
  readback?: boolean
  /** `createCommandEncoder` throws. */
  encoder?: boolean
  /** `dispatchWorkgroups` throws. */
  dispatch?: boolean
  /** The run's scope reports a validation error. */
  validation?: boolean
  /** Popping the run's scope rejects. */
  pop?: boolean
  /** Mapping the readback buffer rejects. */
  map?: boolean
}

/**
 * A device whose every call succeeds except the ones `fail` breaks; a test changes `fail` between runs. It keeps a
 * real error scope stack: popping an empty one rejects, as WebGPU does. Records every buffer it creates and the
 * first element of every input written and every range mapped, and reads only inside the mapped range. With `holdMaps` a map waits until the test calls its entry in `maps`.
 */
function fakeDevice(fail: Failures, holdMaps = false) {
  const buffers: FakeBuffer[] = []
  const scopes: string[] = []
  const writes: number[] = []
  const maps: ((error?: Error) => void)[] = []
  const ranges: { offset: number; size: number }[] = []
  const counts = { pushes: 0, pops: 0 }
  let submitted = false
  const device = {
    lost: new Promise(() => undefined),
    adapterInfo: { vendor: 'fake' },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipelineAsync: () => Promise.resolve({}),
    pushErrorScope: (filter: string) => {
      counts.pushes += 1
      scopes.push(filter)
    },
    popErrorScope: () => {
      counts.pops += 1
      const filter = scopes.pop()
      if (filter === undefined) return Promise.reject(new Error('no error scope to pop'))
      if (!submitted || filter !== 'validation') return Promise.resolve(null)
      submitted = false
      if (fail.pop === true) return Promise.reject(new Error('pop failed'))
      return Promise.resolve(fail.validation === true ? { message: 'bad' } : null)
    },
    queue: {
      writeBuffer: (buffer: FakeBuffer, _offset: number, data: ArrayBufferLike) => {
        if (buffer.label !== 'input') return
        if (fail.write === true) throw new Error('write failed')
        writes.push(new Float32Array(data)[0] ?? 0)
      },
      submit: () => {
        submitted = true
      },
    },
    createCommandEncoder: () => {
      if (fail.encoder === true) throw new Error('encoder failed')
      return {
        beginComputePass: () => ({
          setPipeline: () => undefined,
          setBindGroup: () => undefined,
          dispatchWorkgroups: () => {
            if (fail.dispatch === true) throw new Error('dispatch failed')
          },
          end: () => undefined,
        }),
        copyBufferToBuffer: () => undefined,
        finish: () => ({}),
      }
    },
    createBuffer: (descriptor: { label: string; size: number }) => {
      if (fail.readback === true && descriptor.label === 'readback') throw new Error('readback failed')
      let range = { offset: 0, size: 0 }
      const buffer: FakeBuffer = {
        label: descriptor.label,
        size: descriptor.size,
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
        mapAsync: (_mode, offset = 0, size = descriptor.size - offset) => {
          if (offset + size > descriptor.size) return Promise.reject(new Error('map past the end'))
          range = { offset, size }
          ranges.push(range)
          if (fail.map === true) return Promise.reject(new Error('map failed'))
          if (!holdMaps) return Promise.resolve()
          return new Promise((resolve, reject) => {
            maps.push((error) => (error === undefined ? resolve() : reject(error)))
          })
        },
        getMappedRange: (offset = 0, size = descriptor.size - offset) => {
          if (offset < range.offset || offset + size > range.offset + range.size) throw new Error('range not mapped')
          return new ArrayBuffer(size)
        },
        unmap: () => undefined,
      }
      buffers.push(buffer)
      return buffer
    },
  }
  return { device, buffers, scopes, counts, writes, maps, ranges }
}

/** Waits, a macrotask at a time, until `done` holds. */
async function until(done: () => boolean) {
  while (!done()) await new Promise((resolve) => setTimeout(resolve, 0))
}

async function programOn(fail: Failures, holdMaps = false, extra: Partial<ProgramOptions> = {}) {
  const fake = fakeDevice(fail, holdMaps)
  const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
  const options: ProgramOptions = {
    weights: new Float32Array(4),
    ops: [[pass]],
    inputLength: 4,
    scratchLength: 8,
    maxOutputLength: 4,
    ...extra,
  }
  // The fake has only what the program calls, so it goes in past the GPUDevice type.
  const program: Program = await Reflect.apply(createProgram, undefined, [fake.device, options])
  const run = () =>
    program.run(new Float32Array(4), 1, 4).then(
      () => 'ok',
      (error: unknown) => (error instanceof Error ? error.message : String(error)),
    )
  return { ...fake, run, program }
}

const failures: readonly [keyof Failures, string][] = [
  ['write', 'write failed'],
  ['encoder', 'encoder failed'],
  ['dispatch', 'dispatch failed'],
  ['validation', 'run failed validation: bad'],
  ['pop', 'run failed while popping the validation scope: pop failed'],
  ['map', 'map failed'],
]

type Outcome = () => Promise<object>

/** Compiles one pass per entry on the fake device; `pipelines` settles each pass's pipeline by its label. */
function compile(pipelines: Record<string, Outcome>, wgslErrors: readonly string[] = []) {
  const fake = fakeDevice({})
  const device = {
    ...fake.device,
    createShaderModule: ({ label }: { label: string }) => {
      if (label === 'throws') throw new Error('module refused')
      const messages = wgslErrors.includes(label)
        ? [{ type: 'error', lineNum: 1, linePos: 2, message: 'bad WGSL' }]
        : []
      return { getCompilationInfo: () => Promise.resolve({ messages }) }
    },
    createComputePipelineAsync: ({ label }: { label: string }) => pipelines[label]?.(),
  }
  const passes: WgslPass[] = Object.keys(pipelines).map((label) => ({ label, code: '', dispatch: () => [1, 1, 1] }))
  const options: ProgramOptions = {
    weights: new Float32Array(4),
    ops: [passes],
    inputLength: 4,
    scratchLength: 4,
    maxOutputLength: 4,
  }
  const program: Promise<Program> = Reflect.apply(createProgram, undefined, [device, options])
  return { ...fake, program }
}

const compiled: Outcome = () => Promise.resolve({})
const refused =
  (message: string, reason: string, delay = 0): Outcome =>
  async () => {
    await new Promise((resolve) => setTimeout(resolve, delay))
    throw Object.assign(new Error(message), { reason })
  }

describe('a program compile', () => {
  it('pops every scope before it awaits the pipelines', async () => {
    let compiling = true
    const slow = new Promise<object>((resolve) => setTimeout(() => resolve({}), 5)).finally(() => (compiling = false))
    const { program, scopes, counts } = compile({ first: compiled, slow: () => slow })
    expect(scopes).toEqual([])
    expect(counts).toMatchObject({ pushes: 2, pops: 2 })
    expect(compiling).toBe(true)
    await (await program).destroy()
    expect(compiling).toBe(false)
  })

  it('reports the first failing pass in plan order, whichever fails first, and frees every buffer', async () => {
    const { program, buffers } = compile({
      good: compiled,
      slow: refused('slow failure', 'validation', 20),
      fast: refused('fast failure', 'internal'),
    })
    await expect(program).rejects.toThrow("pipeline 'slow' failed validation: slow failure")
    expect(buffers).toHaveLength(7)
    expect(buffers.every((buffer) => buffer.destroyed)).toBe(true)
  })

  it('names an internal pipeline failure and one without a reason', async () => {
    await expect(compile({ pass: refused('driver bug', 'internal') }).program).rejects.toThrow(
      "pipeline 'pass' failed internal: driver bug",
    )
    await expect(compile({ pass: () => Promise.reject(new TypeError('not a layout')) }).program).rejects.toThrow(
      "pipeline 'pass' failed: not a layout",
    )
  })

  it('reports the WGSL error of a pass whose pipeline also fails', async () => {
    const { program } = compile({ pass: refused('invalid module', 'validation') }, ['pass'])
    await expect(program).rejects.toThrow("WGSL compile failed in 'pass': 1:2 bad WGSL")
  })

  it('frees the buffers and pops its scopes when a module throws while other pipelines still compile', async () => {
    const { program, buffers, scopes } = compile({ failing: refused('late', 'validation'), throws: compiled })
    await expect(program).rejects.toThrow('module refused')
    expect(scopes).toEqual([])
    expect(buffers.every((buffer) => buffer.destroyed)).toBe(true)
    // The pass that fails after the load has settled must not become an unhandled rejection.
    await new Promise((resolve) => setTimeout(resolve, 5))
  })
})

describe('a program run', () => {
  it('needs its first readback buffer to start', async () => {
    await expect(programOn({ readback: true })).rejects.toThrow('readback failed')
  })

  it('reuses one readback across successful runs and frees it on destruction', async () => {
    const { run, buffers, scopes, counts, program } = await programOn({})
    const before = { ...counts }
    expect(await run()).toBe('ok')
    expect(scopes).toEqual([])
    expect({ pushes: counts.pushes - before.pushes, pops: counts.pops - before.pops }).toEqual({ pushes: 3, pops: 3 })
    expect(await run()).toBe('ok')
    const readbacks = buffers.filter((buffer) => buffer.label === 'readback')
    expect(readbacks).toHaveLength(1)
    expect(readbacks[0]?.destroyed).toBe(false)
    await program.destroy()
    expect(readbacks[0]?.destroyed).toBe(true)
  })

  it('maps only the bytes of its own output, also in a buffer a longer run used', async () => {
    const { program, buffers, ranges } = await programOn({})
    const lengths = [4, 1, 0, 3, 4]
    for (const length of lengths) expect(await program.run(new Float32Array(4), 1, length)).toHaveLength(length)
    expect(ranges).toEqual(lengths.map((length) => ({ offset: 0, size: length * 4 })))
    expect(buffers.filter((buffer) => buffer.label === 'readback')).toHaveLength(1)
    await program.destroy()
  })

  it('fails a run that asks for more than the readback buffer holds, before it submits', async () => {
    const { program, run, buffers, counts } = await programOn({})
    const before = { ...counts }
    await expect(program.run(new Float32Array(4), 1, 5)).rejects.toThrow('exceeds the readback buffer of 4')
    expect(counts).toEqual(before)
    expect(buffers.filter((buffer) => buffer.label === 'readback')).toHaveLength(1)
    expect(await run()).toBe('ok')
  })

  it('refuses a readback longer than the scratch buffer it copies from, before it creates a buffer', async () => {
    const { device, buffers } = fakeDevice({})
    const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
    const options = {
      weights: new Float32Array(4),
      ops: [[pass]],
      inputLength: 4,
      scratchLength: 4,
      maxOutputLength: 5,
    }
    await expect(Reflect.apply(createProgram, undefined, [device, options])).rejects.toThrow('the scratch buffer of 4')
    expect(buffers).toHaveLength(0)
  })

  it.each(failures)(
    'a run where %s fails keeps its error, frees the readback and pops each scope once',
    async (key, message) => {
      const fail: Failures = { [key]: true }
      const { run, buffers, scopes, counts } = await programOn(fail)
      const before = { ...counts }
      expect(await run()).toBe(message)
      expect(scopes).toEqual([])
      expect({ pushes: counts.pushes - before.pushes, pops: counts.pops - before.pops }).toEqual({ pushes: 3, pops: 3 })
      expect(buffers.filter((buffer) => buffer.label === 'readback').every((buffer) => buffer.destroyed)).toBe(true)

      // The device stays usable: the next run succeeds and leaves the stack as it found it.
      delete fail[key]
      expect(await run()).toBe('ok')
      expect(scopes).toEqual([])
      expect(counts.pops).toBe(counts.pushes)
    },
  )

  it('submits overlapping runs at once up to the limit, then in call order, and reuses their buffers', async () => {
    const { program, buffers, maps, writes } = await programOn({}, true)
    const count = 2 * MAX_RUNS_IN_FLIGHT + 3
    const order: number[] = []
    const runs = Array.from({ length: count }, async (_, k) => {
      await program.run(Float32Array.of(k), 1, 4)
      order.push(k)
    })
    expect(maps).toHaveLength(MAX_RUNS_IN_FLIGHT)
    for (let k = 0; k < count; k++) {
      await until(() => maps.length > k)
      maps[k]?.()
      await runs[k]
      expect(maps.length).toBeLessThanOrEqual(k + 1 + MAX_RUNS_IN_FLIGHT)
    }
    expect(order).toEqual(Array.from({ length: count }, (_, k) => k))
    expect(writes).toEqual(order)
    const readbacks = buffers.filter((buffer) => buffer.label === 'readback')
    expect(readbacks).toHaveLength(MAX_RUNS_IN_FLIGHT)
    await program.destroy()
    expect(buffers.every((buffer) => buffer.destroyed)).toBe(true)
  })

  it('keeps no logits of settled runs while an earlier run is still in flight', async () => {
    setFlagsFromString('--expose-gc')
    const collect: unknown = runInNewContext('gc')
    if (typeof collect !== 'function') throw new Error('no gc')
    const { program, maps } = await programOn({}, true)
    const stalled = program.run(Float32Array.of(0), 1, 4)
    const kept: WeakRef<Float32Array>[] = []
    for (let k = 1; k <= 20; k++) {
      const run = program.run(Float32Array.of(k), 1, 4)
      maps[k]?.()
      kept.push(new WeakRef(await run))
    }
    // A WeakRef holds its target until the end of the task that made it.
    await new Promise((resolve) => setTimeout(resolve, 0))
    collect()
    // The loop's last run may still sit in this function's frame.
    expect(kept.slice(0, -1).filter((logits) => logits.deref() !== undefined)).toHaveLength(0)
    maps[0]?.()
    await stalled
    await program.destroy()
  })

  it('frees only the readback of a run that fails among others in flight, and refills the pool', async () => {
    const { program, buffers, maps } = await programOn({}, true)
    const run = (k: number) =>
      program.run(Float32Array.of(k), 1, 4).then(
        () => 'ok',
        (error: unknown) => (error instanceof Error ? error.message : String(error)),
      )
    const runs = Array.from({ length: 5 }, (_, k) => run(k))
    maps[2]?.(new Error('map lost'))
    for (const k of [4, 3, 1, 0]) maps[k]?.()
    expect(await Promise.all(runs)).toEqual(['ok', 'ok', 'map lost', 'ok', 'ok'])
    const readbacks = () => buffers.filter((buffer) => buffer.label === 'readback')
    expect(readbacks().map((buffer) => buffer.destroyed)).toEqual([false, false, true, false, false])
    const again = Array.from({ length: 5 }, (_, k) => run(k))
    for (const settle of maps.slice(5)) settle()
    expect(await Promise.all(again)).toEqual(['ok', 'ok', 'ok', 'ok', 'ok'])
    expect(readbacks()).toHaveLength(6)
  })

  it('destroy waits for runs in flight and runs that wait, and rejects later ones', async () => {
    const { program, buffers, maps } = await programOn({}, true)
    const runs = Array.from({ length: MAX_RUNS_IN_FLIGHT + 1 }, (_, k) => program.run(Float32Array.of(k), 1, 4))
    let destroyed = false
    const destroying = program.destroy().then(() => (destroyed = true))
    await expect(program.run(Float32Array.of(0), 1, 4)).rejects.toThrow('the program was destroyed')
    for (let k = 0; k < runs.length; k++) {
      expect(destroyed).toBe(false)
      expect(buffers.some((buffer) => buffer.destroyed)).toBe(false)
      await until(() => maps.length > k)
      maps[k]?.()
      await runs[k]
    }
    await destroying
    expect(buffers.every((buffer) => buffer.destroyed)).toBe(true)
  })

  it('leaves a scope the caller pushed before the run on the stack', async () => {
    const fail: Failures = { dispatch: true }
    const { device, run, scopes } = await programOn(fail)
    device.pushErrorScope('out-of-memory')
    expect(await run()).toBe('dispatch failed')
    expect(scopes).toEqual(['out-of-memory'])
  })

  it('still submits up to MAX_RUNS_IN_FLIGHT short runs concurrently when macs is set', async () => {
    const { program, maps, writes } = await programOn({}, true, { macs: (n) => n * 1000 })
    const count = MAX_RUNS_IN_FLIGHT + 4
    const runs = Array.from({ length: count }, (_, k) => program.run(Float32Array.of(k), 1, 4))
    expect(maps).toHaveLength(MAX_RUNS_IN_FLIGHT)
    for (let k = 0; k < count; k++) {
      await until(() => maps.length > k)
      maps[k]?.()
      await runs[k]
    }
    expect(writes).toEqual(Array.from({ length: count }, (_, k) => k))
    await program.destroy()
  })

  it('caps in-flight concurrency by MAX_IN_FLIGHT_MACS, keeps call order and bounds readback buffers', async () => {
    // Each run costs half the cap, so two fit in flight at once and the third waits.
    const { program, buffers, maps, writes } = await programOn({}, true, {
      macs: (n) => n * (MAX_IN_FLIGHT_MACS / 2),
    })
    const count = 6
    const order: number[] = []
    const runs = Array.from({ length: count }, async (_, k) => {
      await program.run(Float32Array.of(k), 1, 4)
      order.push(k)
    })
    expect(maps).toHaveLength(2)
    for (let k = 0; k < count; k++) {
      await until(() => maps.length > k)
      expect(maps.length).toBeLessThanOrEqual(Math.min(count, k + 2))
      maps[k]?.()
      await runs[k]
    }
    expect(order).toEqual([0, 1, 2, 3, 4, 5])
    expect(writes).toEqual(order)
    expect(buffers.filter((buffer) => buffer.label === 'readback')).toHaveLength(2)
    await program.destroy()
  })

  it('never deadlocks when a single run exceeds MAX_IN_FLIGHT_MACS and runs them one at a time', async () => {
    const { program, buffers, maps, writes } = await programOn({}, true, {
      macs: (n) => n * (MAX_IN_FLIGHT_MACS * 2),
    })
    const count = 4
    const order: number[] = []
    const runs = Array.from({ length: count }, async (_, k) => {
      await program.run(Float32Array.of(k), 1, 4)
      order.push(k)
    })
    expect(maps).toHaveLength(1)
    for (let k = 0; k < count; k++) {
      await until(() => maps.length > k)
      expect(maps).toHaveLength(k + 1)
      maps[k]?.()
      await runs[k]
    }
    expect(order).toEqual([0, 1, 2, 3])
    expect(writes).toEqual(order)
    expect(buffers.filter((buffer) => buffer.label === 'readback')).toHaveLength(1)
    await program.destroy()
  })

  it('releases in-flight work on failed runs so later runs proceed', async () => {
    const { program, maps } = await programOn({}, true, {
      macs: (n) => n * (MAX_IN_FLIGHT_MACS * 2),
    })
    const settled = Array.from({ length: 4 }, (_, k) =>
      program.run(Float32Array.of(k), 1, 4).then(
        () => 'ok',
        (error: unknown) => (error instanceof Error ? error.message : String(error)),
      ),
    )
    expect(maps).toHaveLength(1)
    maps[0]?.(new Error('first failed'))
    await until(() => maps.length === 2)
    maps[1]?.()
    await until(() => maps.length === 3)
    maps[2]?.(new Error('third failed'))
    await until(() => maps.length === 4)
    maps[3]?.()
    expect(await Promise.all(settled)).toEqual(['first failed', 'ok', 'third failed', 'ok'])
    await program.destroy()
  })

  it('releases in-flight work when a batch fails and falls back to solo runs', async () => {
    const { program, maps } = await programOn({}, true, {
      batch: { inputWidth: 1, maxWidth: 4 },
      macs: (n) => n * (MAX_IN_FLIGHT_MACS / 2),
    })
    const runs = Array.from({ length: 4 }, (_, k) => program.run(Float32Array.of(k), 1, 1))
    // Run 0 starts at once (half the cap). Runs 1..3 gather into a batch of 1.5x the cap, which waits for run 0.
    expect(maps).toHaveLength(1)
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(maps).toHaveLength(1)
    maps[0]?.()
    await runs[0]
    // Now the batch of runs 1..3 submits alone.
    await until(() => maps.length === 2)
    // Fail the batch map: its work must be released so the solo retries run two at a time under the cap.
    maps[1]?.(new Error('batch map failed'))
    await until(() => maps.length === 4)
    expect(maps).toHaveLength(4)
    maps[2]?.()
    await until(() => maps.length === 5)
    maps[3]?.()
    maps[4]?.()
    expect((await Promise.all(runs)).map((out) => out.length)).toEqual([1, 1, 1, 1])
    await program.destroy()
  })

  it('caps in-flight runs of a heavy model opened through openWebGpuTarget', async () => {
    const modelPlan = plan({
      name: 'heavy',
      input: { kind: 'tokens', max: 256, rows: [{ kind: 'shape' }] },
      net: [
        { kind: 'embed', size: 512 },
        { kind: 'dense', size: 512, activation: 'relu' },
        { kind: 'dense', size: 512, activation: 'relu' },
        { kind: 'dense', size: 512, activation: 'relu' },
      ],
      head: { kind: 'tag', labels: ['a', 'b'] },
    })
    // 256 tokens * macsPerToken exceeds MAX_IN_FLIGHT_MACS (~202M > 150M).
    expect(modelPlan.macsPerToken * 256).toBeGreaterThan(MAX_IN_FLIGHT_MACS)
    const { device, maps, buffers } = fakeDevice({}, true)
    const opened: Awaited<ReturnType<typeof openWebGpuTarget>> = await Reflect.apply(openWebGpuTarget, undefined, [
      { kind: 'device', device },
      modelPlan,
      new Float32Array(modelPlan.size),
      undefined,
    ])
    if (opened[0]) throw new Error(opened[0].message)
    const { backend } = opened[1]
    const { slots } = modelPlan
    const rows = new Int32Array(256 * slots)
    const runs = Array.from({ length: 4 }, () => backend.run({ rows, count: 256, slots }))
    expect(maps).toHaveLength(1)
    for (let k = 0; k < 4; k++) {
      await until(() => maps.length > k)
      expect(maps).toHaveLength(k + 1)
      maps[k]?.()
      const outcome = await runs[k]
      expect(outcome?.[0]).toBeUndefined()
    }
    expect(buffers.filter((buffer) => buffer.label === 'readback')).toHaveLength(1)
    await backend.destroy()
  })

  it('releases in-flight work when a readback allocation fails and retries the run', async () => {
    const fail: Failures = {}
    const { program, maps } = await programOn(fail, true, {
      macs: (n) => n * (MAX_IN_FLIGHT_MACS / 2),
    })
    // Run 0 takes the first readback buffer; run 1 triggers a second readback allocation that fails and retries.
    const first = program.run(Float32Array.of(0), 1, 4)
    expect(maps).toHaveLength(1)
    fail.readback = true
    const second = program.run(Float32Array.of(1), 1, 4)
    const third = program.run(Float32Array.of(2), 1, 4)
    // Wait a tick for run 1's failed readback allocation to re-queue it and drop places to 1.
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(maps).toHaveLength(1)
    maps[0]?.()
    await first
    // Run 1 now reuses the first readback buffer and runs alone, followed by run 2.
    await until(() => maps.length === 2)
    maps[1]?.()
    await second
    await until(() => maps.length === 3)
    maps[2]?.()
    await third
    await program.destroy()
  })
})

describe('the readback buffers of a model', () => {
  const max = 64
  const labels = ['a', 'b', 'c', 'd', 'e']
  const tag: Head = { kind: 'tag', labels }
  const retrieve: Head = { kind: 'retrieve', size: 8 }
  // Every scratch buffer of these models holds 64 * 16 floats, unless a larger table needs more.
  it.each<[string, Head, number | undefined, number, (n: number) => number]>([
    ['a tag head: every token', tag, undefined, max * 5 * 4, (n) => n * 5],
    ['a pooled head: one row', { kind: 'pooled', labels }, undefined, 32, () => 5],
    ['a one-value pooled head: the 16-byte minimum', { kind: 'pooled', outputs: 1 }, undefined, 16, () => 1],
    ['a table smaller than the scratch', retrieve, 100, 400, () => 100],
    ['a table larger than the scratch', retrieve, 5000, 20_000, () => 5000],
  ])('hold the most a run returns: %s', async (_name, head, rows, size, outputs) => {
    const modelPlan = plan({
      name: 'readback',
      input: { kind: 'tokens', max, rows: [{ kind: 'shape' }] },
      net: [{ kind: 'embed', size: 16 }],
      head,
      quant: { kind: 'int6', qatFrom: 0.7 },
    })
    const { device, buffers, ranges } = fakeDevice({})
    const table: EncodedTable | undefined =
      rows === undefined ? undefined : { ids: [], vectors: new Float32Array(rows * 8), rows, size: 8 }
    const target = { kind: 'device', device }
    const opened: Awaited<ReturnType<typeof openWebGpuTarget>> = await Reflect.apply(openWebGpuTarget, undefined, [
      target,
      modelPlan,
      new Float32Array(modelPlan.size),
      table,
    ])
    if (opened[0]) throw new Error(opened[0].message)
    const { backend } = opened[1]
    const lengths = [max, 1, 0]
    const { slots } = modelPlan
    const runs = lengths.map((count) => backend.run({ rows: new Int32Array(count * slots), count, slots }))
    for (const [k, [error, logits]] of (await Promise.all(runs)).entries()) {
      expect(error).toBeUndefined()
      expect(logits).toHaveLength(outputs(lengths[k] ?? 0))
    }
    expect(ranges).toEqual(lengths.map((n) => ({ offset: 0, size: outputs(n) * 4 })))
    const readbacks = buffers.filter((buffer) => buffer.label === 'readback')
    expect(readbacks.map((buffer) => buffer.size)).toEqual([size, size, size])
    expect(buffers.find((buffer) => buffer.label === 'scratch a')?.size).toBe(Math.max(max * 16, rows ?? 0) * 4)
    await backend.destroy()
  })
})
