// A program run (SPEC.md section 9, WebGPU pipeline): a failed run frees its readback buffer and pops each error
// scope it pushed once. A fake device stands in for WebGPU, so this runs without an adapter;
// test/gpu/program.test.ts runs the program on a real one.

import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vite-plus/test'
import { createProgram, MAX_RUNS_IN_FLIGHT, type Program, type ProgramOptions } from '../../src/runtime/program.ts'

interface FakeBuffer {
  readonly label: string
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
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({}),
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
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
        mapAsync: (_mode, offset = 0, size = descriptor.size - offset) => {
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

async function programOn(fail: Failures, holdMaps = false) {
  const fake = fakeDevice(fail, holdMaps)
  const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
  const options: ProgramOptions = { weights: new Float32Array(4), ops: [[pass]], inputLength: 4, scratchLength: 4 }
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
  ['readback', 'readback failed'],
  ['encoder', 'encoder failed'],
  ['dispatch', 'dispatch failed'],
  ['validation', 'run failed validation: bad'],
  ['pop', 'run failed while popping the validation scope: pop failed'],
  ['map', 'map failed'],
]

describe('a program run', () => {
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
})
