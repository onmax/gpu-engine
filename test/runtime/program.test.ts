// A program run (SPEC.md section 9, WebGPU pipeline): a failed run frees its readback buffer and pops each error
// scope it pushed once. A fake device stands in for WebGPU, so this runs without an adapter;
// test/gpu/program.test.ts runs the program on a real one.

import { describe, expect, it } from 'vite-plus/test'
import { createProgram, type Program, type ProgramOptions } from '../../src/runtime/program.ts'

interface FakeBuffer {
  readonly label: string
  destroyed: boolean
  destroy(): void
  mapAsync(): Promise<void>
  getMappedRange(): ArrayBuffer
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
 * real error scope stack: popping an empty one rejects, as WebGPU does. Records every buffer it creates.
 */
function fakeDevice(fail: Failures) {
  const buffers: FakeBuffer[] = []
  const scopes: string[] = []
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
      writeBuffer: (buffer: FakeBuffer) => {
        if (fail.write === true && buffer.label === 'input') throw new Error('write failed')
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
      const buffer: FakeBuffer = {
        label: descriptor.label,
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
        mapAsync: () => (fail.map === true ? Promise.reject(new Error('map failed')) : Promise.resolve()),
        getMappedRange: () => new ArrayBuffer(descriptor.size),
        unmap: () => undefined,
      }
      buffers.push(buffer)
      return buffer
    },
  }
  return { device, buffers, scopes, counts }
}

async function programOn(fail: Failures) {
  const fake = fakeDevice(fail)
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

  it('leaves a scope the caller pushed before the run on the stack', async () => {
    const fail: Failures = { dispatch: true }
    const { device, run, scopes } = await programOn(fail)
    device.pushErrorScope('out-of-memory')
    expect(await run()).toBe('dispatch failed')
    expect(scopes).toEqual(['out-of-memory'])
  })
})
