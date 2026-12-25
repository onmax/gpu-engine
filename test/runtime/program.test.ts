// A program run (SPEC.md section 9, WebGPU pipeline): a failed run frees its readback buffer and pops each error
// scope it pushed once. A fake device stands in for WebGPU, so this runs without an adapter;
// test/gpu/program.test.ts runs the program on a real one.

import { describe, expect, it } from 'vite-plus/test'
import type { WgslPass } from '../../src/kit/ops.ts'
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
  const options: ProgramOptions = { weights: new Float32Array(4), ops: [passes], inputLength: 4, scratchLength: 4 }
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
    expect(buffers).toHaveLength(6)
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
