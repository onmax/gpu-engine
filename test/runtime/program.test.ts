// The program's readback buffer (SPEC.md section 9, WebGPU pipeline): a failed run frees it. A fake device stands in
// for WebGPU, so this runs without an adapter; test/gpu/program.test.ts runs the program on a real one.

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

/** A device whose every call succeeds except the ones a test breaks. Records every buffer it creates. */
function fakeDevice(fail: { readonly map?: boolean; readonly validation?: boolean }) {
  const buffers: FakeBuffer[] = []
  let submitted = false
  const device = {
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({}),
    pushErrorScope: () => undefined,
    // Compile scopes always pass; the scope popped after a submit is the run's.
    popErrorScope: () => Promise.resolve(fail.validation === true && submitted ? { message: 'bad' } : null),
    queue: {
      writeBuffer: () => undefined,
      submit: () => {
        submitted = true
      },
    },
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: () => undefined,
        end: () => undefined,
      }),
      copyBufferToBuffer: () => undefined,
      finish: () => ({}),
    }),
    createBuffer: (descriptor: { label: string; size: number }) => {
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
  return { device, buffers }
}

async function readbacksAfterRun(fail: { readonly map?: boolean; readonly validation?: boolean }) {
  const { device, buffers } = fakeDevice(fail)
  const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
  const options: ProgramOptions = { weights: new Float32Array(4), ops: [[pass]], inputLength: 4, scratchLength: 4 }
  // The fake has only what the program calls, so it goes in past the GPUDevice type.
  const program: Program = await Reflect.apply(createProgram, undefined, [device, options])
  const outcome = await program.run(new Float32Array(4), 1, 4).then(
    () => 'ok',
    (error: unknown) => (error instanceof Error ? error.message : String(error)),
  )
  return { outcome, readbacks: buffers.filter((buffer) => buffer.label === 'readback') }
}

describe('a program run', () => {
  it('frees its readback buffer after a run that succeeds', async () => {
    const { outcome, readbacks } = await readbacksAfterRun({})
    expect(outcome).toBe('ok')
    expect(readbacks.map((buffer) => buffer.destroyed)).toEqual([true])
  })

  it('frees its readback buffer when mapping it fails', async () => {
    const { outcome, readbacks } = await readbacksAfterRun({ map: true })
    expect(outcome).toBe('map failed')
    expect(readbacks.map((buffer) => buffer.destroyed)).toEqual([true])
  })

  it('frees its readback buffer when the run fails validation', async () => {
    const { outcome, readbacks } = await readbacksAfterRun({ validation: true })
    expect(outcome).toBe('run failed validation: bad')
    expect(readbacks.map((buffer) => buffer.destroyed)).toEqual([true])
  })
})
