// A model that only runs on WebGPU keeps its weights on the device alone (SPEC.md section 9, WebGPU pipeline).

import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vite-plus/test'
import { loadModel } from '../../src/runtime/load.ts'
import type { ModelDefinition } from '../../src/types.ts'
import { seededWeights, wideModel } from './model.ts'

setFlagsFromString('--expose-gc')
const gc: unknown = runInNewContext('gc')

/** In tasks of its own: a WeakRef made in a task keeps its target until the task ends. */
async function collectGarbage(): Promise<void> {
  if (typeof gc !== 'function') throw new Error('gc is not exposed')
  for (let k = 0; k < 3; k++) {
    await new Promise((resolve) => setImmediate(resolve))
    gc()
  }
}

/** A device that compiles anything and remembers, weakly, the memory it was given to upload. */
function fakeDevice() {
  const uploads: WeakRef<ArrayBuffer>[] = []
  const device = {
    limits: { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 27 },
    lost: new Promise<{ reason: string; message: string }>(() => undefined),
    adapterInfo: { vendor: 'fake' },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipelineAsync: () => Promise.resolve({}),
    createBuffer: () => ({ destroy: () => undefined }),
    pushErrorScope: () => undefined,
    popErrorScope: () => Promise.resolve(null),
    queue: { writeBuffer: (_to: object, _at: number, data: ArrayBuffer) => void uploads.push(new WeakRef(data)) },
  }
  return { device, uploads }
}

const retrieveModel: ModelDefinition = {
  name: 'small-table',
  input: { kind: 'tokens', max: 8, rows: [{ kind: 'hash', buckets: 256, k: 2 }] },
  net: [{ kind: 'embed', size: 16 }],
  head: { kind: 'retrieve', size: 8 },
  budgets: { brotliBytes: 20_000, macsPerToken: 5_000 },
}
/** Too few rows for a later load to look for them (more than 1000 weights per row). */
const smallTable = [
  { id: 'a', text: 'open the door' },
  { id: 'b', text: 'close the door' },
]
/** Enough rows that a later load takes them, which compares the weights. */
const largeTable = Array.from({ length: 64 }, (_, row) => ({ id: `row ${row}`, text: `open door ${row}` }))

describe('the weights of a model on WebGPU', () => {
  it.each([
    ['tag', wideModel, undefined],
    ['retrieve', retrieveModel, smallTable],
  ])('are collected after the upload of a %s model with backend webgpu', async (_head, definition, table) => {
    const { device, uploads } = fakeDevice()
    const model = await loadModel(seededWeights(definition).bytes, {
      backend: 'webgpu',
      device,
      ...(table && { table }),
    })
    expect(model.inspect().backend).toBe('webgpu')
    expect(uploads.length).toBeGreaterThan(0)
    await collectGarbage()
    expect(uploads[0]?.deref() === undefined).toBe(true)
    await model.destroy()
  })

  it.each([
    ['auto may run on the CPU', 'auto', wideModel, undefined],
    ['a later load can take the table rows', 'webgpu', retrieveModel, largeTable],
  ] as const)('stay in memory while %s', async (_why, backend, definition, table) => {
    const { device, uploads } = fakeDevice()
    const model = await loadModel(seededWeights(definition).bytes, { backend, device, ...(table && { table }) })
    expect(uploads.length).toBeGreaterThan(0)
    await collectGarbage()
    expect(uploads[0]?.deref() === undefined).toBe(false)
    await model.destroy()
  })
})
