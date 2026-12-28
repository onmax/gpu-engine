// WebGPU adapter buffer limit negotiation and zero-copy tail weight upload (SPEC.md section 9, WebGPU pipeline).

import { describe, expect, it, vi } from 'vite-plus/test'
import { plan } from '../../src/kit/plan.ts'
import { byteSize, createProgram, type Program } from '../../src/runtime/program.ts'
import type { EncodedTable } from '../../src/runtime/table.ts'
import { openWebGpuTarget } from '../../src/runtime/webgpu.ts'
import type { Head } from '../../src/types.ts'

const MIB = 1024 * 1024
const DEFAULT_STORAGE = 128 * MIB
const DEFAULT_BUFFER = 256 * MIB

interface RecordedWrite {
  readonly label: string
  readonly bufferOffset: number
  readonly data: ArrayBufferLike
  readonly dataOffset: number
  readonly size: number
}

interface FakeBuffer {
  readonly label: string
  readonly size: number
  readonly data: Uint8Array
  destroyed: boolean
  destroy(): void
}

function fakeDevice(limits?: { readonly maxBufferSize?: number; readonly maxStorageBufferBindingSize?: number }) {
  const buffers: FakeBuffer[] = []
  const writes: RecordedWrite[] = []
  let destroyed = false
  const device = {
    limits,
    lost: new Promise(() => undefined),
    adapterInfo: { vendor: 'fake' },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipelineAsync: () => Promise.resolve({}),
    pushErrorScope: () => undefined,
    popErrorScope: () => Promise.resolve(null),
    destroy: () => {
      destroyed = true
    },
    queue: {
      writeBuffer: (
        buffer: FakeBuffer,
        bufferOffset: number,
        data: ArrayBufferLike,
        dataOffset = 0,
        size = data.byteLength - dataOffset,
      ) => {
        writes.push({ label: buffer.label, bufferOffset, data, dataOffset, size })
        if (buffer.data.byteLength >= bufferOffset + size) {
          buffer.data.set(new Uint8Array(data, dataOffset, size), bufferOffset)
        }
      },
      submit: () => undefined,
    },
    createBuffer: ({ label, size }: { label: string; size: number }) => {
      const buffer: FakeBuffer = {
        label,
        size,
        // Avoid allocating hundreds of MiB in fake buffers during limit-only tests.
        data: new Uint8Array(size <= MIB ? size : 0),
        destroyed: false,
        destroy() {
          buffer.destroyed = true
        },
      }
      buffers.push(buffer)
      return buffer
    },
  }
  return { device, buffers, writes, isDestroyed: () => destroyed }
}

function modelPlan(max: number, width: number, head: Head) {
  return plan({
    name: 'limits',
    input: { kind: 'tokens', max, rows: [{ kind: 'shape' }] },
    net: [{ kind: 'embed', size: width }],
    head,
    quant: { kind: 'int6', qatFrom: 0.7 },
  })
}

async function openWithAdapter(adapter: object, max: number, width: number, head: Head, table?: EncodedTable) {
  const planned = modelPlan(max, width, head)
  const weights = new Float32Array(planned.size)
  const target = { kind: 'adapter', adapter, entry: { requestAdapter: () => Promise.resolve(adapter) } }
  const opened: Awaited<ReturnType<typeof openWebGpuTarget>> = await Reflect.apply(openWebGpuTarget, undefined, [
    target,
    planned,
    weights,
    table,
  ])
  return { opened, planned, weights }
}

const tag: Head = { kind: 'tag', labels: ['a', 'b'] }
const retrieve64: Head = { kind: 'retrieve', size: 64 }

describe('WebGPU adapter buffer limits', () => {
  it('calls requestDevice with no arguments when every buffer fits within defaults', async () => {
    const fake = fakeDevice({ maxBufferSize: 4 * 1024 * MIB - 1, maxStorageBufferBindingSize: 4 * 1024 * MIB - 4 })
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = {
      info: { vendor: 'fake' },
      limits: { maxBufferSize: 4 * 1024 * MIB - 1, maxStorageBufferBindingSize: 4 * 1024 * MIB - 4 },
      requestDevice,
    }
    const { opened } = await openWithAdapter(adapter, 512, 16, tag)
    expect(opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([[]])
    await opened[1]?.backend.destroy()
  })

  it('calls requestDevice with no arguments when adapter.limits is missing', async () => {
    const fake = fakeDevice()
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = { info: { vendor: 'fake' }, requestDevice }
    // Scratch buffer needs 512K * 64 * 4 = 128 MiB, + 64 floats > 128 MiB.
    const { opened } = await openWithAdapter(adapter, 600_000, 64, tag)
    expect(opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([[]])
    await opened[1]?.backend.destroy()
  })

  it('calls requestDevice with no arguments when adapter limits do not exceed WebGPU defaults', async () => {
    const fake = fakeDevice({ maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE })
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = {
      info: { vendor: 'fake' },
      limits: { maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE },
      requestDevice,
    }
    // Scratch needs 1_200_000 * 64 * 4 = 307.2 MB > 256 MiB.
    const { opened } = await openWithAdapter(adapter, 1_200_000, 64, tag)
    expect(opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([[]])
    await opened[1]?.backend.destroy()
  })

  it('requests only maxStorageBufferBindingSize when needed is between 128 MiB and 256 MiB', async () => {
    const adapterLimits = { maxBufferSize: 4 * 1024 * MIB - 1, maxStorageBufferBindingSize: 4 * 1024 * MIB - 4 }
    const fake = fakeDevice(adapterLimits)
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = { info: { vendor: 'fake' }, limits: adapterLimits, requestDevice }
    // 550_000 * 64 * 4 = 140_800_000 bytes (~134.3 MiB), plus small model weights.
    const rows = 550_000
    const vectors = new Float32Array(rows * 64)
    const table: EncodedTable = { ids: [], vectors, rows, size: 64 }
    const { opened, planned } = await openWithAdapter(adapter, 16, 16, retrieve64, table)
    expect(opened[0]).toBeUndefined()
    const expected = byteSize(planned.size + vectors.length)
    expect(expected).toBeGreaterThan(DEFAULT_STORAGE)
    expect(expected).toBeLessThan(DEFAULT_BUFFER)
    expect(requestDevice.mock.calls).toEqual([[{ requiredLimits: { maxStorageBufferBindingSize: expected } }]])
    await opened[1]?.backend.destroy()
  })

  it('requests both maxBufferSize and maxStorageBufferBindingSize when needed exceeds 256 MiB', async () => {
    const adapterLimits = { maxBufferSize: 4 * 1024 * MIB - 1, maxStorageBufferBindingSize: 4 * 1024 * MIB - 4 }
    const fake = fakeDevice(adapterLimits)
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = { info: { vendor: 'fake' }, limits: adapterLimits, requestDevice }
    // Scratch needs 1_200_000 * 64 * 4 = 307_200_000 bytes (~293 MiB > 256 MiB).
    const { opened } = await openWithAdapter(adapter, 1_200_000, 64, tag)
    expect(opened[0]).toBeUndefined()
    const expected = byteSize(1_200_000 * 64)
    expect(expected).toBeGreaterThan(DEFAULT_BUFFER)
    expect(requestDevice.mock.calls).toEqual([
      [{ requiredLimits: { maxBufferSize: expected, maxStorageBufferBindingSize: expected } }],
    ])
    await opened[1]?.backend.destroy()
  })

  it('clamps requested limits to adapter.limits and keeps storage binding within maxBufferSize', async () => {
    const adapterLimits = { maxBufferSize: 280 * MIB + 3, maxStorageBufferBindingSize: 300 * MIB }
    const fake = fakeDevice(adapterLimits)
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = { info: { vendor: 'fake' }, limits: adapterLimits, requestDevice }
    // Scratch needs 1_500_000 * 64 * 4 = 384_000_000 bytes (~366 MiB), above both adapter limits.
    const { opened } = await openWithAdapter(adapter, 1_500_000, 64, tag)
    expect(opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([
      [
        {
          requiredLimits: {
            maxBufferSize: 280 * MIB + 3,
            maxStorageBufferBindingSize: 280 * MIB,
          },
        },
      ],
    ])
    await opened[1]?.backend.destroy()
  })

  it('handles the exact 128 MiB byteSize boundary cleanly', async () => {
    const adapterLimits = { maxBufferSize: 512 * MIB, maxStorageBufferBindingSize: 512 * MIB }
    const fake = fakeDevice(adapterLimits)
    const requestDevice = vi.fn(() => Promise.resolve(fake.device))
    const adapter = { info: { vendor: 'fake' }, limits: adapterLimits, requestDevice }

    // Exactly 128 MiB: 524_288 * 64 * 4 = 134_217_728 -> no requiredLimits.
    const exact = await openWithAdapter(adapter, 524_288, 64, tag)
    expect(exact.opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([[]])
    await exact.opened[1]?.backend.destroy()

    // One token over 128 MiB: 524_289 * 64 * 4 = 134_217_984 -> requests maxStorageBufferBindingSize.
    requestDevice.mockClear()
    const over = await openWithAdapter(adapter, 524_289, 64, tag)
    expect(over.opened[0]).toBeUndefined()
    expect(requestDevice.mock.calls).toEqual([
      [{ requiredLimits: { maxStorageBufferBindingSize: byteSize(524_289 * 64) } }],
    ])
    await over.opened[1]?.backend.destroy()
  })

  it('returns RUN_GPU_FAILED without retrying when adapter.requestDevice rejects requiredLimits', async () => {
    const requestDevice = vi.fn(() => Promise.reject(new Error('requiredLimits rejected')))
    const adapter = {
      info: { vendor: 'fake' },
      limits: { maxBufferSize: 512 * MIB, maxStorageBufferBindingSize: 512 * MIB },
      requestDevice,
    }
    const { opened } = await openWithAdapter(adapter, 600_000, 64, tag)
    expect(opened[0]).toMatchObject({
      code: 'RUN_GPU_FAILED',
      message: expect.stringContaining('requiredLimits rejected'),
    })
    expect(requestDevice).toHaveBeenCalledTimes(1)
  })
})

describe('WebGPU zero-copy tail weight upload', () => {
  it('uploads weights and tailWeights in two writeBuffer calls directly from their ArrayBuffers', async () => {
    const fake = fakeDevice({ maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE })
    const rawWeights = new Float32Array([99, 1.5, 2.5, 3.5, 99])
    const weights = rawWeights.subarray(1, 4)
    const rawTail = new Float32Array([88, 88, 10, 20, 30, 40, 88])
    const tailWeights = rawTail.subarray(2, 6)
    const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
    const program: Program = await Reflect.apply(createProgram, undefined, [
      fake.device,
      { weights, tailWeights, ops: [[pass]], inputLength: 4, scratchLength: 4, maxOutputLength: 4 },
    ])
    const weightWrites = fake.writes.filter((entry) => entry.label === 'weights')
    expect(weightWrites).toHaveLength(2)
    expect(weightWrites[0]).toEqual({
      label: 'weights',
      bufferOffset: 0,
      data: rawWeights.buffer,
      dataOffset: weights.byteOffset,
      size: weights.byteLength,
    })
    expect(weightWrites[1]).toEqual({
      label: 'weights',
      bufferOffset: weights.byteLength,
      data: rawTail.buffer,
      dataOffset: tailWeights.byteOffset,
      size: tailWeights.byteLength,
    })
    const weightBuffer = fake.buffers.find((buffer) => buffer.label === 'weights')
    expect(weightBuffer?.size).toBe(byteSize(weights.length + tailWeights.length))
    const uploaded = new Float32Array(weightBuffer!.data.buffer, 0, weights.length + tailWeights.length)
    expect([...uploaded]).toEqual([1.5, 2.5, 3.5, 10, 20, 30, 40])
    await program.destroy()
  })

  it('uploads large table views in 4 MiB chunks and stops at the last value', async () => {
    const fake = fakeDevice({ maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE })
    const weights = new Float32Array(3)
    const raw = new Float32Array(2 * MIB + 5)
    const tailWeights = raw.subarray(2, -2)
    const program: Program = await Reflect.apply(createProgram, undefined, [
      fake.device,
      {
        weights,
        tailWeights,
        ops: [[{ label: 'pass', code: '', dispatch: () => [1, 1, 1] }]],
        inputLength: 4,
        scratchLength: 4,
        maxOutputLength: 4,
      },
    ])
    const writes = fake.writes.filter((write) => write.label === 'weights').slice(1)
    expect(writes.map(({ bufferOffset, dataOffset, size }) => [bufferOffset, dataOffset, size])).toEqual([
      [12, 8, 4 * MIB],
      [12 + 4 * MIB, 8 + 4 * MIB, 4 * MIB],
      [12 + 8 * MIB, 8 + 8 * MIB, 4],
    ])
    for (const write of writes) expect(write.data).toBe(raw.buffer)
    await program.destroy()
  })

  it('issues only one writeBuffer call when tailWeights is absent or empty', async () => {
    const pass = { label: 'pass', code: '', dispatch: () => [1, 1, 1] as const }
    for (const tailWeights of [undefined, new Float32Array(0)]) {
      const fake = fakeDevice({ maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE })
      const weights = new Float32Array([1, 2, 3])
      const program: Program = await Reflect.apply(createProgram, undefined, [
        fake.device,
        { weights, tailWeights, ops: [[pass]], inputLength: 4, scratchLength: 4, maxOutputLength: 4 },
      ])
      const weightWrites = fake.writes.filter((entry) => entry.label === 'weights')
      expect(weightWrites).toHaveLength(1)
      expect(weightWrites[0]?.data).toBe(weights.buffer)
      await program.destroy()
    }
  })

  it('openWebGpuTarget uploads retrieve table vectors without concatenating on the CPU', async () => {
    const fake = fakeDevice({ maxBufferSize: DEFAULT_BUFFER, maxStorageBufferBindingSize: DEFAULT_STORAGE })
    const planned = modelPlan(8, 16, { kind: 'retrieve', size: 8 })
    const weights = Float32Array.from({ length: planned.size }, (_, index) => index + 1)
    const vectors = Float32Array.from({ length: 12 * 8 }, (_, index) => -(index + 1))
    const table: EncodedTable = { ids: [], vectors, rows: 12, size: 8 }
    const opened: Awaited<ReturnType<typeof openWebGpuTarget>> = await Reflect.apply(openWebGpuTarget, undefined, [
      { kind: 'device', device: fake.device },
      planned,
      weights,
      table,
    ])
    expect(opened[0]).toBeUndefined()
    const weightWrites = fake.writes.filter((entry) => entry.label === 'weights')
    expect(weightWrites).toHaveLength(2)
    // Both writes reference the caller's original ArrayBuffers directly (no concatenated copy).
    expect(weightWrites[0]).toMatchObject({ bufferOffset: 0, data: weights.buffer, size: weights.byteLength })
    expect(weightWrites[1]).toMatchObject({
      bufferOffset: weights.byteLength,
      data: vectors.buffer,
      size: vectors.byteLength,
    })
    const weightBuffer = fake.buffers.find((buffer) => buffer.label === 'weights')
    const assembled = new Float32Array(weightBuffer!.data.buffer, 0, weights.length + vectors.length)
    expect(assembled.subarray(0, weights.length)).toEqual(weights)
    expect(assembled.subarray(weights.length)).toEqual(vectors)
    await opened[1]?.backend.destroy()
  })
})
