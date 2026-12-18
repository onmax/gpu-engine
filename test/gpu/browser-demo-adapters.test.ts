// examples/browser-demo names the adapter each WebGPU device opened on (SPEC.md section 12). Dawn (the `webgpu`
// package) hands out real adapters on the adapter the rig finds (here and in CI: Mesa lavapipe, a software adapter);
// each request's adapter is relabelled with its request number, so a report that names an adapter which opened no
// device, or credits two devices to one adapter, shows.

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { runDemo } from '../../examples/browser-demo/src/demo.ts'
import type { DemoResult } from '../../examples/browser-demo/src/demo.ts'
import { builtExamples } from '../helpers/built-examples.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
// Kept referenced: Dawn crashes when its instance is collected.
const dawn = create([])

/** Dawn, each adapter described as `label(request number)`, recording which requests open a device and how often. */
function labelled(label: (request: number) => string, reject?: number): { gpu: GPU; opened: number[] } {
  const opened: number[] = []
  let requests = 0
  const requestAdapter = async () => {
    const adapter = await dawn.requestAdapter()
    if (adapter === null) return null
    const request = ++requests
    return new Proxy(adapter, {
      get(target, key) {
        if (key === 'info') return { vendor: 'test', architecture: 'software', description: label(request) }
        if (key === 'requestDevice') {
          return async (descriptor?: GPUDeviceDescriptor) => {
            if (request === reject) throw new Error('device unavailable for this load')
            const device = await target.requestDevice(descriptor)
            opened.push(request)
            return device
          }
        }
        const value: unknown = Reflect.get(target, key, target)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
  }
  return { gpu: Reflect.apply(Object, undefined, [{ requestAdapter }]), opened }
}

const name = (request: number) => `test software llvmpipe request ${request}`

async function run(gpu: GPU): Promise<DemoResult> {
  return runDemo({
    entries: await builtExamples(),
    gpu,
    userAgent: 'node',
    now: () => performance.now(),
    clock: 'performance.now',
    rounds: 1,
  })
}

describe.skipIf(rig === undefined)('the adapters the browser demo names', () => {
  it('are the adapters that opened each device, one device per adapter, and no single adapter when they differ', async () => {
    const { gpu, opened } = labelled((request) => `llvmpipe request ${request}`)
    const result = await run(gpu)
    expect(result.pass).toBe(true)
    // Request 1 is the availability check, which opens no device; each load then opens one device on its own adapter.
    expect(opened).toEqual([2, 3, 4, 5])
    expect(result.models.map((model) => [model.adapters?.shipped?.name, model.adapters?.logits?.name])).toEqual([
      [name(2), name(3)],
      [name(4), name(5)],
    ])
    expect(result.adapter).toBeNull()
    expect(result.adapters?.map((adapter) => adapter.name)).toEqual([2, 3, 4, 5].map(name))
    expect(JSON.parse(JSON.stringify(result))).toEqual(result)
  }, 60_000)

  it('does not name an adapter whose device request failed', async () => {
    const { gpu, opened } = labelled((request) => `llvmpipe request ${request}`, 2)
    const result = await run(gpu)
    expect(result.pass).toBe(false)
    expect(result.models[0]?.errors.some((error) => error.includes('device unavailable for this load'))).toBe(true)
    expect(opened).toEqual([3, 4, 5])
    expect(result.models[0]?.adapters?.shipped).toBeNull()
    expect(result.models[0]?.adapters?.logits?.name).toBe(name(3))
    expect(result.adapters?.map((adapter) => adapter.name)).toEqual([3, 4, 5].map(name))
  }, 60_000)

  it('is the one adapter every device ran on when the adapters are the same', async () => {
    const { gpu, opened } = labelled(() => 'llvmpipe')
    const result = await run(gpu)
    expect(result.pass).toBe(true)
    expect(opened).toEqual([2, 3, 4, 5])
    expect(result.adapter?.name).toBe('test software llvmpipe')
    expect(result.adapters).toEqual([result.adapter])
    for (const model of result.models)
      expect(model.adapters).toEqual({ shipped: result.adapter, logits: result.adapter })
  }, 60_000)
})
