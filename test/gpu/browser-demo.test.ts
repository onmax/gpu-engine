// examples/browser-demo on both backends, with Dawn (the `webgpu` package) as the entry point, on the adapter the rig
// finds (here and in CI: Mesa lavapipe, a software adapter). The real-GPU runs are in docs/measurements/real-gpu-*.

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { runDemo } from '../../examples/browser-demo/src/demo.ts'
import { builtExamples, failsAfter } from '../helpers/built-examples.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
// Kept referenced: Dawn crashes when its instance is collected.
const gpu = create([])

describe.skipIf(rig === undefined)('the browser demo on WebGPU', () => {
  it('passes both models: same decoded results, logits within the parity tolerance', async () => {
    const result = await runDemo({
      entries: await builtExamples(),
      gpu,
      userAgent: 'node',
      now: () => performance.now(),
      clock: 'performance.now',
      rounds: 1,
    })
    expect(result.webgpu).toBe('available')
    expect(result.adapter?.name).toBe(rig?.adapter)
    for (const model of result.models) {
      expect(model.errors).toEqual([])
      expect(model.decodeDiffers).toBe(0)
      expect(model.maxDifference).toBeLessThanOrEqual(model.tolerance)
      expect(model.timings.webgpu?.runs).toBe(model.inputs)
      expect(model.timings.webgpu?.failed).toBe(0)
      expect(model.pass).toBe(true)
    }
    expect(result.pass).toBe(true)
  }, 60_000)

  it('fails a model whose timed WebGPU runs return an error after a passing comparison', async () => {
    const built = await builtExamples()
    const result = await runDemo({
      // Each WebGPU package decodes the 20 compared inputs, then returns RUN_GPU_FAILED, as on a lost device.
      entries: { tag: failsAfter(built.tag, 'webgpu', 20), retrieve: failsAfter(built.retrieve, 'webgpu', 20) },
      gpu,
      userAgent: 'node',
      now: () => performance.now(),
      clock: 'performance.now',
      rounds: 1,
    })
    expect(result.adapter?.name).toBe(rig?.adapter)
    for (const model of result.models) {
      // The comparison still passes and is kept.
      expect(model.decodeDiffers).toBe(0)
      expect(model.maxDifference).toBeLessThanOrEqual(model.tolerance)
      expect(model.errors).toEqual(['webgpu: timed run: RUN_GPU_FAILED: the device was lost'])
      expect(model.timings.webgpu).toMatchObject({ runs: 0, failed: model.inputs })
      expect(model.timings.cpu).toMatchObject({ runs: model.inputs, failed: 0 })
      expect(model.pass).toBe(false)
    }
    expect(result.pass).toBe(false)
  }, 60_000)
})
