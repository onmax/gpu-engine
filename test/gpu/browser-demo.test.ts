// examples/browser-demo on both backends, with Dawn (the `webgpu` package) as the entry point, on the adapter the rig
// finds (here and in CI: Mesa lavapipe, a software adapter). The real-GPU runs are in docs/measurements/real-gpu-*.

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { runDemo } from '../../examples/browser-demo/src/demo.ts'
import { builtExamples } from '../helpers/built-examples.ts'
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
      expect(model.pass).toBe(true)
    }
    expect(result.pass).toBe(true)
  }, 60_000)
})
