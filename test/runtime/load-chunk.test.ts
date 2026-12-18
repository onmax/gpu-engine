import { describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { seededWeights, wideModel } from './model.ts'

vi.mock('../../src/runtime/webgpu.ts', () => {
  throw new Error('the chunk is gone')
})

const { bytes } = seededWeights(wideModel)
const gpu = { requestAdapter: () => Promise.resolve(null) }

describe('a WebGPU chunk that does not load', () => {
  it('auto runs on the CPU and says why', async () => {
    const model = await loadModel(bytes, { backend: 'auto', gpu })
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: expect.stringMatching(/"WebGPU failed to start": RUN_GPU_FAILED: .*the WebGPU code did not load/),
    })
    const [error, tags] = await model.run('one two')
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(2)
  })

  it('webgpu reports RUN_GPU_FAILED', async () => {
    const model = await loadModel(bytes, { backend: 'webgpu', gpu })
    const [error] = await model.run('one two')
    expect(error?.code).toBe('RUN_GPU_FAILED')
    expect(error?.message).toContain('the WebGPU code did not load')
  })
})
